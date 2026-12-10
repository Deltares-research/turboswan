import numpy as np
import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import (
    AveragePooling2D,
    Layer,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Conv2DTranspose,
    Cropping2D,
    Dense,
    Dropout,
    Reshape,
    UpSampling2D,
    ZeroPadding2D,
)


# Space-to-depth ("folded") layout for the full-resolution level (MLPS-281).
# Each 2x2 cell of an H x W x C grid is stored as one pixel of an (H/2) x (W/2) x 4C grid,
# channels ordered (row phase, column phase, channel) as tf.nn.space_to_depth. A stride-1
# k x k "same" convolution on the full grid is then exactly a smaller convolution on the
# folded grid (3x3 for k = 5) with a kernel rearranged from the same k x k weights; the
# wider channel dimension uses the tensor cores far better (about 1.5x on A100, 2x on H100
# for the 16-32 channel layers). Per-channel and per-pixel layers act on each phase alone.


def _fold_tap_map(k):
    """m[d, r, s, a] = 1 if folded tap d links input phase r and output phase s via full tap a."""
    radius = (k - 1) // 2
    folded_radius = (radius + 1) // 2
    m = np.zeros((2 * folded_radius + 1, 2, 2, k), np.float32)
    for d in range(2 * folded_radius + 1):
        for r in range(2):
            for s in range(2):
                a = 2 * (d - folded_radius) + r - s + radius
                if 0 <= a < k:
                    m[d, r, s, a] = 1
    return m


def fold_kernel(kernel):
    """Rearrange a [k, k, C, O] "same" conv kernel into its folded [kf, kf, 4C, 4O] form."""
    k, _, c, o = kernel.shape
    m = tf.constant(_fold_tap_map(k), kernel.dtype)
    folded = tf.einsum("pura,qvsb,abco->pquvcrso", m, m, kernel)
    kf = m.shape[0]
    return tf.reshape(folded, [kf, kf, 4 * c, 4 * o])


class SpaceToDepth(Layer):
    def call(self, x):
        return tf.nn.space_to_depth(x, 2)


class DepthToSpace(Layer):
    def call(self, x):
        return tf.nn.depth_to_space(x, 2)


class FoldedAveragePooling(Layer):
    """AveragePooling2D(2) of the unfolded grid: the mean over the four phases."""

    def call(self, x):
        h, w, c = x.shape[1], x.shape[2], x.shape[3] // 4
        return tf.reduce_mean(tf.reshape(x, [-1, h, w, 4, c]), axis=3)


class FoldedUpSampling(Layer):
    """UpSampling2D(2) (nearest) into the folded grid: the same value in all four phases."""

    def call(self, x):
        return tf.tile(x, [1, 1, 1, 4])


class FoldedConv2D(Layer):
    """Stride-1 "same" Conv2D, or Conv2DTranspose with transpose=True, on folded data.

    Holds the same kernel and bias variables as the Keras layer it replaces (same shapes,
    initialisers and gradients); only the computation is rearranged.
    """

    def __init__(self, filters, kernel_size, transpose=False, **kwargs):
        super().__init__(**kwargs)
        if kernel_size % 2 == 0:
            raise ValueError("folded convolutions need an odd kernel_size")
        self.filters = filters
        self.kernel_size = kernel_size
        self.transpose = transpose

    def build(self, input_shape):
        channels = input_shape[-1] // 4
        k = self.kernel_size
        shape = (
            (k, k, self.filters, channels)
            if self.transpose
            else (k, k, channels, self.filters)
        )
        self.kernel = self.add_weight(
            name="kernel", shape=shape, initializer="glorot_uniform"
        )
        self.bias = self.add_weight(
            name="bias", shape=(self.filters,), initializer="zeros"
        )

    def call(self, x):
        kernel = self.kernel
        if (
            self.transpose
        ):  # a stride-1 transposed conv is a conv with the kernel flipped
            kernel = tf.transpose(tf.reverse(kernel, [0, 1]), [0, 1, 3, 2])
        y = tf.nn.conv2d(x, fold_kernel(kernel), 1, "SAME")
        return y + tf.tile(self.bias, [4])

    def get_config(self):
        return {
            **super().get_config(),
            "filters": self.filters,
            "kernel_size": self.kernel_size,
            "transpose": self.transpose,
        }


def per_phase(layer, x):
    """Apply a per-channel layer (BatchNormalization, Dense) to each phase of folded data."""
    h, w, c = x.shape[1], x.shape[2], x.shape[3] // 4
    y = layer(Reshape((h, w, 4, c))(x))
    return Reshape((h, w, 4 * y.shape[-1]))(y)


def channel_shortcut(x, width, folded=False):
    """Residual shortcut that changes the channel count.

    A 1x1 convolution is a per-pixel matrix multiply over channels, so Dense on the
    channels-last tensor is the same function (same weights, same initialisation).
    Under XLA the 1x1 Conv2D weight gradient became a 481x421-window cuDNN conv that
    took 83 ms per step on 3 blocks; the Dense gradient is a plain matmul.
    """
    channels = x.shape[-1] // 4 if folded else x.shape[-1]
    if channels == width:
        return x
    return per_phase(Dense(width), x) if folded else Dense(width)(x)


class TurboSwanModel:
    def __init__(
        self,
        input_shape,
        bnd_input_shape,
        output_variables,
        widths,
        k,
        block_depth,
        min_max_values,
        dropout=True,
        fold_full_resolution=False,
    ):
        """fold_full_resolution computes the full-resolution level on 2x2-folded data.

        Same model, parameters and maths as the unfolded layout (equal up to float
        rounding); only the dropout masks fall on different random draws.
        """
        self.input_shape = input_shape
        self.bnd_input_shape = bnd_input_shape
        self.output_variables = output_variables
        self.widths = widths
        self.k = k
        self.block_depth = block_depth
        self.min_max_values = min_max_values
        self.dropout = dropout
        self.fold_full_resolution = fold_full_resolution
        self.model = self.build_model()

    def _residual_block(self, width, transpose, folded):
        def norm(x):
            return (
                per_phase(BatchNormalization(), x)
                if folded
                else BatchNormalization()(x)
            )

        def conv(x):
            if folded:
                return FoldedConv2D(width, self.k, transpose=transpose)(x)
            layer = Conv2DTranspose if transpose else Conv2D
            return layer(width, kernel_size=self.k, padding="same")(x)

        def apply(x):
            residual = channel_shortcut(x, width, folded)
            x = norm(x)
            x = conv(x)
            x = norm(x)
            x = conv(x)
            x = tf.keras.layers.Add()([x, residual])
            if self.dropout:
                x = Dropout(0.2)(x)
            return x

        return apply

    def ResidualBlock(self, width, folded=False):
        return self._residual_block(width, transpose=False, folded=folded)

    def ResidualBlockTranspose(self, width, folded=False):
        return self._residual_block(width, transpose=True, folded=folded)

    def DownBlock(self, width, folded=False):
        def apply(inputs):
            x, skips = inputs
            for _ in range(self.block_depth):
                x = self.ResidualBlock(width, folded)(x)
                skips.append(x)
            x = (
                FoldedAveragePooling()(x)
                if folded
                else AveragePooling2D(pool_size=2)(x)
            )
            return x

        return apply

    def UpBlock(self, width, folded=False):
        def apply(inputs):
            x, skips = inputs
            x = FoldedUpSampling()(x) if folded else UpSampling2D(size=2)(x)
            for _ in range(self.block_depth):
                skip = skips.pop()
                if folded:  # concatenate channels within each phase
                    h, w = x.shape[1], x.shape[2]
                    parts = [Reshape((h, w, 4, t.shape[-1] // 4))(t) for t in (x, skip)]
                    x = Reshape((h, w, x.shape[-1] + skip.shape[-1]))(
                        Concatenate()(parts)
                    )
                else:
                    x = Concatenate()([x, skip])
                x = self.ResidualBlockTranspose(width, folded)(x)
            return x

        return apply

    def create_input_model(self, model_input):
        height, width = self.input_shape[0], self.input_shape[1]
        divisor = 2 ** (len(self.widths) - 2)  # one halving per DownBlock stage
        self._height_padding = self._axis_padding(height, divisor)
        self._width_padding = self._axis_padding(width, divisor)
        x = ZeroPadding2D((self._height_padding, self._width_padding))(model_input)
        if self.fold_full_resolution:
            x = SpaceToDepth()(x)
        x = self.ResidualBlock(self.widths[0], self.fold_full_resolution)(x)
        return x

    def create_output_model(self, x):
        x = self.ResidualBlock(self.widths[0], self.fold_full_resolution)(x)
        if self.fold_full_resolution:
            x = DepthToSpace()(x)
        x = Cropping2D((self._height_padding, self._width_padding))(x)
        x = Conv2DTranspose(
            len(self.output_variables),
            kernel_size=1,
            padding="valid",
            activation="linear",
            name="output",
        )(x)
        return x

    def build_model(self):
        img_input = Input(self.input_shape)
        x = self.create_input_model(img_input)

        skips = []
        # The first DownBlock and the last UpBlock work at full resolution.
        for level, width in enumerate(self.widths[1:-1]):
            folded = self.fold_full_resolution and level == 0
            x = self.DownBlock(width, folded)([x, skips])

        for _ in range(self.block_depth):
            x = self.ResidualBlock(self.widths[-1])(x)

        img_shape = K.int_shape(x)
        x = tf.keras.layers.Flatten()(x)
        x = tf.keras.layers.Dense(256)(x)
        x = tf.keras.layers.BatchNormalization()(x)

        bnd_input = Input(self.bnd_input_shape)
        bnd_x = tf.keras.layers.Flatten()(bnd_input)
        bnd_x = tf.keras.layers.Dense(
            self.bnd_input_shape[0] * self.bnd_input_shape[1]
        )(bnd_x)
        bnd_x = tf.keras.layers.BatchNormalization()(bnd_x)
        bnd_x = tf.keras.layers.Dense(128)(bnd_x)
        bnd_x = tf.keras.layers.BatchNormalization()(bnd_x)
        bnd_x = tf.keras.layers.Dense(256)(bnd_x)
        bnd_x = tf.keras.layers.BatchNormalization()(bnd_x)
        bnd_x = tf.keras.layers.Dense(256)(bnd_x)
        bnd_x = tf.keras.layers.BatchNormalization()(bnd_x)

        x = tf.keras.layers.Concatenate()([x, bnd_x])
        x = tf.keras.layers.Dense(512)(x)
        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.Dense(img_shape[1] * img_shape[2] * img_shape[3])(x)
        x = tf.keras.layers.BatchNormalization()(x)

        x = tf.keras.layers.Reshape((img_shape[1], img_shape[2], img_shape[3]))(x)

        for level, width in reversed(list(enumerate(self.widths[1:-1]))):
            folded = self.fold_full_resolution and level == 0
            x = self.UpBlock(width, folded)([x, skips])

        output = self.create_output_model(x)

        return Model(inputs=[img_input, bnd_input], outputs=[output])

    def denormalize(self, x, var):
        minimum, maximum = (
            self.min_max_values[var].values[0],
            self.min_max_values[var].values[1],
        )
        return (x * (maximum - minimum)) + minimum

    @staticmethod
    def _axis_padding(size: int, divisor: int) -> tuple:
        """Pad size up to the next multiple of divisor, split as evenly as possible."""
        remainder = size % divisor
        total_pad = 0 if remainder == 0 else divisor - remainder
        pad_before = total_pad // 2
        pad_after = total_pad - pad_before
        return pad_before, pad_after

    @staticmethod
    def circular_error(a, b, to_rad=True):
        if to_rad:
            a = a * (2 * np.pi) / 360
            b = b * (2 * np.pi) / 360
        a = a % (2 * np.pi)
        b = b % (2 * np.pi)
        diff = tf.math.abs(a - b)
        return tf.math.minimum(diff, 2 * np.pi - diff) / (2 * np.pi)

    @staticmethod
    def masked_loss(mask=None):  # `mask` is unused here, but kept for compatibility
        def loss(y_true, y_pred):
            # Assume y_true shape: (batch, H, W, C+1), where last channel is mask
            mask = y_true[..., -1]  # shape: (batch, H, W)
            y_true_val = y_true[..., :-1]  # shape: (batch, H, W, C)

            # Flatten everything to apply mask
            mask_flat = tf.reshape(mask, [-1])
            y_true_flat = tf.reshape(y_true_val, [-1, tf.shape(y_true_val)[-1]])
            y_pred_flat = tf.reshape(y_pred, [-1, tf.shape(y_pred)[-1]])

            # Apply mask
            masked_true = tf.boolean_mask(y_true_flat, mask_flat)
            masked_pred = tf.boolean_mask(y_pred_flat, mask_flat)

            return tf.reduce_mean(tf.square(masked_true - masked_pred))

        return loss
