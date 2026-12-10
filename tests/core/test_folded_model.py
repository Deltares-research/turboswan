"""The folded full-resolution layout computes the same model as the original layout."""

import numpy as np
import pytest
import tensorflow as tf

from turboswan.core import TurboSwanModel


@pytest.fixture
def float64():
    """Run in float64 so that rounding cannot hide a real difference."""
    previous = tf.keras.config.floatx()
    tf.keras.config.set_floatx("float64")
    yield
    tf.keras.config.set_floatx(previous)


def _build(fold, k):
    return TurboSwanModel.TurboSwanModel(
        input_shape=(37, 29, 3),
        bnd_input_shape=(5, 3),
        output_variables=["hs"],
        widths=[4, 8, 8, 8],
        k=k,
        block_depth=2,
        min_max_values=None,
        dropout=False,
        fold_full_resolution=fold,
    ).model


def _layers_by_kind(model):
    """Weighted layers grouped by kind, in graph order; folded convs pair with Keras convs."""
    groups = {}
    for layer in model.layers:
        if not layer.weights:
            continue
        conv = isinstance(
            layer,
            (
                tf.keras.layers.Conv2D,
                tf.keras.layers.Conv2DTranspose,
                TurboSwanModel.FoldedConv2D,
            ),
        )
        kind = (
            "conv"
            if conv and layer.name != "output"
            else type(layer).__name__ + layer.name * (layer.name == "output")
        )
        groups.setdefault(kind, []).append(layer)
    return groups


@pytest.mark.parametrize("k", [3, 5])
def test_folded_layout_matches_original(k, float64):
    tf.keras.utils.set_random_seed(0)
    original, folded = _build(False, k), _build(True, k)
    rng = np.random.default_rng(0)
    groups_original, groups_folded = _layers_by_kind(original), _layers_by_kind(folded)
    assert groups_original.keys() == groups_folded.keys()
    for kind in groups_original:
        assert len(groups_original[kind]) == len(groups_folded[kind])
        for a, b in zip(groups_original[kind], groups_folded[kind]):
            values = [rng.normal(0, 0.3, w.shape) for w in a.weights]
            if isinstance(a, tf.keras.layers.BatchNormalization):
                values[3] = np.abs(values[3]) + 0.5  # positive moving variance
            a.set_weights(values)
            b.set_weights(values)

    inputs = [
        tf.constant(rng.normal(size=(2, 37, 29, 3)), tf.float64),
        tf.constant(rng.normal(size=(2, 5, 3)), tf.float64),
    ]
    target = tf.constant(rng.normal(size=(2, 37, 29, 1)), tf.float64)

    def outputs_and_gradients(model, groups):
        weights = [
            w
            for kind in sorted(groups)
            for layer in groups[kind]
            for w in layer.trainable_weights
        ]
        with tf.GradientTape() as tape:
            y = model(inputs, training=True)
            loss = tf.reduce_mean((y - target) ** 2)
        return y, tape.gradient(loss, weights)

    y_original, g_original = outputs_and_gradients(original, groups_original)
    y_folded, g_folded = outputs_and_gradients(folded, groups_folded)

    def assert_same(a, b, scale):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-10 * scale)

    assert_same(y_folded, y_original, float(tf.reduce_max(tf.abs(y_original))))
    y_eval = original(inputs, training=False)
    assert_same(
        folded(inputs, training=False), y_eval, float(tf.reduce_max(tf.abs(y_eval)))
    )
    # Biases of convs feeding straight into BatchNormalization have zero gradient, so
    # compare every gradient against the largest one.
    scale = max(float(tf.reduce_max(tf.abs(g))) for g in g_original)
    for a, b in zip(g_folded, g_original):
        assert_same(a, b, scale)
