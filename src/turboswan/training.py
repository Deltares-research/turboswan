import contextlib
import pathlib

import keras
import numpy as np
import tensorflow as tf  # tf.data input pipeline (accepted by every Keras backend)
import xarray as xr

from turboswan.core import  (
    configuration,
    TurboSwanModel, 
    create_datasets
)

# Single source of truth for the raster resolution; threaded into create_datasets/TurboSwanModel.
RASTER_HEIGHT = 481
RASTER_WIDTH = 421
BOUNDARY_POINTS = 106

def prepare_output_dir(run_cfg: configuration.RunConfig) -> pathlib.Path:
    output_dir = run_cfg.model_dir / run_cfg.model_version
    output_dir.mkdir(exist_ok=True, parents=True)

    return output_dir


def check_inputs(data_cfg: configuration.DataConfig) -> pathlib.Path:
    """Return the data folder, raising if it does not exist.

    The data is never downloaded; it must already be in data.source.
    """
    data_dir = data_cfg.data_dir
    if not data_dir.is_dir():
        raise FileNotFoundError(f"data.source {data_dir} does not exist or is not a folder")
    return data_dir


def resolve_split_dir(data_cfg: configuration.DataConfig, split: str) -> pathlib.Path:
    subdir = {"train": data_cfg.train_subdir, "val": data_cfg.val_subdir}[split]
    return data_cfg.data_dir / subdir


def resolve_comparison_dir(
    data_cfg: configuration.DataConfig, comparison: configuration.ComparisonConfig
) -> pathlib.Path:
    return data_cfg.data_dir / comparison.subdir


def load_normalization(data_cfg: configuration.DataConfig) -> tuple[xr.Dataset, np.ndarray]:
    """Return the (min/max dataset, valid mask) pair used to normalize and mask samples."""
    min_max_ds = create_datasets.load_min_max_ds(
        data_cfg.data_dir / data_cfg.min_max_file,
        boundary_variables=data_cfg.boundary_variables,
    )
    valid_mask = np.load(data_cfg.data_dir / data_cfg.valid_mask_file)
    return min_max_ds, valid_mask


def list_tfrecords(directory: pathlib.Path, max_tfrecords: int | None) -> list[str]:
    files = sorted(create_datasets.get_files(str(directory)))
    if not files:
        raise FileNotFoundError(f"No .tfrecords files found in {directory}")
    if max_tfrecords is not None:
        files = files[:max_tfrecords]
    return files


def build_dataset(
    directory: pathlib.Path,
    data_cfg: configuration.DataConfig,
    min_max_ds: xr.Dataset,
    valid_mask: np.ndarray,
    batch_size: int,
    augmentation_cfg: configuration.AugmentationConfig | None = None,
    repeat: bool = False,
) -> tf.data.Dataset:
    """Same pipeline as create_datasets.create_dataset, plus a shard cap and optional repeat()."""
    files = list_tfrecords(directory, data_cfg.max_tfrecords)

    variable_fields = (
        data_cfg.input_variables
        + data_cfg.output_variables
        + data_cfg.boundary_variables
    )

    dataset = create_datasets.get_dataset(
        files,
        min_max_ds=min_max_ds,
        variable_fields=variable_fields,
        input_variables=data_cfg.input_variables,
        output_variables=data_cfg.output_variables,
        boundary_variables=data_cfg.boundary_variables,
        indices=data_cfg.indices,
        raster_height=RASTER_HEIGHT,
        raster_width=RASTER_WIDTH,
        valid_mask=valid_mask,
    )
    dataset = dataset.shuffle(
        buffer_size=data_cfg.shuffle_buffer_size,
        seed=data_cfg.seed,
        reshuffle_each_iteration=True,
    )

    if augmentation_cfg is not None and augmentation_cfg.enabled:
        dataset = dataset.map(
            lambda x, y: create_datasets.augment_pair(
                x,
                y,
                augmentation_cfg.flip_horizontal,
                augmentation_cfg.flip_vertical,
                augmentation_cfg.rotate_180,
            )
        )

    dataset = dataset.batch(batch_size, drop_remainder=True)
    if repeat:
        dataset = dataset.repeat()
    return dataset.prefetch(tf.data.AUTOTUNE)


def gpu_count() -> int:
    try:
        return len(keras.distribution.list_devices("gpu"))
    except RuntimeError:  # JAX raises when no GPU platform is present
        return 0


def distribution_scope() -> contextlib.AbstractContextManager:
    """Scope in which the model is built and trained on all visible GPUs.

    With one GPU there is nothing to set up. With several, the data-parallel
    mechanism depends on the Keras backend: tf.distribute.MirroredStrategy on
    TensorFlow, keras.distribution.DataParallel on JAX.
    """
    if gpu_count() < 2:
        return contextlib.nullcontext()
    backend = keras.backend.backend()
    if backend == "tensorflow":
        gpus = tf.config.list_logical_devices("GPU")
        return tf.distribute.MirroredStrategy(
            devices=gpus, cross_device_ops=tf.distribute.HierarchicalCopyAllReduce()
        ).scope()
    if backend == "jax":
        keras.distribution.set_distribution(
            keras.distribution.DataParallel(devices=keras.distribution.list_devices("gpu"))
        )
        return contextlib.nullcontext()
    raise ValueError(f"Multi-GPU training is not supported on the {backend} backend")


def build_model(
    model_cfg: configuration.ModelConfig, data_cfg: configuration.DataConfig, min_max_ds: xr.Dataset
) -> TurboSwanModel.TurboSwanModel:
    raster_shape = (RASTER_HEIGHT, RASTER_WIDTH, len(data_cfg.input_variables))
    boundary_shape = (BOUNDARY_POINTS, len(data_cfg.boundary_variables))

    return TurboSwanModel.TurboSwanModel(
        input_shape=raster_shape,
        bnd_input_shape=boundary_shape,
        output_variables=data_cfg.output_variables,
        widths=model_cfg.widths,
        block_depth=model_cfg.block_depth,
        k=model_cfg.kernel_size,
        min_max_values=min_max_ds,
        dropout=model_cfg.dropout,
    )


def compile_model(
    model_builder: TurboSwanModel.TurboSwanModel, training_cfg: configuration.TrainingConfig
) -> keras.Model:
    """Prepare the built model for training, using the recipe's usual calculations.

    Combine masked loss (ignoring invalid cells), Adam and a decaying learning
    rate. steps_per_execution groups batches into Keras calls. Use the selected
    GPU strategy scope; return the same model, ready to fit, without training
    or output callbacks.

    On one GPU, jit_compile lets XLA (a compiler that fuses many small GPU operations into
    fewer, faster ones) compile the whole training step. That fails under MirroredStrategy on
    several GPUs, because each replica's variables live on a different device. There only
    the forward call (the pass that computes predictions) is compiled; gradients and weight
    updates run as usual.
    """
    model = model_builder.model
    lr_schedule = keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=training_cfg.learning_rate,
        decay_steps=training_cfg.lr_decay_steps,
        decay_rate=training_cfg.lr_decay_rate,
    )
    compile_forward_call_only = (
        training_cfg.jit_compile
        and keras.backend.backend() == "tensorflow"
        and gpu_count() > 1
    )
    model.compile(
        loss=model_builder.masked_loss(),
        optimizer=keras.optimizers.Adam(learning_rate=lr_schedule),
        steps_per_execution=training_cfg.steps_per_execution,
        jit_compile=training_cfg.jit_compile and not compile_forward_call_only,
    )
    if compile_forward_call_only:
        call = model.call

        @tf.function(jit_compile=True)
        def compiled(inputs, training):
            return call(inputs, training=training)

        # Keras layers such as Dropout and BatchNormalization need `training` as a plain bool
        model.call = lambda inputs, training=None, **kwargs: compiled(inputs, bool(training))
    return model


def build_callbacks(run_cfg: configuration.RunConfig, output_dir: pathlib.Path) -> list:
    callbacks = []
    model_version = run_cfg.model_version

    if run_cfg.tensorboard:
        callbacks.append(
            keras.callbacks.TensorBoard(
                log_dir=str(output_dir / "logs" / "fit" / model_version),
                histogram_freq=run_cfg.histogram_freq,
            )
        )

    if run_cfg.checkpoint:
        callbacks.append(
            keras.callbacks.ModelCheckpoint(
                filepath=str(output_dir / f"{model_version}.keras"),
                save_freq="epoch",
                save_best_only=True,
            )
        )

    return callbacks


def run_training(
    config: configuration.TrainConfig,
    *,
    extra_callbacks: list[keras.callbacks.Callback] | None = None,
    return_model: bool = False,
) -> keras.callbacks.History | tuple[keras.callbacks.History, keras.Model]:
    if config.comparisons and not return_model:
        raise ValueError(
            "Comparisons require a tracked run; use track_training_run with this recipe"
        )
    data_cfg = config.data
    augmentation_cfg = config.augmentation
    model_cfg = config.model
    training_cfg = config.training
    run_cfg = config.run

    output_dir = prepare_output_dir(run_cfg)

    check_inputs(data_cfg)
    min_max_ds, valid_mask = load_normalization(data_cfg)

    train_dataset = build_dataset(
        resolve_split_dir(data_cfg, "train"),
        data_cfg=data_cfg,
        min_max_ds=min_max_ds,
        valid_mask=valid_mask,
        batch_size=training_cfg.batch_size,
        augmentation_cfg=augmentation_cfg,
        repeat=training_cfg.steps_per_epoch is not None,
    )
    val_dataset = build_dataset(
        resolve_split_dir(data_cfg, "val"),
        data_cfg=data_cfg,
        min_max_ds=min_max_ds,
        valid_mask=valid_mask,
        batch_size=training_cfg.batch_size,
        repeat=training_cfg.validation_steps is not None,
    )

    with distribution_scope():
        model_builder = build_model(model_cfg, data_cfg, min_max_ds)
        model = compile_model(model_builder, training_cfg)

        callbacks = build_callbacks(run_cfg, output_dir)
        if extra_callbacks:
            callbacks.extend(extra_callbacks)

        history = model.fit(
            x=train_dataset,
            validation_data=val_dataset,
            epochs=training_cfg.n_epochs,
            steps_per_epoch=training_cfg.steps_per_epoch,
            validation_steps=training_cfg.validation_steps,
            callbacks=callbacks,
            verbose=training_cfg.verbose,
        )

    if run_cfg.save_final:
        model.save(output_dir / f"{run_cfg.model_version}_final.keras")

    if return_model:
        return history, model
    return history


if __name__ == "__main__":
    run_training(configuration.load_config(configuration.get_config_path()))
