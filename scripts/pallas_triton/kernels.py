"""Forward-only Pallas (Triton backend) kernels for the memory-bound ops of the TurboSWAN
residual block: BatchNormalization statistics, BatchNormalization apply, and residual
add + dropout. Tensors are NHWC viewed as (rows, channels) with rows = N*H*W.

Experiment only: no backward pass, so these cannot be used for training yet.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

BLOCK_ROWS = 1024


def _check(x):
    rows, channels = x.shape
    assert rows % BLOCK_ROWS == 0, "pad rows to a multiple of BLOCK_ROWS"
    assert channels & (channels - 1) == 0, "channels must be a power of two"


def _stats_kernel(x_ref, sum_ref, m2_ref):
    x = x_ref[...].astype(jnp.float32)
    block_sum = jnp.sum(x, axis=0)
    centred = x - block_sum / x.shape[0]
    sum_ref[0, :] = block_sum
    m2_ref[0, :] = jnp.sum(centred * centred, axis=0)


@jax.jit
def batch_stats(x):
    """Per-channel mean and (biased) variance in one pass over x.

    Each block gives its sum and sum of squared deviations from its own mean; the blocks
    are then merged exactly (Chan et al.), avoiding the cancellation of E[x^2] - E[x]^2.
    """
    _check(x)
    rows, channels = x.shape
    blocks = rows // BLOCK_ROWS
    part = jax.ShapeDtypeStruct((blocks, channels), jnp.float32)
    block_sum, block_m2 = pl.pallas_call(
        _stats_kernel,
        out_shape=(part, part),
        grid=(blocks,),
        in_specs=[pl.BlockSpec((BLOCK_ROWS, channels), lambda i: (i, 0))],
        out_specs=[pl.BlockSpec((1, channels), lambda i: (i, 0))] * 2,
        compiler_params=plgpu.CompilerParams(num_warps=4),
    )(x)
    mean = block_sum.sum(0) / rows
    block_mean = block_sum / BLOCK_ROWS
    var = (block_m2.sum(0) + BLOCK_ROWS * ((block_mean - mean) ** 2).sum(0)) / rows
    return mean, var


def _apply_kernel(x_ref, scale_ref, shift_ref, o_ref):
    x = x_ref[...].astype(jnp.float32)
    o_ref[...] = (x * scale_ref[...] + shift_ref[...]).astype(o_ref.dtype)


@jax.jit
def batch_norm_apply(x, mean, var, gamma, beta, eps=1e-3):
    """gamma * (x - mean) / sqrt(var + eps) + beta as a single scale and shift."""
    _check(x)
    rows, channels = x.shape
    scale = gamma * jax.lax.rsqrt(var + eps)
    shift = beta - mean * scale
    row_spec = pl.BlockSpec((BLOCK_ROWS, channels), lambda i: (i, 0))
    channel_spec = pl.BlockSpec((1, channels), lambda i: (0, 0))
    return pl.pallas_call(
        _apply_kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // BLOCK_ROWS,),
        in_specs=[row_spec, channel_spec, channel_spec],
        out_specs=row_spec,
        compiler_params=plgpu.CompilerParams(num_warps=4),
    )(x, scale[None], shift[None])


def _hash32(v):
    # Integer mixing (murmur3 finaliser) as a cheap counter-based random number.
    v = v ^ (v >> 16)
    v = v * jnp.uint32(0x85EBCA6B)
    v = v ^ (v >> 13)
    v = v * jnp.uint32(0xC2B2AE35)
    return v ^ (v >> 16)


def _add_dropout_kernel(seed_ref, x_ref, res_ref, o_ref, *, rate):
    i = pl.program_id(0)
    block, channels = x_ref.shape
    rows = jax.lax.broadcasted_iota(jnp.uint32, (block, channels), 0)
    cols = jax.lax.broadcasted_iota(jnp.uint32, (block, channels), 1)
    counter = (i.astype(jnp.uint32) * jnp.uint32(block) + rows) * jnp.uint32(channels) + cols
    bits = _hash32(counter ^ _hash32(seed_ref[0].astype(jnp.uint32)))
    keep = bits >= jnp.uint32(int(rate * 2**32))
    y = x_ref[...] + res_ref[...]
    o_ref[...] = jnp.where(keep, y / (1.0 - rate), 0.0).astype(o_ref.dtype)


@functools.partial(jax.jit, static_argnames="rate")
def add_dropout(x, residual, seed, rate=0.2):
    """dropout(x + residual) with a counter-based mask (not Keras' random stream)."""
    _check(x)
    rows, channels = x.shape
    row_spec = pl.BlockSpec((BLOCK_ROWS, channels), lambda i: (i, 0))
    return pl.pallas_call(
        functools.partial(_add_dropout_kernel, rate=rate),
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(rows // BLOCK_ROWS,),
        in_specs=[pl.BlockSpec((1,), lambda i: (0,)), row_spec, row_spec],
        out_specs=row_spec,
        compiler_params=plgpu.CompilerParams(num_warps=4),
    )(jnp.asarray([seed], jnp.int32), x, residual)
