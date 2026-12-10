"""Compare the Pallas kernels with the XLA versions: correctness, then time.

    KERAS_BACKEND=jax python scripts/pallas_triton/bench.py [--batch 2] [--channels 16 32]
"""

import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

import kernels


def timed(fn, *args, repeats=50):
    jax.block_until_ready(fn(*args))
    start = time.perf_counter()
    for _ in range(repeats):
        out = fn(*args)
    jax.block_until_ready(out)
    return (time.perf_counter() - start) / repeats * 1e3


@jax.jit
def xla_stats(x):
    return jnp.mean(x, 0), jnp.var(x, 0)


@jax.jit
def xla_apply(x, mean, var, gamma, beta):
    return gamma * (x - mean) * jax.lax.rsqrt(var + 1e-3) + beta


@jax.jit
def xla_add_dropout(x, res, key):
    keep = jax.random.bernoulli(key, 0.8, x.shape)
    return jnp.where(keep, (x + res) / 0.8, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--height", type=int, default=496)
    parser.add_argument("--width", type=int, default=432)
    parser.add_argument("--channels", type=int, nargs="+", default=[16, 32])
    args = parser.parse_args()

    print(jax.devices()[0])
    for c in args.channels:
        rows = args.batch * args.height * args.width
        rows -= rows % kernels.BLOCK_ROWS
        ks = jax.random.split(jax.random.key(0), 4)
        x = jax.random.normal(ks[0], (rows, c)) * 3 + 1
        res = jax.random.normal(ks[1], (rows, c))
        gamma, beta = jax.random.normal(ks[2], (c,)), jax.random.normal(ks[3], (c,))
        mb = rows * c * 4 / 1e6
        print(f"\nrows={rows} channels={c} ({mb:.0f} MB per tensor)")

        mean, var = kernels.batch_stats(x)
        ref_mean, ref_var = xla_stats(x)
        print(
            "stats max|diff|  mean %.1e  var %.1e"
            % (np.abs(mean - ref_mean).max(), np.abs(var - ref_var).max())
        )
        y = kernels.batch_norm_apply(x, mean, var, gamma, beta)
        ref = xla_apply(x, mean, var, gamma, beta)
        print("apply max|diff| %.1e" % np.abs(y - ref).max())
        out = kernels.add_dropout(x, res, 7)
        kept = float((out != 0).mean())
        ok = np.allclose(out[out != 0], ((x + res) / 0.8)[out != 0], rtol=1e-5)
        print(f"dropout keep rate {kept:.3f} (expect 0.800), kept values correct: {ok}")

        key = jax.random.key(1)
        rows_t = [
            ("stats", timed(kernels.batch_stats, x), timed(xla_stats, x), 1),
            (
                "apply",
                timed(kernels.batch_norm_apply, x, mean, var, gamma, beta),
                timed(xla_apply, x, mean, var, gamma, beta),
                2,
            ),
            (
                "add+dropout",
                timed(kernels.add_dropout, x, res, 7),
                timed(xla_add_dropout, x, res, key),
                3,
            ),
        ]
        print(f"{'op':12s} {'pallas ms':>10s} {'xla ms':>8s} {'speedup':>8s} {'pallas GB/s':>12s}")
        for name, p, xl, tensors in rows_t:
            print(f"{name:12s} {p:10.3f} {xl:8.3f} {xl / p:7.2f}x {tensors * mb / 1e3 / (p / 1e3):12.0f}")


if __name__ == "__main__":
    main()
