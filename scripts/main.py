import timeit
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike

import copybench


## Function definitions
def single_copy_np(a: ArrayLike):
    a1 = np.asarray_chkfinite(a)
    return copybench.single_copy(a1, False)


def single_copy_native(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.single_copy(a1, True)


def single_copy_none(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.single_copy(a1, False)


def blocked_copy_np(a: ArrayLike):
    a1 = np.asarray_chkfinite(a)
    return copybench.blocked_copy(a1, False)


def blocked_copy_native(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.blocked_copy(a1, True)


def blocked_copy_none(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.blocked_copy(a1, False)


def avx_copy_np(a: ArrayLike):
    a1 = np.asarray_chkfinite(a)
    return copybench.avx_copy(a1, False)


def avx_copy_native(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.avx_copy(a1, True)


def avx_copy_none(a: ArrayLike):
    a1 = np.asarray(a)
    return copybench.avx_copy(a1, False)


## Helper function for timing
def run_experiment(
    m: int, n: int, dtype: np.dtype, order: str, f: Callable, nRuns: int
) -> float:
    rng = np.random.default_rng(seed=42)
    a = rng.normal(size=(m, n)).astype(dtype)
    if order == "F":
        a = np.asfortranarray(a)
    elif order == "None":
        a = rng.normal(size=(20, m, n)).astype(dtype, order="F")
        a = a[0, :, :]
    a_p = f(a)

    assert np.all(a == a_p), f"Copy not equal: {m=}, {n=}, {order=}, {f=}"
    if np.isdtype(dtype, "complex floating"):
        assert a_p.strides[-2] == np.finfo(dtype).bits / 4
        assert a_p.strides[-1] == m * np.finfo(dtype).bits / 4
    else:
        assert a_p.strides[-2] == np.finfo(dtype).bits / 8
        assert a_p.strides[-1] == m * np.finfo(dtype).bits / 8

    timer = timeit.Timer(lambda: f(a))
    return min(timer.repeat(repeat=5, number=nRuns)) / nRuns


def main():
    colors = {
        single_copy_np: "tab:blue",
        single_copy_native: "tab:orange",
        single_copy_none: "tab:green",
        blocked_copy_np: "tab:blue",
        blocked_copy_native: "tab:orange",
        blocked_copy_none: "tab:green",
        avx_copy_np: "tab:blue",
        avx_copy_native: "tab:orange",
        avx_copy_none: "tab:green",
    }
    linestyles = {
        single_copy_np: "-",
        single_copy_native: "-",
        single_copy_none: "-",
        blocked_copy_np: "--",
        blocked_copy_native: "--",
        blocked_copy_none: "--",
        avx_copy_np: "-.",
        avx_copy_native: "-.",
        avx_copy_none: "-.",
    }
    labels = {
        single_copy_np: "single copy (np)",
        single_copy_native: "single copy (native)",
        single_copy_none: "single copy (none)",
        blocked_copy_np: "blocked copy (np)",
        blocked_copy_native: "blocked copy (native)",
        blocked_copy_none: "blocked copy (none)",
        avx_copy_np: "AVX copy (np)",
        avx_copy_native: "AVX copy (native)",
        avx_copy_none: "AVX copy (none)",
    }
    markers = {"C": "o", "F": "x", "None": "v"}

    funcs = colors.keys()
    orderings = ["C", "F", "None"]

    sizes = [10, 12, 14, 16, 20, 26, 32, 64, 128, 256, 512, 1024, 2048]
    nRuns = 10

    fig, ax = plt.subplots()
    fig.set_size_inches(8.5, 5.5)

    for order in orderings:
        for func in funcs:
            times = [
                run_experiment(size, size, np.dtype("float64"), order, func, nRuns)
                for size in sizes
            ]
            ax.loglog(
                sizes,
                times,
                c=colors[func],
                marker=markers[order],
                linestyle=linestyles[func],
                lw=2,
                label=f"{labels[func]}, {order}-order",
            )

    ax.set(
        xlabel="matrix dimension",
        ylabel="Average execution time [s]",
        title="Comparison of execution times of copying slices",
    )
    ax.legend()
    ax.grid(True)
    ax.autoscale(tight=True, axis="x")
    fig.tight_layout()

    plt.show(block=True)


if __name__ == "__main__":
    plt.ion()
    main()
