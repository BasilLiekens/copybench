import timeit
from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np

import copybench


def runtest(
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
    assert a_p.strides[-2] == np.finfo(dtype).bits / 8
    assert a_p.strides[-1] == m * np.finfo(dtype).bits / 8

    timer = timeit.Timer(lambda: f(a))
    return min(timer.repeat(repeat=5, number=nRuns)) / nRuns


def main():
    colors = {
        copybench.single_copy: "tab:blue",
        copybench.blocked_copy: "tab:orange",
    }
    labels = {
        copybench.single_copy: "naive copy",
        copybench.blocked_copy: "blocked copy",
    }
    markers = {"C": "o", "F": "x", "None": "v"}

    funcs = [copybench.single_copy, copybench.blocked_copy]
    orderings = ["None", "C", "F"]

    sizes = [10, 12, 14, 16, 20, 26, 32, 64, 128, 256, 512, 1024, 2048]
    nRuns = 10

    fig, ax = plt.subplots()
    fig.set_size_inches(8.5, 5.5)

    for order in orderings:
        for func in funcs:
            times = [
                runtest(size, size, np.dtype("float64"), order, func, nRuns)
                for size in sizes
            ]
            ax.loglog(
                sizes,
                times,
                c=colors[func],
                marker=markers[order],
                lw=2,
                label=f"{labels[func]}, {order}-ordered",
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
