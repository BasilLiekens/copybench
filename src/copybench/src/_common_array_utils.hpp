#pragma once

#include <complex>

#include "numpy/arrayobject.h"

//------------------------------------------------------------------------
// Convenience aliases
//------------------------------------------------------------------------

using f32 = float;
using f64 = double;
using c64 = std::complex<float>;
using c128 = std::complex<double>;

//------------------------------------------------------------------------
// Helper functions
//------------------------------------------------------------------------

template <typename T>
T *compute_slice_ptr(const npy_intp idx, T *src, const npy_intp *strides, const npy_intp *shape,
                     const npy_intp ndim) {
    char *base = reinterpret_cast<char *>(src);

    npy_intp offset = 0;
    npy_intp temp_idx = idx;

    for (int i = ndim - 3; i >= 0; i--) {
        offset += (temp_idx % shape[i]) * strides[i];
        temp_idx /= shape[i];
    }

    return reinterpret_cast<T *>(base + offset);
}

template <typename T>
void dispatch_dtype(const int typenum, T &&f) {
    switch (typenum) {
        case NPY_FLOAT32: return f(f32());
        case NPY_FLOAT64: return f(f64());
        case NPY_COMPLEX64: return f(c64());
        case NPY_COMPLEX128: return f(c128());
        default: PyErr_SetString(PyExc_TypeError, "unexpected dtype.");
    }
}

//------------------------------------------------------------------------
// Copying strategies
//------------------------------------------------------------------------

/*
 * Copy m-by-n slice from slice_ptr to dst. Used for the naive single copy strategy.
 *
 * Copied straight from scipy.
 */
template <typename T>
void copy_transposed(T *dst, const T *slice_ptr, const npy_intp m, const npy_intp n,
                     const npy_intp s0, const npy_intp s1, const npy_intp ld) {
    const char *base = reinterpret_cast<const char *>(slice_ptr);

    for (npy_intp i = 0; i < m; i++) {
        for (npy_intp j = 0; j < n; j++) {
            dst[i + j * ld] = *reinterpret_cast<const T *>(base + i * s0 + j * s1);
        }
    }
}

/*
 * New implementation of the `copy-and-transpose` operation proposed in
 * https://github.com/scipy/scipy/issues/24340#issuecomment-3744412228
 *
 * Added taking into account the strides of the input array.
 *
 * New strategy proposal that uses partitioning and a single copy strategy.
 */
template <typename T>
void copy_transposed_v2(T *dst, const T *src, const npy_intp m, const npy_intp n, const npy_intp s0,
                        const npy_intp s1, const npy_intp ld) {
    // For larger matrices (n >= 8), the array is partitioned as:
    // [       |   ]
    // [   A   |   ]
    // [       | C ]
    // [-------|   ]
    // [   B   |   ]
    //
    // where A is the largest (k*8)x(k*8) block, for some k <= n/8
    // and if exist, B is the bottom edge, C is the right pane.
    // Perform strided reads and sequential writes.
    const char *base = reinterpret_cast<const char *>(src);

    const npy_intp block_size = 8;
    const npy_intp m_max = m & ~(block_size - 1); // Round down to multiple of 8
    const npy_intp n_max = n & ~(block_size - 1);

    // Main 8x8 blocks: reverse pattern (sequential writes, strided reads)
    for (npy_intp rb = 0; rb < m_max; rb += block_size) {
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            const char *src_origin = base + rb * s0 + cb * s1;
            T *dst_origin = dst + rb + cb * ld; // F-ordered; row + ldb * column

            for (npy_intp i = 0; i < block_size; i++) {     // column index
                for (npy_intp j = 0; j < block_size; j++) { // row index
                    dst_origin[j + i * ld] =
                        *reinterpret_cast<const T *>(src_origin + j * s0 + i * s1);
                }
            }
        }
    }

    // Handle B and C blocks if present
    if (m_max < m) {
        // Bottom edge (remainder rows, cols of A)
        const npy_intp m_remain = m - m_max;
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            const char *src_origin = base + m_max * s0 + cb * s1;
            T *dst_origin = dst + m_max + cb * ld;

            for (npy_intp i = 0; i < block_size; i++) {
                for (npy_intp j = 0; j < m_remain; j++) {
                    dst_origin[j + i * ld] =
                        *reinterpret_cast<const T *>(src_origin + j * s0 + i * s1);
                }
            }
        }
    }

    if (n_max < n) {
        // Right edge + corner (remainder cols, all rows)
        // Merged to maintain sequential writes pattern
        const npy_intp n_remain = n - n_max;
        for (npy_intp j = 0; j < n_remain; j++) {
            const char *src_col = base + (n_max + j) * s1;
            T *dst_col = dst + (n_max + j) * ld;

            for (int i = 0; i < m; i++) {
                dst_col[i] = *reinterpret_cast<const T *>(src_col + i * s0);
            }
        }
    }
}
