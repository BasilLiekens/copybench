#pragma once

#include <complex>
#include <cstdint>

#include "numpy/arrayobject.h"

//------------------------------------------------------------------------
// Convenience aliases, copied from SciPy
//------------------------------------------------------------------------

using f32 = float;
using f64 = double;
using c64 = std::complex<float>;
using c128 = std::complex<double>;

template <class T>
struct real_of {
    using type = T;
};
template <class T>
struct real_of<std::complex<T>> {
    using type = T;
};
template <class T>
using real_of_t = typename real_of<T>::type;

template <class T>
struct complex_of {
    using type = std::complex<T>;
};
template <class T>
struct complex_of<std::complex<T>> {
    using type = std::complex<T>;
};
template <class T>
using complex_of_t = typename complex_of<T>::type;

template <class T>
struct is_complex : std::false_type {};
template <class T>
struct is_complex<std::complex<T>> : std::true_type {};
template <class T>
inline constexpr bool is_complex_v = is_complex<T>::value;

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

template <typename T>
inline bool _validate(const T data_ij, bool all_finite) {
    if constexpr (is_complex_v<T>) {
        all_finite = all_finite && isfinite(real(data_ij)) && isfinite(imag(data_ij));
    } else {
        all_finite = all_finite && isfinite(data_ij);
    }

    return all_finite;
};

/*
 * @brief Copy m-by-n slice from slice_ptr into F-ordered dst. Naive single copy strategy,
 * basic implementation copied from SciPy with the addition of finiteness checks.
 *
 * @param[out]  dst         On exit, contains an F-ordered version of @p slice_ptr.
 * @param[in]   slice_ptr   Pointer to the original slice.
 * @param[in]   m           The number of rows in the slice.
 * @param[in]   n           The number of columns in the slice.
 * @param[in]   s0          Strides along the row dimension, in bytes.
 * @param[in]   s1          Strides along the column dimension, in bytes.
 * @param[in]   ld          Number of rows of @p dst, >= m.
 */
template <typename T, bool check_finite>
bool _copy_transposed(T *dst, const T *slice_ptr, const npy_intp m, const npy_intp n,
                      const npy_intp s0, const npy_intp s1, const npy_intp ld) {
    const char *base = reinterpret_cast<const char *>(slice_ptr);
    bool all_finite = true;

    // Walk along the smallest stride, account for strides possibly being negative
    std::uint64_t abs_s0 = s0 < 0 ? 0 - static_cast<uint64_t>(s0) : s0;
    std::uint64_t abs_s1 = s1 < 0 ? 0 - static_cast<uint64_t>(s1) : s1;

    if (abs_s1 <= abs_s0) {
        for (npy_intp i = 0; i < m; i++) {
            const char *src_row = base + i * s0;
            for (npy_intp j = 0; j < n; j++) {
                const T data_ij = *reinterpret_cast<const T *>(src_row + j * s1);
                dst[i + j * ld] = data_ij;

                if constexpr (check_finite) {
                    all_finite = _validate(data_ij, all_finite);
                }
            }
        }
    } else {
        for (npy_intp i = 0; i < n; i++) {
            const char *src_col = base + i * s1;
            T *dst_col = dst + i * ld;
            for (npy_intp j = 0; j < m; j++) {
                const T data_ij = *reinterpret_cast<const T *>(src_col + j * s0);
                dst_col[j] = data_ij;

                if constexpr (check_finite) {
                    all_finite = _validate(data_ij, all_finite);
                }
            }
        }
    }

    return all_finite;
}

template <typename T>
bool copy_transposed(T *dst, const T *src, const npy_intp m, const npy_intp n, const npy_intp s0,
                     const npy_intp s1, const npy_intp ld, const bool check_finite) {
    return check_finite ? _copy_transposed<T, true>(dst, src, m, n, s0, s1, ld)
                        : _copy_transposed<T, false>(dst, src, m, n, s0, s1, ld);
}

/*
 * @brief Alternative implementation of the `copy-and-transpose` operation performed by
 * @ref _copy_transposed based on the proposal from
 * https://github.com/scipy/scipy/issues/24340#issuecomment-3744412228. Modified to take
 * into account strides of the array and finiteness checks.
 *
 * @param[out]  dst         On exit, contains an F-ordered version of @p slice_ptr.
 * @param[in]   slice_ptr   Pointer to the original slice.
 * @param[in]   m           The number of rows in the slice.
 * @param[in]   n           The number of columns in the slice.
 * @param[in]   s0          Strides along the row dimension, in bytes.
 * @param[in]   s1          Strides along the column dimension, in bytes.
 * @param[in]   ld          Number of rows of @p dst, >= m.
 */
template <typename T, bool check_finite>
bool _copy_transposed_v2(T *dst, const T *src, const npy_intp m, const npy_intp n,
                         const npy_intp s0, const npy_intp s1, const npy_intp ld) {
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
    bool all_finite = true;

    // Walk along the smallest stride, account for strides possibly being negative
    std::uint64_t abs_s0 = s0 < 0 ? 0 - static_cast<uint64_t>(s0) : s0;
    std::uint64_t abs_s1 = s1 < 0 ? 0 - static_cast<uint64_t>(s1) : s1;

    const npy_intp block_size = 8;
    const npy_intp m_max = m & ~(block_size - 1); // Round down to multiple of 8
    const npy_intp n_max = n & ~(block_size - 1);

    // Main 8x8 blocks: reverse pattern (sequential writes, strided reads)
    if (abs_s1 <= abs_s0) { // Walk along rows
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            for (npy_intp rb = 0; rb < m_max; rb += block_size) {
                const char *src_origin = base + rb * s0 + cb * s1;
                T *dst_origin = dst + rb + cb * ld; // F-ordered; row + ldb * column

                for (npy_intp i = 0; i < block_size; i++) {
                    const char *src_row = src_origin + i * s0;
                    for (npy_intp j = 0; j < block_size; j++) {
                        const T data_ij = *reinterpret_cast<const T *>(src_row + j * s1);
                        dst_origin[i + j * ld] = data_ij;

                        if constexpr (check_finite) {
                            all_finite = _validate(data_ij, all_finite);
                        }
                    }
                }
            }
        }
    } else { // Walk along columns
        for (npy_intp rb = 0; rb < m_max; rb += block_size) {
            for (npy_intp cb = 0; cb < n_max; cb += block_size) {
                const char *src_origin = base + rb * s0 + cb * s1;
                T *dst_origin = dst + rb + cb * ld; // F-ordered; row + ldb * column

                for (npy_intp i = 0; i < block_size; i++) {
                    const char *src_col = src_origin + i * s1;
                    T *dst_col = dst_origin + i * ld;
                    for (npy_intp j = 0; j < block_size; j++) {
                        const T data_ij = *reinterpret_cast<const T *>(src_col + j * s0);
                        dst_col[j] = data_ij;

                        if constexpr (check_finite) {
                            all_finite = _validate(data_ij, all_finite);
                        }
                    }
                }
            }
        }
    }

    // Handle B and C blocks if present
    if (m_max < m) {
        // Bottom edge (remainder rows, columns of A)
        const npy_intp m_remain = m - m_max;
        const char *src_origin = base + m_max * s0;
        T *dst_origin = dst + m_max;

        if (abs_s1 <= abs_s0) { // Walk along rows
            for (npy_intp cb = 0; cb < n_max; cb += block_size) {
                const char *src_block_origin = src_origin + cb * s1;
                T *dst_block_origin = dst_origin + cb * ld;

                for (npy_intp i = 0; i < m_remain; i++) {
                    const char *src_row = src_block_origin + i * s0;
                    for (npy_intp j = 0; j < block_size; j++) {
                        const T data_ij = *reinterpret_cast<const T *>(src_row + j * s1);
                        dst_block_origin[i + j * ld] = data_ij;

                        if constexpr (check_finite) {
                            all_finite = _validate(data_ij, all_finite);
                        }
                    }
                }
            }
        } else { // Walk along columns
            for (npy_intp cb = 0; cb < n_max; cb += block_size) {
                const char *src_block_origin = src_origin + cb * s1;
                T *dst_block_origin = dst_origin + cb * ld;

                for (npy_intp i = 0; i < block_size; i++) {
                    const char *src_col = src_block_origin + i * s1;
                    T *dst_col = dst_block_origin + i * ld;
                    for (npy_intp j = 0; j < m_remain; j++) {
                        const T data_ij = *reinterpret_cast<const T *>(src_col + j * s0);
                        dst_col[j] = data_ij;

                        if constexpr (check_finite) {
                            all_finite = _validate(data_ij, all_finite);
                        }
                    }
                }
            }
        }
    }

    if (n_max < n) {
        // Right edge + corner (remainder columns, all rows)
        const npy_intp n_remain = n - n_max;
        const char *src_origin = base + n_max * s1;
        T *dst_origin = dst + n_max * ld;

        if (abs_s1 <= abs_s0) { // Walk along rows
            for (npy_intp i = 0; i < m; i++) {
                const char *src_row = src_origin + i * s0;
                for (npy_intp j = 0; j < n_remain; j++) {
                    const T data_ij = *reinterpret_cast<const T *>(src_row + j * s1);
                    dst_origin[i + j * ld] = data_ij;

                    if constexpr (check_finite) {
                        all_finite = _validate(data_ij, all_finite);
                    }
                }
            }
        } else { // Walk along columns
            for (npy_intp i = 0; i < n_remain; i++) {
                const char *src_col = src_origin + i * s1;
                T *dst_col = dst_origin + i * ld;
                for (npy_intp j = 0; j < m; j++) {
                    const T data_ij = *reinterpret_cast<const T *>(src_col + j * s0);
                    dst_col[j] = data_ij;

                    if constexpr (check_finite) {
                        all_finite = _validate(data_ij, all_finite);
                    }
                }
            }
        }
    }

    return all_finite;
}

template <typename T>
bool copy_transposed_v2(T *dst, const T *src, const npy_intp m, const npy_intp n, const npy_intp s0,
                        const npy_intp s1, const npy_intp ld, const bool check_finite) {
    return check_finite ? _copy_transposed_v2<T, true>(dst, src, m, n, s0, s1, ld)
                        : _copy_transposed_v2<T, false>(dst, src, m, n, s0, s1, ld);
}
