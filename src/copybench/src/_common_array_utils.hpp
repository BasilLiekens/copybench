#pragma once

#include <immintrin.h>
#include <complex>
#include <cstdint>

#include <iostream>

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
    // For larger matrices (n >= block size), the array is partitioned as:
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

    const npy_intp block_size = 32 / sizeof(T);
    const npy_intp m_max = m & ~(block_size - 1); // Round down to multiple of block size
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

//------------------------------------------------------------------------
// AVX2-based copy-and-transpose implementations
//------------------------------------------------------------------------

/**
 * @brief   Check finiteness of all 32 bit floats packed into an avx2 256 bit register.
 *          Can be used for both 32 bit floats and 64 bit complex numbers. Uses the fact
 *          that the exponent of NaN and inf is all ones.
 *
 * @param[in] r The 256 bit register containing 32 bit floats or 64 bit complex numbers.
 *
 * @returns a mask with all-ones at a given location when the exponent of the
 *          corresponding 32 bit float was all ones which is indicative of infinity
 *          or NaN.
 */
__attribute__((target("avx2"))) static inline __m256i _validate_avx_sc(const __m256 r) {
    const __m256i exp_mask = _mm256_set1_epi32(0x7f800000);
    __m256i exp = _mm256_and_si256(_mm256_castps_si256(r), exp_mask);
    return _mm256_cmpeq_epi32(exp, exp_mask);
}

/**
 * @brief   Check finiteness of all 64 bit floats packed into an avx2 256 bit register.
 *          Can be used for both 64 bit floats and 128 bit complex numbers.
 *
 * @param[in] r The 256 bit register containing 64 bit floats or 128 bit complex numbers.
 *
 * @returns a mask with all-ones at a given location when the exponent of the
 *          corresponding 64 bit float was all ones which is indicative of infinity
 *          or NaN.
 */
__attribute__((target("avx2"))) static inline __m256i _validate_avx_dz(const __m256d r) {
    const __m256i exp_mask = _mm256_set1_epi64x(0x7ff0000000000000);
    __m256i exp = _mm256_and_si256(_mm256_castpd_si256(r), exp_mask);
    return _mm256_cmpeq_epi64(exp, exp_mask);
}

/**
 * @brief copy-and-transpose operation making use of AVX2 instructions to perform copy-and-tranpose
 * on input with C-contiguous rows, specialized for real single precision inputs.
 *
 * @param[out]  dst Upon exit, contains an F-ordered version of the input float array @p src.
 * @param[in]   src The float input slice to be copied.
 * @param[in]   m   The number of rows of the input slice.
 * @param[in]   n   The number of columns of the input slice.
 * @param[in]   s0  Strides along the columns, in bytes.
 * @param[in]   s1  Strides along the rows, in bytes.
 * @param[in]   ld  Leading dimension of @p dst.
 *
 * Returns a boolean value indicating whether all elements of the input slice are finite when
 * `check_finite` is enabled.
 */
template <bool check_finite>
__attribute__((target("avx2"), noinline)) bool
_copy_transposed_avx_s(f32 *dst, const f32 *src, const npy_intp m, const npy_intp n,
                       const npy_intp s0, const npy_intp s1, const npy_intp ld) {
    const char *base = reinterpret_cast<const char *>(src);
    __m256i mask = _mm256_setzero_si256();

    const npy_intp block_size = 8;
    const npy_intp m_max = m & ~(block_size - 1);
    const npy_intp n_max = n & ~(block_size - 1);

    for (npy_intp rb = 0; rb < m_max; rb += block_size) {
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            const char *src_origin = base + cb * s1 + rb * s0;
            f32 *dst_origin = dst + cb * ld + rb;

            // Load C-contigous rows
            __m256 r0 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 0 * s0));
            __m256 r1 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 1 * s0));
            __m256 r2 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 2 * s0));
            __m256 r3 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 3 * s0));
            __m256 r4 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 4 * s0));
            __m256 r5 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 5 * s0));
            __m256 r6 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 6 * s0));
            __m256 r7 = _mm256_loadu_ps(reinterpret_cast<const f32 *>(src_origin + 7 * s0));

            if constexpr (check_finite) {
                mask = _mm256_or_si256(_validate_avx_sc(r0), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r1), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r2), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r3), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r4), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r5), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r6), mask);
                mask = _mm256_or_si256(_validate_avx_sc(r7), mask);
            }

            // Perform transposition
            __m256 t0 = _mm256_unpacklo_ps(r0, r1);
            __m256 t1 = _mm256_unpackhi_ps(r0, r1);
            __m256 t2 = _mm256_unpacklo_ps(r2, r3);
            __m256 t3 = _mm256_unpackhi_ps(r2, r3);
            __m256 t4 = _mm256_unpacklo_ps(r4, r5);
            __m256 t5 = _mm256_unpackhi_ps(r4, r5);
            __m256 t6 = _mm256_unpacklo_ps(r6, r7);
            __m256 t7 = _mm256_unpackhi_ps(r6, r7);

            __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44);
            __m256 s1 = _mm256_shuffle_ps(t0, t2, 0xee);
            __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44);
            __m256 s3 = _mm256_shuffle_ps(t1, t3, 0xee);
            __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44);
            __m256 s5 = _mm256_shuffle_ps(t4, t6, 0xee);
            __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44);
            __m256 s7 = _mm256_shuffle_ps(t5, t7, 0xee);

            r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
            r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
            r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
            r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
            r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
            r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
            r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
            r7 = _mm256_permute2f128_ps(s3, s7, 0x31);

            // Store F-contiguous columns
            _mm256_storeu_ps(dst_origin + 0 * ld, r0);
            _mm256_storeu_ps(dst_origin + 1 * ld, r1);
            _mm256_storeu_ps(dst_origin + 2 * ld, r2);
            _mm256_storeu_ps(dst_origin + 3 * ld, r3);
            _mm256_storeu_ps(dst_origin + 4 * ld, r4);
            _mm256_storeu_ps(dst_origin + 5 * ld, r5);
            _mm256_storeu_ps(dst_origin + 6 * ld, r6);
            _mm256_storeu_ps(dst_origin + 7 * ld, r7);
        }
    }

    bool all_finite = _mm256_movemask_ps(_mm256_castsi256_ps(mask) == 0);

    // Cover remaining blocks
    for (npy_intp i = m_max; i < m; i++) {
        const char *src_row = base + i * s0;
        for (npy_intp j = 0; j < n_max; j++) {
            const f32 data_ij = *reinterpret_cast<const f32 *>(src_row + j * s1);
            dst[i + j * ld] = data_ij;

            if constexpr (check_finite) {
                all_finite = _validate(data_ij, all_finite);
            }
        }
    }

    for (npy_intp i = n_max; i < n; i++) {
        f32 *dst_col = dst + i * ld;
        for (npy_intp j = 0; j < m; j++) {
            const f32 data_ij = *reinterpret_cast<const f32 *>(base + i * s1 + j * s0);
            dst_col[j] = data_ij;

            if constexpr (check_finite) {
                all_finite = _validate(data_ij, all_finite);
            }
        }
    }

    return all_finite;
}

/**
 * @brief copy-and-transpose operation making use of AVX2 instructions to perform copy-and-tranpose
 * on C-ordered input, specialized for double precision inputs.
 *
 * This can also be used for complex float numbers (c64) since that also requires moving 64 bits
 * "atomically."
 *
 * @param[out]  dst Upon exit, contains an F-ordered version of the input double/complex float array @p src.
 * @param[in]   src The double/complex float input slice to be copied.
 * @param[in]   m   The number of rows of the input slice.
 * @param[in]   n   The number of columns of the input slice.
 * @param[in]   s0  Strides along the columns, in bytes.
 * @param[in]   s1  Strides along the rows, in bytes.
 * @param[in]   ld  Leading dimension of @p dst.
 *
 * Returns a boolean value indicating whether all elements of the input slice are finite when
 * `check_finite` is enabled.
 */
template <bool check_finite, bool is_complex>
__attribute__((target("avx2"), noinline)) bool
_copy_transposed_avx_cd(f64 *dst, const f64 *src, const npy_intp m, const npy_intp n,
                        const npy_intp s0, const npy_intp s1, const npy_intp ld) {
    const char *base = reinterpret_cast<const char *>(src);
    __m256i mask = _mm256_setzero_si256();

    const npy_intp block_size = 4;
    const npy_intp m_max = m & ~(block_size - 1);
    const npy_intp n_max = n & ~(block_size - 1);

    for (npy_intp rb = 0; rb < m_max; rb += block_size) {
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            const char *src_origin = base + cb * s1 + rb * s0;
            f64 *dst_origin = dst + cb * ld + rb;

            // Load C-contigous rows
            __m256d r0 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 0 * s0));
            __m256d r1 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 1 * s0));
            __m256d r2 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 2 * s0));
            __m256d r3 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 3 * s0));

            if constexpr (check_finite) {
                if constexpr (is_complex) {
                    mask = _mm256_or_si256(_validate_avx_sc(reinterpret_cast<__m256>(r0)), mask);
                    mask = _mm256_or_si256(_validate_avx_sc(reinterpret_cast<__m256>(r1)), mask);
                    mask = _mm256_or_si256(_validate_avx_sc(reinterpret_cast<__m256>(r2)), mask);
                    mask = _mm256_or_si256(_validate_avx_sc(reinterpret_cast<__m256>(r3)), mask);
                } else {
                    mask = _mm256_or_si256(_validate_avx_dz(r0), mask);
                    mask = _mm256_or_si256(_validate_avx_dz(r1), mask);
                    mask = _mm256_or_si256(_validate_avx_dz(r2), mask);
                    mask = _mm256_or_si256(_validate_avx_dz(r3), mask);
                }
            }

            // Perform transposition
            __m256d t0 = _mm256_unpacklo_pd(r0, r1);
            __m256d t1 = _mm256_unpackhi_pd(r0, r1);
            __m256d t2 = _mm256_unpacklo_pd(r2, r3);
            __m256d t3 = _mm256_unpackhi_pd(r2, r3);
            r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
            r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
            r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
            r3 = _mm256_permute2f128_pd(t1, t3, 0x31);

            // Store F-contiguous columns
            _mm256_storeu_pd(dst_origin + 0 * ld, r0);
            _mm256_storeu_pd(dst_origin + 1 * ld, r1);
            _mm256_storeu_pd(dst_origin + 2 * ld, r2);
            _mm256_storeu_pd(dst_origin + 3 * ld, r3);
        }
    }

    bool all_finite = true;
    if constexpr (is_complex) {
        all_finite = _mm256_movemask_ps(_mm256_castsi256_ps(mask) == 0);
    } else {
        all_finite = _mm256_movemask_pd(_mm256_castsi256_pd(mask) == 0);
    }

    // Cover remaining blocks
    for (npy_intp i = m_max; i < m; i++) {
        const char *src_row = base + i * s0;
        for (npy_intp j = 0; j < n_max; j++) {
            const f64 data_ij = *reinterpret_cast<const f64 *>(src_row + j * s1);
            dst[i + j * ld] = data_ij;

            if constexpr (check_finite) {
                if constexpr (is_complex) {
                    all_finite = _validate(static_cast<const c64>(data_ij), all_finite);
                } else {
                    all_finite = _validate(data_ij, all_finite);
                }
            }
        }
    }

    for (npy_intp i = n_max; i < n; i++) {
        f64 *dst_col = dst + i * ld;
        for (npy_intp j = 0; j < m; j++) {
            const f64 data_ij = *reinterpret_cast<const f64 *>(base + i * s1 + j * s0);
            dst_col[j] = data_ij;

            if constexpr (check_finite) {
                if constexpr (is_complex) {
                    all_finite = _validate(static_cast<const c64>(data_ij), all_finite);
                } else {
                    all_finite = _validate(data_ij, all_finite);
                }
            }
        }
    }

    return all_finite;
}

/**
 * @brief copy-and-transpose kernel for double precision complex numbers (c128), treats
 * it as two f64 that should be moved "atomically."
 *
 * @param[out]  dst Upon exit, contains an F-ordered version of the input complex double array @p src.
 * @param[in]   src The complex double input slice to be copied.
 * @param[in]   m   The number of rows of the input slice.
 * @param[in]   n   The number of columns of the input slice.
 * @param[in]   s0  Strides along the columns, in bytes.
 * @param[in]   s1  Strides along the rows, in bytes.
 * @param[in]   ld  Leading dimension of @p dst.
 *
 * Returns a boolean value indicating whether all elements of the input slice are finite when
 * `check_finite` is enabled.
 */
template <bool check_finite>
__attribute__((target("avx2"), noinline)) bool
_copy_transposed_avx_z(c128 *dst, const c128 *src, const npy_intp m, const npy_intp n,
                       const npy_intp s0, const npy_intp s1, const npy_intp ld) {
    const char *base = reinterpret_cast<const char *>(src);
    __m256i mask = _mm256_setzero_si256();

    const npy_intp block_size = 2;
    const npy_intp m_max = m & ~(block_size - 1);
    const npy_intp n_max = n & ~(block_size - 1);

    for (npy_intp rb = 0; rb < m_max; rb += block_size) {
        for (npy_intp cb = 0; cb < n_max; cb += block_size) {
            // Treat c128 as two atomically organized f64's, thus in pointer arithmetic all
            // offsets should be increased by a factor 2 to compensate.
            const char *src_origin = base + cb * s1 + rb * s0;
            f64 *dst_origin = reinterpret_cast<f64 *>(dst + cb * ld + rb);

            // Load C-contiguous rows
            __m256d r0 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 0 * s0));
            __m256d r1 = _mm256_loadu_pd(reinterpret_cast<const f64 *>(src_origin + 1 * s0));

            if constexpr (check_finite) {
                mask = _mm256_or_si256(_validate_avx_dz(r0), mask);
                mask = _mm256_or_si256(_validate_avx_dz(r1), mask);
            }

            // Tranpose
            __m256d t0 = _mm256_permute2f128_pd(r0, r1, 0x20);
            __m256d t1 = _mm256_permute2f128_pd(r0, r1, 0x31);

            // Store F-contiguous columns
            _mm256_storeu_pd(dst_origin + 0 * ld, t0);
            _mm256_storeu_pd(dst_origin + 1 * 2 * ld, t1);
        }
    }

    bool all_finite = _mm256_movemask_pd(_mm256_castsi256_pd(mask) == 0);

    // Cover remaining blocks
    for (npy_intp i = m_max; i < m; i++) {
        const char *src_row = base + i * s0;
        for (npy_intp j = 0; j < n_max; j++) {
            const c128 data_ij = *reinterpret_cast<const c128 *>(src_row + j * s1);
            dst[i + j * ld] = data_ij;

            if constexpr (check_finite) {
                all_finite = _validate(data_ij, all_finite);
            }
        }
    }

    for (npy_intp i = n_max; i < n; i++) {
        c128 *dst_col = dst + i * ld;
        for (npy_intp j = 0; j < m; j++) {
            const c128 data_ij = *reinterpret_cast<const c128 *>(base + i * s1 + j * s0);
            dst_col[j] = data_ij;

            if constexpr (check_finite) {
                all_finite = _validate(data_ij, all_finite);
            }
        }
    }

    return all_finite;
}

template <typename T>
bool copy_transposed_avx(T *dst, const T *src, const npy_intp m, const npy_intp n,
                         const npy_intp s0, const npy_intp s1, const npy_intp ld,
                         const bool check_finite) {
    if constexpr (std::is_same_v<T, f32>) {
        return check_finite ? _copy_transposed_avx_s<true>(dst, src, m, n, s0, s1, ld)
                            : _copy_transposed_avx_s<false>(dst, src, m, n, s0, s1, ld);
    } else if constexpr (std::is_same_v<T, f64>) {
        return check_finite ? _copy_transposed_avx_cd<true, false>(dst, src, m, n, s0, s1, ld)
                            : _copy_transposed_avx_cd<false, false>(dst, src, m, n, s0, s1, ld);
    } else if constexpr (std::is_same_v<T, c64>) {
        const f64 *src_d = reinterpret_cast<const f64 *>(src);
        f64 *dst_d = reinterpret_cast<f64 *>(dst);
        return check_finite ? _copy_transposed_avx_cd<true, true>(dst_d, src_d, m, n, s0, s1, ld)
                            : _copy_transposed_avx_cd<false, true>(dst_d, src_d, m, n, s0, s1, ld);
    } else if constexpr (std::is_same_v<T, c128>) {
        return check_finite ? _copy_transposed_avx_z<true>(dst, src, m, n, s0, s1, ld)
                            : _copy_transposed_avx_z<false>(dst, src, m, n, s0, s1, ld);
    } else {
        // XXX: raise error somehow?
        return false;
    }
}
