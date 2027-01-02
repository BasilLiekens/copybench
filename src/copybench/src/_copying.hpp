#pragma once

#include "numpy/arrayobject.h"

#include "_common_array_utils.hpp"

template <typename T>
inline void _single_copy(PyArrayObject *ap_Am, T *res, const bool check_finite, bool *all_finite) {
    T *Am_data = (T *)PyArray_DATA(ap_Am);
    npy_intp ndim = PyArray_NDIM(ap_Am);
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    npy_intp *strides = PyArray_STRIDES(ap_Am);

    T *res_ptr = res;

    npy_intp outer_size = 1;
    for (npy_intp i = 0; i < ndim - 2; i++) {
        outer_size *= shape[i];
    }

    npy_intp m = shape[ndim - 2];
    npy_intp n = shape[ndim - 1];

    for (npy_intp idx = 0; idx < outer_size; idx++) {
        T *slice_ptr = compute_slice_ptr(idx, Am_data, strides, shape, ndim);
        bool slice_finite = copy_transposed(res_ptr, slice_ptr, m, n, strides[ndim - 2],
                                            strides[ndim - 1], m, check_finite);

        if (!slice_finite) {
            *all_finite = false;
            return;
        }

        res_ptr += m * n; // C-ordered array.
    }

    *all_finite = true;
    return;
}

template <typename T>
inline void _blocked_copy(PyArrayObject *ap_Am, T *res, const bool check_finite, bool *all_finite) {
    T *Am_data = (T *)PyArray_DATA(ap_Am);
    npy_intp ndim = PyArray_NDIM(ap_Am);
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    npy_intp *strides = PyArray_STRIDES(ap_Am);

    T *res_ptr = res;

    npy_intp outer_size = 1;
    for (npy_int i = 0; i < ndim - 2; i++) {
        outer_size *= shape[i];
    }

    npy_intp m = shape[ndim - 2];
    npy_intp n = shape[ndim - 1];

    for (npy_intp idx = 0; idx < outer_size; idx++) {
        T *slice_ptr = compute_slice_ptr(idx, Am_data, strides, shape, ndim);
        bool slice_finite = copy_transposed_v2(res_ptr, slice_ptr, m, n, strides[ndim - 2],
                                               strides[ndim - 1], m, check_finite);
        if (!slice_finite) {
            *all_finite = false;
            return;
        }

        res_ptr += m * n;
    }

    *all_finite = true;
    return;
}

/**
 * TODO:
 * - Dispatch to avx-enabled kernels whenever input has contiguous rows, when it has contiguous
 *   columns memcpy'ing the columns would be possible. Otherwise dispatch to scalar case? (Could
 *   also be interesting to attempt to write a scalar avx-enabled case?)
 * - Enable finiteness checks
 */
template <typename T>
inline void _avx_copy(PyArrayObject *ap_Am, T *res, const bool check_finite, bool *all_finite) {
    T *Am_data = (T *)PyArray_DATA(ap_Am);
    npy_intp ndim = PyArray_NDIM(ap_Am);
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    npy_intp *strides = PyArray_STRIDES(ap_Am);

    T *res_ptr = res;

    npy_intp outer_size = 1;
    for (npy_int i = 0; i < ndim - 2; i++) {
        outer_size *= shape[i];
    }

    npy_intp m = shape[ndim - 2];
    npy_intp n = shape[ndim - 1];
    npy_intp s0 = strides[ndim - 2];
    npy_intp s1 = strides[ndim - 1];

    bool contig_rows = (s1 == sizeof(T));
    bool slice_finite = true;

    for (npy_intp idx = 0; idx < outer_size; idx++) {
        T *slice_ptr = compute_slice_ptr(idx, Am_data, strides, shape, ndim);

        if (contig_rows) {
            slice_finite = copy_transposed_avx(res_ptr, slice_ptr, m, n, s0, s1, m, check_finite);
        } else {
            slice_finite = copy_transposed_v2(res_ptr, slice_ptr, m, n, s0, s1, m, check_finite);
        }

        if (!slice_finite) {
            *all_finite = false;
            return;
        }

        res_ptr += m * n;
    }

    *all_finite = true;
    return;
}
