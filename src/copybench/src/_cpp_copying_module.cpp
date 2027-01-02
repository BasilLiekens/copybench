#include "Python.h"

#include "numpy/arrayobject.h"

#include "_common_array_utils.hpp"
#include "_copying.hpp"

static PyObject *single_copy(PyObject *Py_UNUSED(dummy), PyObject *args) {
    // General bookkeeping
    PyArrayObject *ap_Am = NULL;
    PyArrayObject *ap_res = NULL;
    int check_finite = 1;

    if (!PyArg_ParseTuple(args, "O!|p", &PyArray_Type, (PyObject **)&ap_Am, &check_finite)) {
        PyErr_SetString(PyExc_ValueError, "Failed to parse arguments.");
        return NULL;
    }

    int typenum = PyArray_TYPE(ap_Am);
    bool dtype_ok = (typenum == NPY_FLOAT32) || (typenum == NPY_FLOAT64)
                 || (typenum == NPY_COMPLEX64) || (typenum == NPY_COMPLEX128);

    if (!PyArray_ISBEHAVED_RO(ap_Am)) {
        PyErr_SetString(PyExc_TypeError, "Expected an aligned array in native byte order.");
        return NULL;
    } else if (!dtype_ok) {
        PyErr_SetString(PyExc_TypeError,
                        "Expected input to be float, double, complex float, or complex double.");
        return NULL;
    }

    npy_intp ndim = PyArray_NDIM(ap_Am);
    if (ndim < 2) {
        PyErr_SetString(PyExc_ValueError, "Input array should at least be 2D.");
        return NULL;
    }

    // Allocate return object
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    ap_res = (PyArrayObject *)PyArray_SimpleNew(ndim, shape, typenum);
    if (!ap_res) {
        PyErr_NoMemory();
        return NULL;
    }

    npy_intp *strides_res = PyArray_STRIDES(ap_res);
    npy_intp sizeof_T = PyArray_ITEMSIZE(ap_res);
    strides_res[ndim - 2] = sizeof_T;
    strides_res[ndim - 1] = shape[ndim - 2] * sizeof_T;

    PyArray_UpdateFlags(ap_res, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS);

    // Heavy lifting
    void *res_data = PyArray_DATA(ap_res);
    bool all_finite = true;
    dispatch_dtype(typenum, [&](auto tag) {
        using T = decltype(tag);
        return _single_copy<T>(ap_Am, (T *)res_data, check_finite, &all_finite);
    });

    if (!all_finite) {
        PyErr_SetString(PyExc_ValueError, "The input array contained non-finite values.");
        return NULL;
    }

    return Py_BuildValue("N", PyArray_Return(ap_res));
}

static PyObject *blocked_copy(PyObject *Py_UNUSED(dummy), PyObject *args) {
    // General bookkeeping
    PyArrayObject *ap_Am = NULL;
    PyArrayObject *ap_res = NULL;
    int check_finite = 1;

    if (!PyArg_ParseTuple(args, ("O!|p"), &PyArray_Type, (PyObject **)&ap_Am, &check_finite)) {
        PyErr_SetString(PyExc_ValueError, "Failed to parse arguments.");
        return NULL;
    }

    int typenum = PyArray_TYPE(ap_Am);
    bool dtype_ok = (typenum == NPY_FLOAT32) || (typenum == NPY_FLOAT64)
                 || (typenum == NPY_COMPLEX64) || (typenum == NPY_COMPLEX128);

    if (!PyArray_ISBEHAVED_RO(ap_Am)) {
        PyErr_SetString(PyExc_TypeError, "Expected an aligned array in native byte order.");
        return NULL;
    } else if (!dtype_ok) {
        PyErr_SetString(PyExc_TypeError,
                        "Expected input to be float, double, complex float, or complex double.");
        return NULL;
    }

    npy_intp ndim = PyArray_NDIM(ap_Am);
    if (ndim < 2) {
        PyErr_SetString(PyExc_ValueError, "Input array should at least be 2D.");
        return NULL;
    }

    // Allocate return object
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    ap_res = (PyArrayObject *)PyArray_SimpleNew(ndim, shape, typenum);
    if (!ap_res) {
        PyErr_NoMemory();
        return NULL;
    }

    npy_intp *strides_res = PyArray_STRIDES(ap_res);
    npy_intp sizeof_T = PyArray_ITEMSIZE(ap_res);
    strides_res[ndim - 2] = sizeof_T;
    strides_res[ndim - 1] = shape[ndim - 2] * sizeof_T;

    PyArray_UpdateFlags(ap_res, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS);

    // Heavy lifting
    void *res_data = PyArray_DATA(ap_res);
    bool all_finite = true;
    dispatch_dtype(typenum, [&](auto tag) {
        using T = decltype(tag);
        return _blocked_copy<T>(ap_Am, (T *)res_data, check_finite, &all_finite);
    });

    if (!all_finite) {
        PyErr_SetString(PyExc_ValueError, "The input array contained non-finite values.");
        return NULL;
    }

    return Py_BuildValue("N", PyArray_Return(ap_res));
}

static PyObject *avx_copy(PyObject *Py_UNUSED(dummy), PyObject *args) {
    // General bookkeeping
    PyArrayObject *ap_Am = NULL;
    PyArrayObject *ap_res = NULL;
    int check_finite = 1;

    if (!PyArg_ParseTuple(args, ("O!|p"), &PyArray_Type, (PyObject **)&ap_Am, &check_finite)) {
        PyErr_SetString(PyExc_ValueError, "Failed to parse arguments.");
        return NULL;
    }

    int typenum = PyArray_TYPE(ap_Am);
    bool dtype_ok = (typenum == NPY_FLOAT32) || (typenum == NPY_FLOAT64)
                 || (typenum == NPY_COMPLEX64) || (typenum == NPY_COMPLEX128);

    if (!PyArray_ISBEHAVED_RO(ap_Am)) {
        PyErr_SetString(PyExc_TypeError, "Expected an aligned array in native byte order.");
        return NULL;
    } else if (!dtype_ok) {
        PyErr_SetString(PyExc_TypeError,
                        "Expected input to be float, double, complex float, or complex double.");
        return NULL;
    }

    npy_intp ndim = PyArray_NDIM(ap_Am);
    if (ndim < 2) {
        PyErr_SetString(PyExc_ValueError, "Input array should at least be 2D.");
        return NULL;
    }

    // Allocate return object
    npy_intp *shape = PyArray_SHAPE(ap_Am);
    ap_res = (PyArrayObject *)PyArray_SimpleNew(ndim, shape, typenum);
    if (!ap_res) {
        PyErr_NoMemory();
        return NULL;
    }

    npy_intp *strides_res = PyArray_STRIDES(ap_res);
    npy_intp sizeof_T = PyArray_ITEMSIZE(ap_res);
    strides_res[ndim - 2] = sizeof_T;
    strides_res[ndim - 1] = shape[ndim - 2] * sizeof_T;

    PyArray_UpdateFlags(ap_res, NPY_ARRAY_C_CONTIGUOUS | NPY_ARRAY_F_CONTIGUOUS);

    // Heavy lifting
    void *res_data = PyArray_DATA(ap_res);
    bool all_finite = true;
    dispatch_dtype(typenum, [&](auto tag) {
        using T = decltype(tag);
        return _avx_copy<T>(ap_Am, (T *)res_data, check_finite, &all_finite);
    });

    if (!all_finite) {
        PyErr_SetString(PyExc_ValueError, "The input array contained non-finite values.");
        return NULL;
    }

    return Py_BuildValue("N", PyArray_Return(ap_res));
}

static char doc_single_copy[] = ("Copy and transpose in one go, naive.");
static char doc_blocked_copy[] = ("Copy and transpose in one go, using blocked algorithms.");
static char doc_avx_copy[] = ("Copy and transpose in one go, using AVX2.");

static struct PyMethodDef cppcopy_module_methods[] = {
    {"single_copy", single_copy, METH_VARARGS, doc_single_copy},
    {"blocked_copy", blocked_copy, METH_VARARGS, doc_blocked_copy},
    {"avx_copy", avx_copy, METH_VARARGS, doc_avx_copy},
    {NULL, NULL, 0, NULL}};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT, "cppcopy", NULL, -1, cppcopy_module_methods, NULL, NULL, NULL, NULL};

PyMODINIT_FUNC PyInit_cppcopy(void) {
    import_array();
    return PyModule_Create(&moduledef);
}
