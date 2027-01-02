import numpy as np
import pytest

import copybench


class TestSingleCopy:
    @pytest.mark.parametrize("m", [0, 5, 18])
    @pytest.mark.parametrize("n", [0, 5, 18])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float64, np.complex64, np.complex128]
    )
    def test_basic(self, m, n, order, dtype):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(m, n))
        if np.isdtype(dtype, "complex floating"):
            a = a + 1j * rng.normal(size=(m, n))
        a = a.astype(dtype, order=order)

        a_p = copybench.single_copy(a)

        if np.isdtype(dtype, "complex floating"):
            nbytes = 2 * np.finfo(a.dtype).bits / 8
        else:
            nbytes = np.finfo(a.dtype).bits / 8

        np.testing.assert_array_equal(a, a_p, strict=True)
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("m", [0, 5, 18])
    @pytest.mark.parametrize("n", [0, 5, 18])
    def test_batching(self, m, n):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(2, 3) + (m, n))

        a_p = copybench.single_copy(a)

        np.testing.assert_array_equal(a, a_p, strict=True)
        nbytes = np.finfo(a.dtype).bits / 8
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("val", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("check_finite", [True, False, None])
    def test_check_finite(self, val, check_finite):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(5, 7))
        a[3, 4] = val

        if check_finite is True or check_finite is None:
            with pytest.raises(ValueError, match="The input array contained"):
                if check_finite is True:
                    copybench.single_copy(a, True)
                else:
                    copybench.single_copy(a)
        else:
            a_p = copybench.single_copy(a, False)
            np.testing.assert_array_equal(a, a_p, strict=True)


class TestBlockedCopy:
    @pytest.mark.parametrize("m", [0, 5, 8, 16, 18])
    @pytest.mark.parametrize("n", [0, 5, 8, 16, 18])
    @pytest.mark.parametrize("order", ["F", "C"])
    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float64, np.complex64, np.complex128]
    )
    def test_basic(self, m, n, order, dtype):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(m, n))
        if np.isdtype(dtype, "complex floating"):
            a = a + 1j * rng.normal(size=(m, n))
        a = a.astype(dtype, order=order)

        a_p = copybench.single_copy(a)

        if np.isdtype(dtype, "complex floating"):
            nbytes = 2 * np.finfo(a.dtype).bits / 8
        else:
            nbytes = np.finfo(a.dtype).bits / 8

        np.testing.assert_array_equal(a, a_p, strict=True)
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("m", [0, 5, 18])
    @pytest.mark.parametrize("n", [0, 5, 18])
    def test_batching(self, m, n):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(2, 3) + (m, n))

        a_p = copybench.blocked_copy(a)

        np.testing.assert_array_equal(a, a_p, strict=True)
        nbytes = np.finfo(a.dtype).bits / 8
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("val", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("check_finite", [True, False, None])
    def test_check_finite(self, val, check_finite):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(5, 7))
        a[3, 4] = val

        if check_finite is True or check_finite is None:
            with pytest.raises(ValueError, match="The input array contained"):
                if check_finite is True:
                    copybench.blocked_copy(a, True)
                else:
                    copybench.blocked_copy(a)
        else:
            a_p = copybench.blocked_copy(a, False)
            np.testing.assert_array_equal(a, a_p, strict=True)


class TestAVXCopy:
    @pytest.mark.parametrize("m", [0, 5, 8, 16, 18])
    @pytest.mark.parametrize("n", [0, 5, 8, 16, 18])
    @pytest.mark.parametrize("order", ["C", "F"])
    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float64, np.complex64, np.complex128]
    )
    def test_basic(self, m, n, order, dtype):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(m, n))
        if np.isdtype(dtype, "complex floating"):
            a = a + 1j * rng.normal(size=(m, n))
        a = a.astype(dtype, order=order)

        a_p = copybench.avx_copy(a)

        if np.isdtype(dtype, "complex floating"):
            nbytes = 2 * np.finfo(a.dtype).bits / 8
        else:
            nbytes = np.finfo(a.dtype).bits / 8

        np.testing.assert_array_equal(a, a_p, strict=True)
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("m", [0, 5, 18])
    @pytest.mark.parametrize("n", [0, 5, 18])
    def test_batching(self, m, n):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(2, 3) + (m, n))

        a_p = copybench.avx_copy(a)

        np.testing.assert_array_equal(a, a_p, strict=True)
        nbytes = np.finfo(a.dtype).bits / 8
        assert a_p.strides[-2] == nbytes
        assert a_p.strides[-1] == m * nbytes

    @pytest.mark.parametrize("val", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("check_finite", [True, False, None])
    def test_check_finite(self, val, check_finite):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(5, 7))
        a[3, 4] = val

        if check_finite is True or check_finite is None:
            with pytest.raises(ValueError, match="The input array contained"):
                if check_finite is True:
                    copybench.avx_copy(a, True)
                else:
                    copybench.avx_copy(a)
        else:
            a_p = copybench.avx_copy(a, False)
            np.testing.assert_array_equal(a, a_p, strict=True)

    @pytest.mark.parametrize(
        "dtype", [np.float32, np.float64, np.complex64, np.complex128]
    )
    def test_contig_rows(self, dtype):
        rng = np.random.default_rng(seed=123456)
        a = rng.normal(size=(19, 21))
        if np.isdtype(dtype, "complex floating"):
            a = a + 1j * rng.normal(size=a.shape)
        a = a.astype(dtype)
        a = a[:, :19]

        a_p = copybench.avx_copy(a)

        np.testing.assert_array_equal(a, a_p, strict=True)
