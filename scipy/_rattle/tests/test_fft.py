import warnings

import numpy as np
import pytest

from scipy import fft
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle

NORMS = [None, "backward", "ortho", "forward"]


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize(
    "shape, axis",
    [
        ((1,), -1),
        ((16,), -1),
        ((17,), -1),  # prime (Bluestein)
        ((21,), -1),  # 7-smooth (non-5-smooth)
        ((30,), -1),  # 5-smooth
        ((4, 32), -1),
        ((4, 32), 0),
        ((3, 5, 7), 1),
    ],
)
def test_fft_ifft_1d(dtype, norm, shape, axis):
    rng = np.random.default_rng(42)
    if np.issubdtype(dtype, np.complexfloating):
        x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    else:
        x = rng.standard_normal(shape)
    x = x.astype(dtype)
    check_parity("fft.fft", lambda: fft.fft(x, axis=axis, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.ifft", lambda: fft.ifft(x, axis=axis, norm=norm), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("shape", [(8, 12), (7, 11), (3, 4, 5)])
def test_fft_ifft_nd(dtype, norm, shape):
    rng = np.random.default_rng(43)
    if np.issubdtype(dtype, np.complexfloating):
        x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    else:
        x = rng.standard_normal(shape)
    x = x.astype(dtype)
    if len(shape) == 2:
        check_parity("fft.fftn", lambda: fft.fft2(x, norm=norm), rtol=1e-12, atol=1e-12)
        check_parity("fft.ifftn", lambda: fft.ifft2(x, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.fftn", lambda: fft.fftn(x, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.ifftn", lambda: fft.ifftn(x, norm=norm), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [1, 2, 7, 15, 16, 17, 21, 30, 64])
def test_rfft_ihfft_1d(norm, n):
    x = np.random.default_rng(44).standard_normal(n)
    check_parity("fft.rfft", lambda: fft.rfft(x, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.ihfft", lambda: fft.ihfft(x, norm=norm), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [2, 3, 7, 14, 15, 16, 17, 21, 32])
def test_irfft_hfft_1d(norm, n):
    rng = np.random.default_rng(45)
    x = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    check_parity("fft.irfft", lambda: fft.irfft(x, n=n, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.hfft", lambda: fft.hfft(x, n=n, norm=norm), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("shape", [(8, 12), (7, 11), (3, 4, 5)])
def test_rfft_irfft_hfft_ihfft_nd(norm, shape):
    rng = np.random.default_rng(46)
    x = rng.standard_normal(shape)
    check_parity("fft.rfftn", lambda: fft.rfftn(x, norm=norm), rtol=1e-12, atol=1e-12)
    check_parity("fft.ihfftn", lambda: fft.ihfftn(x, norm=norm), rtol=1e-12, atol=1e-12)
    spec = fft.rfftn(x)
    check_parity(
        "fft.irfftn", lambda: fft.irfftn(spec, s=shape, norm=norm), rtol=1e-12, atol=1e-12
    )
    check_parity(
        "fft.hfftn", lambda: fft.hfftn(spec, s=shape, norm=norm), rtol=1e-12, atol=1e-12
    )
    if len(shape) == 2:
        check_parity("fft.rfftn", lambda: fft.rfft2(x, norm=norm), rtol=1e-12, atol=1e-12)
        check_parity("fft.ihfftn", lambda: fft.ihfft2(x, norm=norm), rtol=1e-12, atol=1e-12)
        check_parity(
            "fft.irfftn", lambda: fft.irfft2(spec, s=shape, norm=norm), rtol=1e-12, atol=1e-12
        )
        check_parity(
            "fft.hfftn", lambda: fft.hfft2(spec, s=shape, norm=norm), rtol=1e-12, atol=1e-12
        )


def test_overwrite_x_inplace():
    rng = np.random.default_rng(47)
    base = rng.standard_normal(32) + 1j * rng.standard_normal(32)
    check_parity(
        "fft.fft",
        lambda: fft.fft(base.copy(), overwrite_x=True),
        rtol=1e-12,
        atol=1e-12,
    )
    check_parity(
        "fft.ifft",
        lambda: fft.ifft(base.copy(), overwrite_x=True),
        rtol=1e-12,
        atol=1e-12,
    )
    rbase = rng.standard_normal(32)
    check_parity(
        "fft.dct",
        lambda: fft.dct(rbase.copy(), type=2, overwrite_x=True),
        rtol=1e-12,
        atol=1e-12,
    )
    base2 = rng.standard_normal((8, 12)) + 1j * rng.standard_normal((8, 12))
    check_parity(
        "fft.fftn",
        lambda: fft.fftn(base2.copy(), overwrite_x=True),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("n", [2, 7, 8, 15, 16, 17, 21])
def test_dct_dst_1d(kind, norm, n):
    x = np.random.default_rng(48).standard_normal(n)
    check_parity("fft.dct", lambda: fft.dct(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dct", lambda: fft.idct(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dst", lambda: fft.dst(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dst", lambda: fft.idst(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("kind", [1, 2, 3, 4])
@pytest.mark.parametrize("norm", NORMS)
@pytest.mark.parametrize("shape", [(4, 6), (3, 5, 4)])
def test_dct_dst_nd(kind, norm, shape):
    x = np.random.default_rng(49).standard_normal(shape)
    check_parity("fft.dctn", lambda: fft.dctn(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dctn", lambda: fft.idctn(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dstn", lambda: fft.dstn(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)
    check_parity("fft.dstn", lambda: fft.idstn(x, type=kind, norm=norm), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("bias", [0.0, 0.3, -0.4])
@pytest.mark.parametrize("n", [16, 63, 64])
def test_fftlog(bias, n):
    r = np.logspace(-3, 3, n)
    dln = float(np.log(r[1] / r[0]))
    mu = 0.5
    a = r ** (mu + 1) * np.exp(-r**2 / 2)
    check_parity(
        "fft.fhtoffset",
        lambda: fft.fhtoffset(dln, mu, initial=0.0, bias=bias),
        rtol=1e-12,
        atol=1e-12,
    )
    offset = float(fft.fhtoffset(dln, mu, initial=0.0, bias=bias))
    check_parity(
        "fft.fht",
        lambda: fft.fht(a, dln, mu, offset=offset, bias=bias),
        rtol=1e-10,
        atol=1e-10,
    )
    A = fft.fht(a, dln, mu, offset=offset, bias=bias)
    check_parity(
        "fft.ifht",
        lambda: fft.ifht(A, dln, mu, offset=offset, bias=bias),
        rtol=1e-10,
        atol=1e-10,
    )


def test_fallthrough_cases():
    rng = np.random.default_rng(50)
    x_f32 = rng.standard_normal(32).astype(np.float32)
    x_c64 = (rng.standard_normal(32) + 1j * rng.standard_normal(32)).astype(np.complex64)
    x_f64 = rng.standard_normal(32)
    x_c128 = rng.standard_normal(32) + 1j * rng.standard_normal(32)

    # Low precision
    check_parity("fft.fft", lambda: fft.fft(x_f32), served=False)
    check_parity("fft.fft", lambda: fft.fft(x_c64), served=False)
    check_parity("fft.rfft", lambda: fft.rfft(x_f32), served=False)
    check_parity("fft.irfft", lambda: fft.irfft(x_c64), served=False)
    check_parity("fft.dct", lambda: fft.dct(x_f32), served=False)
    check_parity("fft.dst", lambda: fft.dst(x_f32), served=False)
    check_parity("fft.fht", lambda: fft.fht(x_f32, 0.1, 0.5), served=False)

    # workers != 1
    check_parity("fft.fft", lambda: fft.fft(x_c128, workers=2), served=False)
    check_parity("fft.rfft", lambda: fft.rfft(x_f64, workers=2), served=False)
    check_parity("fft.dct", lambda: fft.dct(x_f64, workers=2), served=False)

    # Explicit orthogonalize=True/False
    check_parity("fft.dct", lambda: fft.dct(x_f64, type=2, orthogonalize=True), served=False)
    check_parity("fft.dct", lambda: fft.dct(x_f64, type=2, orthogonalize=False), served=False)
    check_parity("fft.dst", lambda: fft.dst(x_f64, type=2, orthogonalize=True), served=False)
    check_parity("fft.dst", lambda: fft.dst(x_f64, type=2, orthogonalize=False), served=False)
    check_parity(
        "fft.dctn",
        lambda: fft.dctn(x_f64.reshape(4, 8), type=2, orthogonalize=True),
        served=False,
    )

    # DCT-I with n=1 declines (lets SciPy raise its error)
    check_parity("fft.fft", lambda: fft.fft(np.zeros((0, 8), dtype=np.float64)), served=False)
    check_parity("fft.dct", lambda: fft.dct(np.zeros((0, 8), dtype=np.float64)), served=False)

    # Read-only input with out=None is safely served
    ro = x_f64.copy()
    ro.setflags(write=False)
    check_parity("fft.fft", lambda: fft.fft(ro), rtol=1e-12, atol=1e-12, served=True)
    check_parity("fft.rfft", lambda: fft.rfft(ro), rtol=1e-12, atol=1e-12, served=True)
    check_parity("fft.dct", lambda: fft.dct(ro), rtol=1e-12, atol=1e-12, served=True)

    # Non-contiguous 1D is served via strided map_lines; non-contiguous ND falls through
    nc1 = rng.standard_normal(64)[::2]
    check_parity("fft.fft", lambda: fft.fft(nc1), rtol=1e-12, atol=1e-12, served=True)
    check_parity("fft.dct", lambda: fft.dct(nc1), rtol=1e-12, atol=1e-12, served=True)
    nc2 = rng.standard_normal((8, 12)).T
    check_parity("fft.fftn", lambda: fft.fftn(nc2), served=False)
    check_parity("fft.dctn", lambda: fft.dctn(nc2), served=False)

    # Complex input to DCT/DST: 1D served via strided real/imag views; ND falls through
    check_parity("fft.dct", lambda: fft.dct(x_c128), rtol=1e-11, atol=1e-11, served=True)
    check_parity("fft.dctn", lambda: fft.dctn(x_c128.reshape(4, 8)), served=False)

    # Singular fht/ifht declines so SciPy emits its warning
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        check_parity("fft.fht", lambda: fft.fht(x_f64, 0.2, -3.5, bias=0.5), served=False)
        assert rec
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        check_parity("fft.ifht", lambda: fft.ifht(x_f64, 0.2, -2.5, bias=0.5), served=False)
        assert rec
