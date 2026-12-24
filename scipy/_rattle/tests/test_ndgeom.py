import numpy as np
import pytest

from scipy import _rattle, ndimage
from scipy._rattle.tests._parity import check_parity, needs_rattle

pytestmark = needs_rattle

MODES = ["reflect", "constant", "nearest", "mirror", "wrap"]
SPLINE_MODES = ["mirror", "reflect", "wrap", "grid-wrap", "grid-mirror"]


@pytest.mark.parametrize("mode", SPLINE_MODES)
@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_spline_filter1d(mode, order):
    rng = np.random.default_rng(201)
    x = rng.standard_normal((6, 40))
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x, order=order, axis=-1, mode=mode),
                 rtol=1e-12, atol=1e-12)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x, order=order, axis=0, mode=mode),
                 rtol=1e-12, atol=1e-12)


def test_spline_filter1d_edge_and_fallthroughs():
    rng = np.random.default_rng(202)
    x = rng.standard_normal((8, 24))

    def inplace():
        a = x.copy()
        ndimage.spline_filter1d(a, order=3, axis=1, output=a)
        return a

    check_parity("ndimage.spline_filter1d", inplace, rtol=1e-13, atol=1e-13)
    x_ro = x.copy()
    x_ro.setflags(write=False)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x_ro, order=3),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x[:, ::2], order=3),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x.astype(np.float32), order=3),
                 served=False)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(x.astype(x.dtype.newbyteorder()), order=3),
                 served=False)
    check_parity("ndimage.spline_filter1d",
                 lambda: ndimage.spline_filter1d(np.empty((0, 4)), order=3),
                 served=False)


@pytest.mark.parametrize("mode", SPLINE_MODES)
@pytest.mark.parametrize("order", [2, 3, 4, 5])
def test_spline_filter_2d_3d(mode, order):
    rng = np.random.default_rng(203)
    img = rng.standard_normal((20, 24))
    vol = rng.standard_normal((6, 8, 10))
    check_parity("ndimage.spline_filter2d",
                 lambda: ndimage.spline_filter(img, order=order, mode=mode),
                 rtol=1e-11, atol=1e-11)
    check_parity("ndimage.spline_filter3d",
                 lambda: ndimage.spline_filter(vol, order=order, mode=mode),
                 rtol=1e-11, atol=1e-11,
                 served=not (order == 5 and mode in ("mirror", "wrap")))


def test_spline_filter_nd_fallthroughs():
    img = np.random.default_rng(204).standard_normal((12, 16))
    check_parity("ndimage.spline_filter2d",
                 lambda: ndimage.spline_filter(img.T, order=3), served=False)
    check_parity("ndimage.spline_filter2d",
                 lambda: ndimage.spline_filter(img.astype(np.float32), order=3), served=False)
    check_parity("ndimage.spline_filter2d",
                 lambda: ndimage.spline_filter(np.empty((0, 4)), order=3), served=False)


@pytest.mark.parametrize("mode", ["constant", "mirror", "reflect", "wrap"])
@pytest.mark.parametrize("order", [0, 1, 2, 3, 4, 5])
def test_map_coordinates_2d(mode, order):
    rng = np.random.default_rng(205)
    img = rng.standard_normal((18, 22))
    coords = np.stack([
        rng.uniform(-3.0, 21.0, size=(12, 10)),
        rng.uniform(-3.0, 25.0, size=(12, 10)),
    ])
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img, coords, order=order,
                                                 mode=mode, cval=-1.5, prefilter=True),
                 rtol=1e-11, atol=1e-11)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img, coords, order=order,
                                                 mode=mode, cval=2.0, prefilter=False),
                 rtol=1e-12, atol=1e-12)


def test_map_coordinates_3d_and_fallthroughs():
    rng = np.random.default_rng(206)
    vol = rng.standard_normal((8, 10, 12))
    coords = np.stack([
        rng.uniform(-1.0, 9.0, size=(4, 5)),
        rng.uniform(-1.0, 11.0, size=(4, 5)),
        rng.uniform(-1.0, 13.0, size=(4, 5)),
    ])
    for mode in ["mirror", "constant"]:
        check_parity("ndimage.map_coordinates",
                     lambda m=mode: ndimage.map_coordinates(vol, coords, order=1,
                                                            mode=m, cval=0.5),
                     rtol=1e-12, atol=1e-12)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(vol, coords, order=3,
                                                mode="mirror", prefilter=False),
                 rtol=1e-12, atol=1e-12)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(vol, coords, order=3,
                                                mode="mirror", prefilter=True),
                 rtol=1e-10, atol=1e-10)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(vol, coords, order=3,
                                                mode="constant", prefilter=False),
                 served=False)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(vol, coords, order=1, mode="reflect"),
                 served=False)
    # Fallthroughs
    img = rng.standard_normal((10, 12))
    c2 = np.stack([rng.uniform(0, 9, size=(5, 5)), rng.uniform(0, 11, size=(5, 5))])
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img, c2, order=3, mode="nearest"),
                 served=False)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img, c2, order=3, mode="grid-constant"),
                 served=False)
    c2_nan = c2.copy()
    c2_nan[0, 1, 1] = np.nan
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img, c2_nan, order=1),
                 served=False)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img.T, c2, order=1), served=False)
    check_parity("ndimage.map_coordinates",
                 lambda: ndimage.map_coordinates(img.astype(np.float32), c2, order=1),
                 served=False)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("order", [0, 1, 3])
def test_shift_zoom_affine_rotate_2d(mode, order):
    rng = np.random.default_rng(207)
    img = rng.standard_normal((18, 22))
    check_parity("ndimage.shift",
                 lambda: ndimage.shift(img, (1.7, -2.3), order=order,
                                       mode=mode, cval=0.4),
                 rtol=1e-11, atol=1e-11)
    check_parity("ndimage.zoom",
                 lambda: ndimage.zoom(img, (1.5, 0.7), order=order,
                                      mode=mode, cval=0.4),
                 rtol=1e-11, atol=1e-11)
    mat = np.array([[0.9, -0.3], [0.25, 1.1]])
    check_parity("ndimage.affine_transform",
                 lambda: ndimage.affine_transform(img, mat, offset=(0.5, -1.2),
                                                    order=order, mode=mode, cval=0.4),
                 rtol=1e-11, atol=1e-11)
    check_parity("ndimage.rotate",
                 lambda: ndimage.rotate(img, 30.0, reshape=True, order=order,
                                        mode=mode, cval=0.4),
                 rtol=1e-11, atol=1e-11)
    check_parity("ndimage.rotate",
                 lambda: ndimage.rotate(img, -45.0, reshape=False, order=order,
                                        mode=mode, cval=0.4),
                 rtol=1e-11, atol=1e-11)


def test_interp_edge_and_fallthroughs():
    rng = np.random.default_rng(208)
    img = rng.standard_normal((16, 20))
    check_parity("ndimage.shift",
                 lambda: ndimage.shift(img, (1.2, -0.5), prefilter=False),
                 served=False)
    check_parity("ndimage.zoom",
                 lambda: ndimage.zoom(img, 1.5, mode="grid-constant", grid_mode=True),
                 served=False)
    check_parity("ndimage.affine_transform",
                 lambda: ndimage.affine_transform(img, (0.8, 1.2)),
                 served=False)
    vol3 = rng.standard_normal((4, 5, 6))
    check_parity("ndimage.rotate",
                 lambda: ndimage.rotate(vol3, 15.0),
                 served=False)


def test_binary_morphology():
    rng = np.random.default_rng(209)
    mask = rng.random((20, 24)) > 0.45
    region = rng.random((20, 24)) > 0.2
    cross = ndimage.generate_binary_structure(2, 1)
    full = ndimage.generate_binary_structure(2, 2)
    for st in [None, cross, full]:
        check_parity("ndimage.binary_erosion",
                     lambda s=st: ndimage.binary_erosion(mask, structure=s))
        check_parity("ndimage.binary_erosion",
                     lambda s=st: ndimage.binary_erosion(mask, structure=s,
                                                         iterations=3, border_value=1,
                                                         mask=region))
        check_parity("ndimage.binary_dilation",
                     lambda s=st: ndimage.binary_dilation(mask, structure=s))
        check_parity("ndimage.binary_dilation",
                     lambda s=st: ndimage.binary_dilation(mask, structure=s,
                                                          iterations=2, mask=region))
        check_parity("ndimage.binary_opening",
                     lambda s=st: ndimage.binary_opening(mask, structure=s, iterations=2))
        check_parity("ndimage.binary_closing",
                     lambda s=st: ndimage.binary_closing(mask, structure=s, iterations=2))
        check_parity("ndimage.binary_propagation",
                     lambda s=st: ndimage.binary_propagation(mask, structure=s, mask=region))
        check_parity("ndimage.binary_fill_holes",
                     lambda s=st: ndimage.binary_fill_holes(mask, structure=s))
        check_parity("ndimage.binary_hit_or_miss",
                     lambda s=st: ndimage.binary_hit_or_miss(mask, structure1=s))

    # In-place binary_fill_holes & aliasing binary_erosion
    def inplace_erosion():
        a = mask.copy()
        ndimage.binary_erosion(a, output=a)
        return a
    check_parity("ndimage.binary_erosion", inplace_erosion)

    def inplace_fill():
        a = mask.copy()
        ndimage.binary_fill_holes(a, output=a)
        return a
    check_parity("ndimage.binary_fill_holes", inplace_fill)

    # Fallthroughs
    check_parity("ndimage.binary_erosion",
                 lambda: ndimage.binary_erosion(mask.astype(np.int8)), served=False)
    check_parity("ndimage.binary_erosion",
                 lambda: ndimage.binary_erosion(mask, origin=1), served=False)
    check_parity("ndimage.binary_dilation",
                 lambda: ndimage.binary_dilation(mask, structure=np.ones((2, 2), bool)),
                 served=False)
    check_parity("ndimage.binary_opening",
                 lambda: ndimage.binary_opening(mask.T), served=False)


@pytest.mark.parametrize("mode", MODES)
def test_grey_morphology(mode):
    rng = np.random.default_rng(210)
    img = rng.standard_normal((16, 20))
    fp = np.array([[False, True, False], [True, True, True], [False, True, False]])
    st = rng.standard_normal((3, 3)) * 0.5
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.grey_erosion(img, footprint=fp, mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.grey_dilation(img, structure=st, mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.grey_opening(img, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.grey_closing(img, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.white_tophat(img, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.black_tophat(img, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.morphological_gradient(img, size=(3, 3), mode=mode, cval=0.2))
    check_parity("ndimage.grey_morph",
                 lambda: ndimage.morphological_laplace(img, size=(3, 3), mode=mode, cval=0.2))


def test_distance_transforms():
    rng = np.random.default_rng(211)
    mask = rng.random((24, 30)) > 0.35
    mask[0, 0] = False

    check_parity("ndimage.distance_transform_edt",
                 lambda: ndimage.distance_transform_edt(mask),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.distance_transform_edt",
                 lambda: ndimage.distance_transform_edt(np.ones((5, 5), dtype=bool)),
                 served=False)
    check_parity("ndimage.distance_transform_edt",
                 lambda: ndimage.distance_transform_edt(mask, sampling=(1.5, 2.0)),
                 served=False)
    check_parity("ndimage.distance_transform_edt",
                 lambda: ndimage.distance_transform_edt(mask, return_indices=True),
                 served=False)

    for metric in ["taxicab", "cityblock", "manhattan", "chessboard"]:
        check_parity("ndimage.distance_transform_cdt",
                     lambda m=metric: ndimage.distance_transform_cdt(mask, metric=m))
        check_parity("ndimage.distance_transform_bf",
                     lambda m=metric: ndimage.distance_transform_bf(mask, metric=m))
    check_parity("ndimage.distance_transform_bf",
                 lambda: ndimage.distance_transform_bf(mask, metric="euclidean"),
                 rtol=1e-13, atol=1e-13)
    check_parity("ndimage.distance_transform_cdt",
                 lambda: ndimage.distance_transform_cdt(np.ones((5, 5), dtype=bool)),
                 served=True)
    check_parity("ndimage.distance_transform_bf",
                 lambda: ndimage.distance_transform_bf(np.ones((5, 5), dtype=bool),
                                                       metric="euclidean"),
                 served=True)


def test_label_watershed_find_objects():
    rng = np.random.default_rng(212)
    mask = rng.random((28, 32)) > 0.55
    for st in [None, ndimage.generate_binary_structure(2, 1),
               ndimage.generate_binary_structure(2, 2)]:
        check_parity("ndimage.label",
                     lambda s=st: ndimage.label(mask, structure=s))

    lbl, n = ndimage.label(mask)
    check_parity("ndimage.find_objects",
                 lambda: [(-1, -1, -1, -1) if b is None
                          else (b[0].start, b[0].stop, b[1].start, b[1].stop)
                          for b in ndimage.find_objects(lbl)])
    check_parity("ndimage.find_objects",
                 lambda: [(-1, -1, -1, -1) if b is None
                          else (b[0].start, b[0].stop, b[1].start, b[1].stop)
                          for b in ndimage.find_objects(lbl.astype(np.uint32),
                                                        max_label=int(n) + 3)])

    img_u8 = rng.integers(0, 64, size=(18, 20), dtype=np.uint8)
    markers = np.zeros((18, 20), dtype=np.int32)
    markers[2, 2] = 1
    markers[15, 16] = 2
    markers[9, 10] = -1
    for st in [None, ndimage.generate_binary_structure(2, 2)]:
        check_parity("ndimage.watershed_ift",
                     lambda s=st: ndimage.watershed_ift(img_u8, markers, structure=s))


def test_labeled_measurements():
    rng = np.random.default_rng(213)
    mask = rng.random((24, 28)) > 0.5
    lbl, n = ndimage.label(mask)
    data = rng.standard_normal(mask.shape)
    idx = np.arange(1, n + 2, dtype=np.int64)  # includes one absent label

    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for fn in [ndimage.sum_labels, ndimage.mean, ndimage.variance,
                   ndimage.standard_deviation]:
            check_parity("ndimage.labeled_stats",
                         lambda f=fn: f(data, lbl, idx), rtol=1e-12, atol=1e-12)
        check_parity("ndimage.center_of_mass",
                     lambda: ndimage.center_of_mass(data, lbl, idx),
                     rtol=1e-12, atol=1e-12)
    idx_present = np.arange(1, n + 1, dtype=np.uint32)
    for fn in [ndimage.minimum, ndimage.maximum, ndimage.median]:
        check_parity("ndimage.labeled_stats",
                     lambda f=fn: f(data, lbl, idx_present))

    # extrema: check values and positions (avoid exact ties)
    data_uniq = np.arange(data.size, dtype=np.float64).reshape(data.shape)
    rng.shuffle(data_uniq.ravel())
    check_parity("ndimage.extrema",
                 lambda: ndimage.extrema(data_uniq, lbl, idx_present))

    # histogram
    check_parity("ndimage.histogram",
                 lambda: ndimage.histogram(data, -2.0, 2.0, 10))
    check_parity("ndimage.histogram",
                 lambda: ndimage.histogram(data, -2.0, 2.0, 10, lbl))
    check_parity("ndimage.histogram",
                 lambda: ndimage.histogram(data, -2.0, 2.0, 10, lbl, 1))
    with _rattle.mode("off"):
        exp = ndimage.histogram(data, -2.0, 2.0, 10, lbl, idx)
    with _rattle.mode("ndimage.histogram"):
        r = _rattle.routes()["ndimage.histogram"]
        before = r.hits
        act = ndimage.histogram(data, -2.0, 2.0, 10, lbl, idx)
        assert r.hits > before
    assert len(act) == len(exp)
    for a, e in zip(act, exp):
        if e is None:
            assert a is None
        else:
            np.testing.assert_array_equal(a, e)

    # Fallthroughs: NaN in min/max/median/extrema, negative labels, scalar index
    data_nan = data.copy()
    data_nan[lbl == 1] = np.nan
    check_parity("ndimage.labeled_stats",
                 lambda: ndimage.minimum(data_nan, lbl, idx_present), served=False)
    check_parity("ndimage.extrema",
                 lambda: ndimage.extrema(data_nan, lbl, idx_present), served=False)
    lbl_neg = lbl.copy()
    lbl_neg[0, 0] = -1
    check_parity("ndimage.labeled_stats",
                 lambda: ndimage.sum_labels(data, lbl_neg, idx_present), served=False)
    check_parity("ndimage.labeled_stats",
                 lambda: ndimage.sum_labels(data, lbl, 1), served=False)
