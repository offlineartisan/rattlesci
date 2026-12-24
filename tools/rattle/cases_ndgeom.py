import numpy as np

from scipy import ndimage

rng = np.random.default_rng(0)

x1_l = rng.standard_normal(65536)
img_s = rng.standard_normal((64, 64))
img_m = rng.standard_normal((128, 128))
img_l = rng.standard_normal((512, 512))
vol = rng.standard_normal((32, 64, 64))

coords_s = np.stack([
    rng.uniform(0.0, 63.0, size=(64, 64)),
    rng.uniform(0.0, 63.0, size=(64, 64)),
])
coords_l = np.stack([
    rng.uniform(0.0, 511.0, size=(512, 512)),
    rng.uniform(0.0, 511.0, size=(512, 512)),
])

mat = np.array([[0.95, -0.25], [0.2, 1.05]])
cross2d = ndimage.generate_binary_structure(2, 1)
full2d = ndimage.generate_binary_structure(2, 2)
mask_s = rng.random((64, 64)) > 0.4
mask_l = rng.random((512, 512)) > 0.4
mask_s[0, 0] = False
mask_l[0, 0] = False

lbl_s, n_s = ndimage.label(mask_s)
lbl_l, n_l = ndimage.label(mask_l)
idx_s = np.arange(1, n_s + 1, dtype=np.uint32)
idx_l = np.arange(1, n_l + 1, dtype=np.uint32)

u8_s = rng.integers(0, 64, size=(64, 64), dtype=np.uint8)
mk_s = np.zeros((64, 64), dtype=np.int32)
mk_s[5, 5] = 1
mk_s[55, 55] = 2

grey_fp = np.array([[False, True, False], [True, True, True], [False, True, False]])

CASES = [
    ("ndimage.spline_filter1d", "order=3, 65536",
     lambda: ndimage.spline_filter1d(x1_l, order=3)),
    ("ndimage.spline_filter1d", "order=3, 512x512",
     lambda: ndimage.spline_filter1d(img_l, order=3)),
    ("ndimage.spline_filter2d", "order=3, 64x64",
     lambda: ndimage.spline_filter(img_s, order=3)),
    ("ndimage.spline_filter2d", "order=3, 512x512",
     lambda: ndimage.spline_filter(img_l, order=3)),
    ("ndimage.spline_filter3d", "order=3, 32x64x64",
     lambda: ndimage.spline_filter(vol, order=3)),

    ("ndimage.map_coordinates", "2D o=1, 64x64",
     lambda: ndimage.map_coordinates(img_s, coords_s, order=1, mode="mirror")),
    ("ndimage.map_coordinates", "2D o=3, 512x512",
     lambda: ndimage.map_coordinates(img_l, coords_l, order=3, mode="mirror")),
    ("ndimage.shift", "2D o=3, 64x64",
     lambda: ndimage.shift(img_s, (2.3, -1.7), order=3, mode="mirror")),
    ("ndimage.shift", "2D o=3, 512x512",
     lambda: ndimage.shift(img_l, (2.3, -1.7), order=3, mode="mirror")),
    ("ndimage.zoom", "2D o=3, 64x64->96x96",
     lambda: ndimage.zoom(img_s, 1.5, order=3, mode="mirror")),
    ("ndimage.zoom", "2D o=3, 128x128->256x256",
     lambda: ndimage.zoom(img_m, 2.0, order=3, mode="mirror")),
    ("ndimage.affine_transform", "2D o=3, 64x64",
     lambda: ndimage.affine_transform(img_s, mat, offset=(1.0, -1.0), order=3, mode="mirror")),
    ("ndimage.affine_transform", "2D o=3, 512x512",
     lambda: ndimage.affine_transform(img_l, mat, offset=(1.0, -1.0), order=3, mode="mirror")),
    ("ndimage.rotate", "2D 30deg o=3, 64x64",
     lambda: ndimage.rotate(img_s, 30.0, reshape=False, order=3, mode="mirror")),
    ("ndimage.rotate", "2D 30deg o=3, 512x512",
     lambda: ndimage.rotate(img_l, 30.0, reshape=False, order=3, mode="mirror")),

    ("ndimage.binary_erosion", "cross, 64x64",
     lambda: ndimage.binary_erosion(mask_s, structure=cross2d)),
    ("ndimage.binary_erosion", "cross, 512x512",
     lambda: ndimage.binary_erosion(mask_l, structure=cross2d)),
    ("ndimage.binary_dilation", "cross, 512x512",
     lambda: ndimage.binary_dilation(mask_l, structure=cross2d)),
    ("ndimage.binary_opening", "cross, 512x512",
     lambda: ndimage.binary_opening(mask_l, structure=cross2d)),
    ("ndimage.binary_closing", "cross, 512x512",
     lambda: ndimage.binary_closing(mask_l, structure=cross2d)),
    ("ndimage.binary_fill_holes", "cross, 512x512",
     lambda: ndimage.binary_fill_holes(mask_l, structure=cross2d)),
    ("ndimage.grey_morph", "opening 3x3, 128x128",
     lambda: ndimage.grey_opening(img_m, size=(3, 3))),
    ("ndimage.grey_morph", "erosion cross fp, 512x512",
     lambda: ndimage.grey_erosion(img_l, footprint=grey_fp)),

    ("ndimage.distance_transform_edt", "2D, 64x64",
     lambda: ndimage.distance_transform_edt(mask_s)),
    ("ndimage.distance_transform_edt", "2D, 512x512",
     lambda: ndimage.distance_transform_edt(mask_l)),
    ("ndimage.distance_transform_cdt", "taxicab, 512x512",
     lambda: ndimage.distance_transform_cdt(mask_l, metric="taxicab")),
    ("ndimage.distance_transform_bf", "euclidean, 64x64",
     lambda: ndimage.distance_transform_bf(mask_s, metric="euclidean")),

    ("ndimage.label", "4-conn, 64x64",
     lambda: ndimage.label(mask_s, structure=cross2d)),
    ("ndimage.label", "4-conn, 512x512",
     lambda: ndimage.label(mask_l, structure=cross2d)),
    ("ndimage.label", "8-conn, 512x512",
     lambda: ndimage.label(mask_l, structure=full2d)),
    ("ndimage.watershed_ift", "4-conn, 64x64",
     lambda: ndimage.watershed_ift(u8_s, mk_s, structure=cross2d)),
    ("ndimage.find_objects", "512x512",
     lambda: ndimage.find_objects(lbl_l)),
    ("ndimage.labeled_stats", "sum_labels, 512x512",
     lambda: ndimage.sum_labels(img_l, lbl_l, idx_l)),
    ("ndimage.labeled_stats", "mean, 512x512",
     lambda: ndimage.mean(img_l, lbl_l, idx_l)),
    ("ndimage.labeled_stats", "variance, 512x512",
     lambda: ndimage.variance(img_l, lbl_l, idx_l)),
    ("ndimage.center_of_mass", "512x512",
     lambda: ndimage.center_of_mass(img_l, lbl_l, idx_l)),
    ("ndimage.extrema", "512x512",
     lambda: ndimage.extrema(img_l, lbl_l, idx_l)),
    ("ndimage.histogram", "all, 512x512",
     lambda: ndimage.histogram(img_l, -3.0, 3.0, 32)),
    ("ndimage.histogram", "labeled, 512x512",
     lambda: ndimage.histogram(img_l, -3.0, 3.0, 32, lbl_l, idx_s[:20])),
]
