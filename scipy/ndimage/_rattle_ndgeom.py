"""Routing shim for ``scipy.ndimage._interpolation``, ``_measurements`` and ``_morphology``.

Functions return True when ``rattle-signal`` served the call (or a non-None value for
functions returning new Python objects such as ``label``, ``find_objects``, and labeled
measurements), or False/None when it declined without modifying any output.
"""
import numpy as np

from scipy._rattle import AVAILABLE, Route, all_finite, get_mode

if AVAILABLE:
    from scipy._rattle import _c_ndgeom

_F64 = np.dtype(np.float64)
_BOOL = np.dtype(np.bool_)
_U8 = np.dtype(np.uint8)
_I32 = np.dtype(np.int32)
_U32 = np.dtype(np.uint32)

_MODE_CODES = {
    "nearest": 0,
    "wrap": 1,
    "reflect": 2,
    "grid-mirror": 2,
    "mirror": 3,
    "constant": 4,
    "grid-wrap": 5,
    "grid-constant": 6,
}

_CROSS_2D = np.array([[False, True, False],
                      [True, True, True],
                      [False, True, False]], dtype=bool)
_FULL_2D = np.ones((3, 3), dtype=bool)

_SPLINE_FILTER1D = Route("ndimage.spline_filter1d", default=True)
_SPLINE_FILTER2D = Route("ndimage.spline_filter2d", default=True)
_SPLINE_FILTER3D = Route("ndimage.spline_filter3d", default=True)
_MAP_COORDINATES = Route("ndimage.map_coordinates", default=True)
_SHIFT = Route("ndimage.shift", default=True)
_ZOOM = Route("ndimage.zoom", default=True)
_AFFINE_TRANSFORM = Route("ndimage.affine_transform", default=True)
_ROTATE = Route("ndimage.rotate", default=True)

_BINARY_EROSION = Route("ndimage.binary_erosion", default=True)
_BINARY_DILATION = Route("ndimage.binary_dilation", default=True)
_BINARY_OPENING = Route("ndimage.binary_opening", default=True)
_BINARY_CLOSING = Route("ndimage.binary_closing", default=True)
_BINARY_PROPAGATION = Route("ndimage.binary_propagation", default=True)
_BINARY_FILL_HOLES = Route("ndimage.binary_fill_holes", default=True)
_BINARY_HIT_OR_MISS = Route("ndimage.binary_hit_or_miss", default=True)
_GREY_MORPH = Route("ndimage.grey_morph", default=True)

_EDT = Route("ndimage.distance_transform_edt", default=True)
_CDT = Route("ndimage.distance_transform_cdt", default=True)
_BF = Route("ndimage.distance_transform_bf", default=True)

_LABEL = Route(
    "ndimage.label", default=False,
    note="pure-Rust backend slower at 512x512 (4-conn 64x64: 1.87x, 4-conn 512x512: 0.86x, 8-conn 512x512: 0.98x)")
_WATERSHED_IFT = Route("ndimage.watershed_ift", default=True)
_FIND_OBJECTS = Route(
    "ndimage.find_objects", default=False,
    note="512x512: 0.52x vs SciPy _nd_image.find_objects (extra sign/max scans + Python slice loop)")
_LABELED_STATS = Route(
    "ndimage.labeled_stats", default=False,
    note="512x512 slower vs NumPy bincount (sum_labels: 0.91x, mean: 0.49x, variance: 0.39x)")
_CENTER_OF_MASS = Route("ndimage.center_of_mass", default=True)
_EXTREMA = Route("ndimage.extrema", default=True)
_HISTOGRAM = Route("ndimage.histogram", default=True)


def _is_f64_pair(inp, out):
    return (inp.dtype == _F64 and out.dtype == _F64
            and inp.dtype.isnative and out.dtype.isnative
            and inp.shape == out.shape and inp.size > 0
            and out.flags.writeable)


def _is_f64_contig(arr):
    return (arr.dtype == _F64 and arr.dtype.isnative
            and arr.flags.c_contiguous and arr.size > 0)


def _is_f64_contig_pair(inp, out):
    return (_is_f64_contig(inp) and _is_f64_contig(out)
            and inp.shape == out.shape and out.flags.writeable)


def _is_bool_contig(arr):
    return (arr.dtype == _BOOL and arr.flags.c_contiguous and arr.size > 0)


def _is_bool_contig_pair(inp, out):
    return (_is_bool_contig(inp) and _is_bool_contig(out)
            and inp.shape == out.shape and out.flags.writeable)


def _is_label_contig(arr):
    """True for native C-contiguous non-empty uint32 or int32 label arrays."""
    return (arr.dtype in (_U32, _I32) and arr.dtype.isnative
            and arr.flags.c_contiguous and arr.size > 0)


def _labels_signed(arr):
    return 1 if arr.dtype == _I32 else 0


def _mode_code_interp(mode):
    if isinstance(mode, str):
        code = _MODE_CODES.get(mode)
        if code in (0, 1, 2, 3, 4):
            return code
    return None


def _mode_code_spline(mode):
    if isinstance(mode, str):
        return _MODE_CODES.get(mode)
    return None


# ============================================================================
# 1. Spline prefilters
# ============================================================================

def _try_spline_filter1d(inp, order, axis, out, mode):
    if (not _SPLINE_FILTER1D.on or not (2 <= order <= 5)
            or inp.ndim == 0 or not _is_f64_pair(inp, out)):
        return False
    if mode not in (0, 1, 2, 3, 4, 5, 6):
        return False
    if _c_ndgeom.spline_filter1d_f64(inp, int(order), int(axis), out, int(mode)):
        _SPLINE_FILTER1D.hits += 1
        return True
    return False


def _try_spline_filter_nd(inp, order, out, mode):
    ndim = inp.ndim
    if ndim not in (2, 3) or not (2 <= order <= 5) or not _is_f64_contig_pair(inp, out):
        return False
    code = _mode_code_spline(mode)
    if code is None:
        return False
    if ndim == 2:
        if not _SPLINE_FILTER2D.on:
            return False
        if _c_ndgeom.spline_filter2d_f64(inp, out, int(order), code):
            _SPLINE_FILTER2D.hits += 1
            return True
        return False
    if not _SPLINE_FILTER3D.on:
        return False
    if _c_ndgeom.spline_filter3d_f64(inp, out, int(order), code):
        _SPLINE_FILTER3D.hits += 1
        return True
    return False


# ============================================================================
# 2. Geometric interpolation
# ============================================================================

def _try_map_coordinates(inp, coords, out, order, mode, cval, prefilter):
    ndim = inp.ndim
    if (not _MAP_COORDINATES.on or ndim not in (2, 3)
            or not (0 <= order <= 5) or not _is_f64_contig(inp)
            or not _is_f64_contig(out) or not out.flags.writeable):
        return False
    if get_mode() == "auto" and order < 2:
        return False  # SciPy is up to 4x as fast
    code = _mode_code_interp(mode)
    if code is None:
        return False
    if (coords.dtype != _F64 or not coords.dtype.isnative
            or coords.shape[0] != ndim or coords.shape[1:] != out.shape
            or not coords.flags.c_contiguous):
        return False
    n_pts = out.size
    if n_pts == 0 or not all_finite(inp, coords):
        return False
    out_flat = out.reshape(-1)
    if ndim == 2:
        ok = _c_ndgeom.map_coordinates_2d_f64(
            inp, coords[0].reshape(-1), coords[1].reshape(-1),
            out_flat, int(order), code, float(cval), 1 if prefilter else 0)
    else:
        ok = _c_ndgeom.map_coordinates_3d_f64(
            inp, coords[0].reshape(-1), coords[1].reshape(-1),
            coords[2].reshape(-1), out_flat, int(order), code, float(cval),
            1 if prefilter else 0)
    if ok:
        _MAP_COORDINATES.hits += 1
        return True
    return False


def _try_shift(inp, shifts, out, order, mode, cval, prefilter):
    if (not _SHIFT.on or not prefilter or inp.ndim != 2
            or not (0 <= order <= 5) or not _is_f64_contig_pair(inp, out)):
        return False
    if get_mode() == "auto" and order < 2:
        return False  # SciPy is up to 4x as fast
    code = _mode_code_interp(mode)
    if code is None or not all_finite(inp):
        return False
    if _c_ndgeom.shift_2d_f64(inp, out, float(shifts[0]), float(shifts[1]),
                              int(order), code, float(cval)):
        _SHIFT.hits += 1
        return True
    return False


def _try_zoom(inp, zooms, out, order, mode, cval, prefilter, grid_mode):
    if (not _ZOOM.on or grid_mode or not prefilter or inp.ndim != 2
            or not (0 <= order <= 5) or not _is_f64_contig(inp)
            or not _is_f64_contig(out) or not out.flags.writeable
            or out.ndim != 2):
        return False
    if get_mode() == "auto" and order < 3:
        return False  # SciPy is up to 4x as fast
    code = _mode_code_interp(mode)
    if code is None or not all_finite(inp):
        return False
    if _c_ndgeom.zoom_2d_f64(inp, out, float(zooms[0]), float(zooms[1]),
                             int(order), code, float(cval)):
        _ZOOM.hits += 1
        return True
    return False


def _try_affine_transform(inp, matrix, offset, out, order, mode, cval, prefilter):
    if (not _AFFINE_TRANSFORM.on or inp.ndim != 2 or out.ndim != 2
            or not (0 <= order <= 5) or not _is_f64_contig(inp)
            or not _is_f64_contig(out) or not out.flags.writeable):
        return False
    if matrix.ndim != 2 or matrix.shape != (2, 2) or offset.shape != (2,):
        return False
    if get_mode() == "auto" and order < 2:
        return False  # SciPy is up to 4x as fast
    code = _mode_code_interp(mode)
    if code is None or not all_finite(inp):
        return False
    if _c_ndgeom.affine_transform_2d_f64(
            inp, out,
            float(matrix[0, 0]), float(matrix[0, 1]),
            float(matrix[1, 0]), float(matrix[1, 1]),
            float(offset[0]), float(offset[1]),
            int(order), code, float(cval), 1 if prefilter else 0):
        _AFFINE_TRANSFORM.hits += 1
        return True
    return False


def _try_rotate(inp, angle, axes, reshape, out, order, mode, cval, prefilter):
    if (not _ROTATE.on or inp.ndim != 2 or out.ndim != 2
            or axes != [0, 1] or not (0 <= order <= 5)
            or not _is_f64_contig(inp) or not _is_f64_contig(out)
            or not out.flags.writeable):
        return False
    if get_mode() == "auto" and order < 2:
        return False  # SciPy is up to 4x as fast
    code = _mode_code_interp(mode)
    if code is None or not all_finite(inp):
        return False
    if _c_ndgeom.rotate_2d_f64(
            inp, out, float(angle), 1 if reshape else 0,
            int(order), code, float(cval), 1 if prefilter else 0):
        _ROTATE.hits += 1
        return True
    return False


# ============================================================================
# 3. Binary & greyscale morphology
# ============================================================================

def _check_2d_bool_struct(structure):
    return (structure.ndim == 2 and structure.dtype == _BOOL
            and structure.flags.c_contiguous and structure.size > 0)


def _check_2d_mask(mask, shape):
    if mask is None:
        return True
    return (mask.ndim == 2 and mask.dtype == _BOOL
            and mask.flags.c_contiguous and mask.shape == shape)


def _try_binary_erosion_or_dilation(inp, structure, iterations, mask, out,
                                    border_value, origin, invert, axes):
    route = _BINARY_DILATION if invert else _BINARY_EROSION
    if (not route.on or inp.ndim != 2 or axes != (0, 1)
            or origin != [0, 0] or not _is_bool_contig_pair(inp, out)):
        return False
    if not _check_2d_bool_struct(structure) or not _check_2d_mask(mask, inp.shape):
        return False
    if invert:
        # Caller (`binary_dilation`) already reversed `structure` and negated `origin`.
        # Pass the un-reversed view if C-contiguous (2D even shapes change origin).
        if any(s % 2 == 0 for s in structure.shape):
            return False
        st = np.ascontiguousarray(structure[::-1, ::-1])
        ok = _c_ndgeom.binary_dilation_2d(inp, out, st, int(iterations),
                                          1 if border_value else 0, mask)
    else:
        ok = _c_ndgeom.binary_erosion_2d(inp, out, structure, int(iterations),
                                         1 if border_value else 0, mask)
    if ok:
        route.hits += 1
        return True
    return False


def _try_binary_open_close(inp, structure, iterations, out, origin, mask,
                           border_value, axes, op):
    route = _BINARY_OPENING if op == 0 else _BINARY_CLOSING
    if (not route.on or inp.ndim != 2 or axes != (0, 1) or origin != 0
            or not _is_bool_contig(inp)):
        return None
    if isinstance(out, np.ndarray):
        if not _is_bool_contig_pair(inp, out):
            return None
        dst = out
    elif out is None:
        dst = np.empty(inp.shape, dtype=bool)
    else:
        return None
    st = _CROSS_2D if structure is None else np.asarray(structure, dtype=bool)
    if not _check_2d_bool_struct(st):
        return None
    if any(s % 2 == 0 for s in st.shape):
        return None
    msk = None if mask is None else np.asarray(mask, dtype=bool)
    if not _check_2d_mask(msk, inp.shape):
        return None
    if _c_ndgeom.binary_open_close_2d(inp, dst, st, int(iterations),
                                      1 if border_value else 0, msk, int(op)):
        route.hits += 1
        return dst
    return None


def _try_binary_propagation(inp, structure, mask, out, border_value, origin, axes):
    if (not _BINARY_PROPAGATION.on or inp.ndim != 2 or axes != (0, 1) or origin != 0
            or not _is_bool_contig(inp)):
        return None
    if isinstance(out, np.ndarray):
        if not _is_bool_contig_pair(inp, out):
            return None
        dst = out
    elif out is None:
        dst = np.empty(inp.shape, dtype=bool)
    else:
        return None
    st = _CROSS_2D if structure is None else np.asarray(structure, dtype=bool)
    if not _check_2d_bool_struct(st) or any(s % 2 == 0 for s in st.shape):
        return None
    msk = None if mask is None else np.asarray(mask, dtype=bool)
    if not _check_2d_mask(msk, inp.shape):
        return None
    if _c_ndgeom.binary_propagation_2d(inp, dst, st, 1 if border_value else 0, msk):
        _BINARY_PROPAGATION.hits += 1
        return dst
    return None


def _try_binary_fill_holes(inp, structure, out, origin, axes):
    if (not _BINARY_FILL_HOLES.on or inp.ndim != 2 or axes != (0, 1) or origin != 0
            or not _is_bool_contig(inp)):
        return False
    inplace = isinstance(out, np.ndarray)
    if inplace:
        if not _is_bool_contig_pair(inp, out):
            return False
        dst = out
    elif out is None:
        dst = np.empty(inp.shape, dtype=bool)
    else:
        return False
    st = _CROSS_2D if structure is None else np.asarray(structure, dtype=bool)
    if not _check_2d_bool_struct(st) or any(s % 2 == 0 for s in st.shape):
        return False
    if _c_ndgeom.binary_fill_holes_2d(inp, dst, st):
        _BINARY_FILL_HOLES.hits += 1
        return None if inplace else dst
    return False


def _try_binary_hit_or_miss(inp, s1, s2, out, origin1, origin2, axes):
    if (not _BINARY_HIT_OR_MISS.on or inp.ndim != 2 or axes != (0, 1)
            or origin1 != 0 or (origin2 is not None and origin2 != 0)
            or not _is_bool_contig(inp)):
        return False
    inplace = isinstance(out, np.ndarray)
    if inplace:
        if not _is_bool_contig_pair(inp, out):
            return False
        dst = out
    elif out is None:
        dst = np.empty(inp.shape, dtype=bool)
    else:
        return False
    st1 = _CROSS_2D if s1 is None else np.asarray(s1, dtype=bool)
    if not _check_2d_bool_struct(st1):
        return False
    if s2 is None:
        st2 = np.logical_not(st1)
    else:
        st2 = np.asarray(s2, dtype=bool)
    if not _check_2d_bool_struct(st2):
        return False
    if _c_ndgeom.binary_hit_or_miss_2d(inp, dst, st1, st2):
        _BINARY_HIT_OR_MISS.hits += 1
        return (True, None if inplace else dst)
    return False


def _try_grey_morph(inp, size, footprint, structure, out, mode, cval, origin,
                    axes, op):
    if (not _GREY_MORPH.on or inp.ndim not in (1, 2) or origin != 0
            or not _is_f64_contig(inp)):
        return None
    if get_mode() == "auto" and op in (0, 1):
        # Full-box grey_erosion/dilation already delegate to ndfilters min/max;
        # sparse footprint / non-flat structure loop is 0.46x vs SciPy at 512x512.
        return None
    if axes is not None and tuple(axes) != tuple(range(inp.ndim)):
        return None
    if (inp.ndim == 1 and op not in (0, 1)):
        return None
    code = _mode_code_interp(mode)
    if code is None:
        return None
    if isinstance(out, np.ndarray):
        if not _is_f64_contig_pair(inp, out):
            return None
        dst = out
    elif out is None:
        dst = np.empty(inp.shape, dtype=np.float64)
    else:
        return None

    fp = None
    st = None
    if structure is not None:
        s_arr = np.asarray(structure)
        if (s_arr.dtype != _F64 or not s_arr.dtype.isnative
                or not s_arr.flags.c_contiguous or s_arr.ndim != inp.ndim):
            return None
        st = s_arr
        shape = st.shape
    else:
        shape = None
    if footprint is not None:
        f_arr = np.asarray(footprint)
        if (f_arr.dtype != _BOOL or not f_arr.flags.c_contiguous
                or f_arr.ndim != inp.ndim):
            return None
        fp = f_arr
        if shape is not None and fp.shape != shape:
            return None
        shape = fp.shape
    if shape is None:
        if size is None:
            return None
        if np.isscalar(size):
            shape = (int(size),) * inp.ndim
        else:
            shape = tuple(int(s) for s in size)
            if len(shape) != inp.ndim:
                return None
    if any(s < 1 for s in shape):
        return None
    sr, sc = (1, shape[0]) if inp.ndim == 1 else (shape[0], shape[1])
    if _c_ndgeom.grey_morph_2d_f64(inp, dst, sr, sc, fp, st, code, float(cval), int(op)):
        _GREY_MORPH.hits += 1
        return dst
    return None


# ============================================================================
# 4. Distance transforms
# ============================================================================

def _try_edt(inp, sampling, return_distances, return_indices, distances, indices):
    if (not _EDT.on or sampling is not None or not return_distances or return_indices
            or indices is not None or not _is_bool_contig(inp) or inp.ndim != 2):
        return False
    dt_inplace = isinstance(distances, np.ndarray)
    if dt_inplace:
        if (distances.dtype != _F64 or not distances.dtype.isnative
                or not distances.flags.c_contiguous or distances.shape != inp.shape
                or not distances.flags.writeable):
            return False
        dst = distances
    elif distances is None:
        dst = np.empty(inp.shape, dtype=np.float64)
    else:
        return False
    if _c_ndgeom.distance_transform_edt_2d(inp, dst):
        _EDT.hits += 1
        return (True, None if dt_inplace else dst)
    return False


def _try_cdt(inp, metric, return_distances, return_indices, distances, indices):
    if (not _CDT.on or not return_distances or return_indices
            or indices is not None or not _is_bool_contig(inp) or inp.ndim != 2):
        return False
    if not isinstance(metric, str):
        return False
    m = metric.lower()
    if m in ("taxicab", "cityblock", "manhattan"):
        mcode = 0
    elif m == "chessboard":
        mcode = 1
    else:
        return False
    dt_inplace = isinstance(distances, np.ndarray)
    if dt_inplace:
        if (distances.dtype != _I32 or not distances.dtype.isnative
                or not distances.flags.c_contiguous or distances.shape != inp.shape
                or not distances.flags.writeable):
            return False
        dst = distances
    elif distances is None:
        dst = np.empty(inp.shape, dtype=np.int32)
    else:
        return False
    if _c_ndgeom.distance_transform_cdt_2d(inp, dst, mcode):
        _CDT.hits += 1
        return (True, None if dt_inplace else dst)
    return False


def _try_bf(inp, metric, sampling, return_distances, return_indices, distances, indices):
    if (not _BF.on or sampling is not None or not return_distances or return_indices
            or indices is not None or not _is_bool_contig(inp) or inp.ndim != 2):
        return False
    if not isinstance(metric, str):
        return False
    m = metric.lower()
    dt_inplace = isinstance(distances, np.ndarray)
    if m == "euclidean":
        if dt_inplace:
            if (distances.dtype != _F64 or not distances.dtype.isnative
                    or not distances.flags.c_contiguous or distances.shape != inp.shape
                    or not distances.flags.writeable):
                return False
            dst = distances
        elif distances is None:
            dst = np.empty(inp.shape, dtype=np.float64)
        else:
            return False
        if _c_ndgeom.distance_transform_bf_euclid_2d(inp, dst):
            _BF.hits += 1
            return (True, None if dt_inplace else dst)
        return False
    if m in ("taxicab", "cityblock", "manhattan"):
        mcode = 0
    elif m == "chessboard":
        mcode = 1
    else:
        return False
    if dt_inplace:
        if (distances.dtype != _U32 or not distances.dtype.isnative
                or not distances.flags.c_contiguous or distances.shape != inp.shape
                or not distances.flags.writeable):
            return False
        dst = distances
    elif distances is None:
        dst = np.empty(inp.shape, dtype=np.uint32)
    else:
        return False
    if _c_ndgeom.distance_transform_bf_int_2d(inp, dst, mcode):
        _BF.hits += 1
        return (True, None if dt_inplace else dst)
    return False


# ============================================================================
# 5. Labeling, watershed & labeled measurements
# ============================================================================

def _try_label(inp, structure, out):
    if (not _LABEL.on or inp.ndim != 2 or not _is_bool_contig(inp)):
        return None
    if (out.ndim != 2 or out.shape != inp.shape
            or out.dtype not in (_I32, _U32) or not out.dtype.isnative
            or not out.flags.c_contiguous or not out.flags.writeable):
        return None
    if structure.shape != (3, 3):
        return None
    if np.array_equal(structure, _CROSS_2D):
        full_8conn = 0
    elif np.array_equal(structure, _FULL_2D):
        full_8conn = 1
    else:
        return None
    res = _c_ndgeom.label_2d(inp, out, full_8conn)
    if res is not None:
        _LABEL.hits += 1
    return res


def _try_watershed_ift(inp, markers, structure, out):
    if (not _WATERSHED_IFT.on or inp.ndim != 2 or inp.dtype != _U8
            or not inp.flags.c_contiguous or inp.size == 0):
        return False
    if (markers.shape != inp.shape or markers.dtype != _I32
            or not markers.dtype.isnative or not markers.flags.c_contiguous):
        return False
    if (out.shape != inp.shape or out.dtype != _I32
            or not out.dtype.isnative or not out.flags.c_contiguous
            or not out.flags.writeable):
        return False
    if structure.shape != (3, 3):
        return False
    if np.array_equal(structure, _CROSS_2D):
        full_8conn = 0
    elif np.array_equal(structure, _FULL_2D):
        full_8conn = 1
    else:
        return False
    if _c_ndgeom.watershed_ift_2d(inp, markers, out, full_8conn):
        _WATERSHED_IFT.hits += 1
        return True
    return False


def _try_find_objects(inp, max_label):
    if (not _FIND_OBJECTS.on or inp.ndim != 2 or not _is_label_contig(inp)):
        return None
    ml = int(max_label)
    if ml <= 0 or ml > 1_000_000:
        return None
    boxes = np.empty((ml, 4), dtype=np.intp)
    if not _c_ndgeom.find_objects_2d(inp, ml, boxes, _labels_signed(inp)):
        return None
    _FIND_OBJECTS.hits += 1
    out = []
    for k in range(ml):
        r0 = int(boxes[k, 0])
        if r0 < 0:
            out.append(None)
        else:
            out.append((slice(r0, int(boxes[k, 1]), None),
                        slice(int(boxes[k, 2]), int(boxes[k, 3]), None)))
    return out


def _prep_index(index):
    if index is None or np.isscalar(index):
        return None
    arr = np.asarray(index)
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in ("i", "u"):
        return None
    if arr.dtype == _U32 and arr.dtype.isnative:
        return np.ascontiguousarray(arr)
    if arr.size > 65536:
        return None
    if arr.dtype.kind == "i" and int(arr.min()) < 0:
        return None
    if int(arr.max()) > 0xFFFFFFFF:
        return None
    return np.ascontiguousarray(arr, dtype=np.uint32)


def _try_labeled_stat(inp, labels, index, op):
    if (not _LABELED_STATS.on or labels is None or index is None):
        return None
    if not isinstance(inp, np.ndarray):
        inp = np.asarray(inp)
    if not isinstance(labels, np.ndarray):
        labels = np.asarray(labels)
    if (inp.dtype != _F64 or not inp.dtype.isnative or not inp.flags.c_contiguous
            or inp.size == 0 or labels.shape != inp.shape
            or not _is_label_contig(labels)):
        return None
    if np.isscalar(index):
        return None
    idx = _prep_index(index)
    if idx is None:
        return None
    out = np.empty(idx.shape[0], dtype=np.float64)
    if _c_ndgeom.labeled_stat_f64(inp.reshape(-1), labels, idx, out, int(op),
                                  _labels_signed(labels)):
        _LABELED_STATS.hits += 1
        return out
    return None


def _try_center_of_mass(inp, labels, index):
    if (not _CENTER_OF_MASS.on or labels is None or index is None
            or np.isscalar(index)):
        return None
    if (inp.ndim != 2 or inp.dtype != _F64 or not inp.dtype.isnative
            or not inp.flags.c_contiguous or inp.size == 0):
        return None
    labels = np.asarray(labels)
    if labels.shape != inp.shape or not _is_label_contig(labels):
        return None
    idx = _prep_index(index)
    if idx is None:
        return None
    n_idx = idx.shape[0]
    out_r = np.empty(n_idx, dtype=np.float64)
    out_c = np.empty(n_idx, dtype=np.float64)
    if _c_ndgeom.center_of_mass_2d_f64(inp, labels, idx, out_r, out_c,
                                       _labels_signed(labels)):
        _CENTER_OF_MASS.hits += 1
        return [(float(out_r[k]), float(out_c[k])) for k in range(n_idx)]
    return None


def _try_extrema(inp, labels, index):
    if (not _EXTREMA.on or labels is None or index is None or np.isscalar(index)):
        return None
    inp = np.asarray(inp)
    labels = np.asarray(labels)
    if (inp.dtype != _F64 or not inp.dtype.isnative or not inp.flags.c_contiguous
            or inp.size == 0 or labels.shape != inp.shape
            or not _is_label_contig(labels)):
        return None
    idx = _prep_index(index)
    if idx is None:
        return None
    n_idx = idx.shape[0]
    mins = np.empty(n_idx, dtype=np.float64)
    maxs = np.empty(n_idx, dtype=np.float64)
    min_pos = np.empty(n_idx, dtype=np.uintp)
    max_pos = np.empty(n_idx, dtype=np.uintp)
    if _c_ndgeom.extrema_labels_f64(inp.reshape(-1), labels, idx,
                                    mins, maxs, min_pos, max_pos,
                                    _labels_signed(labels)):
        _EXTREMA.hits += 1
        dims = np.array(inp.shape)
        dim_prod = np.cumprod([1] + list(dims[:0:-1]))[::-1]
        min_p = [tuple(v) for v in (min_pos.astype(np.intp).reshape(-1, 1) // dim_prod) % dims]
        max_p = [tuple(v) for v in (max_pos.astype(np.intp).reshape(-1, 1) // dim_prod) % dims]
        return (mins, maxs, min_p, max_p)
    return None


def _try_histogram(inp, min_v, max_v, bins, labels, index):
    if not _HISTOGRAM.on:
        return None
    inp = np.asarray(inp)
    if (inp.dtype != _F64 or not inp.dtype.isnative or not inp.flags.c_contiguous
            or inp.size == 0 or int(bins) <= 0):
        return None
    nbins = int(bins)
    lbl = None
    idx = None
    as_scalar = False
    lbl_signed = 0
    if labels is not None:
        lbl = np.asarray(labels)
        if lbl.shape != inp.shape or not _is_label_contig(lbl):
            return None
        lbl_signed = _labels_signed(lbl)
        if index is not None:
            as_scalar = np.isscalar(index)
            if as_scalar:
                if isinstance(index, (bool, np.bool_)):
                    return None
                v = int(index)
                if v < 0 or v > 0xFFFFFFFF:
                    return None
                idx = np.array([v], dtype=np.uint32)
            else:
                idx = _prep_index(index)
                if idx is None:
                    return None
    elif index is not None:
        return None
    n_groups = 1 if idx is None else idx.shape[0]
    counts = np.empty((n_groups, nbins), dtype=np.uint64)
    present = np.empty(n_groups, dtype=np.uint8)
    if not _c_ndgeom.histogram_labels_f64(inp.reshape(-1), float(min_v), float(max_v),
                                          nbins, lbl, idx, counts, present,
                                          lbl_signed):
        return None
    _HISTOGRAM.hits += 1
    if idx is None:
        return counts[0].astype(np.intp)
    if as_scalar:
        return counts[0].astype(np.intp) if present[0] else None
    out = np.empty(n_groups, dtype=object)
    for k in range(n_groups):
        out[k] = counts[k].astype(np.intp) if present[k] else None
    return out
