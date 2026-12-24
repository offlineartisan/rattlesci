import numpy as np

from scipy.interpolate import (
    RBFInterpolator,
    Rbf,
    RectBivariateSpline,
    RegularGridInterpolator,
)
from scipy.interpolate._ndbspline import make_ndbspl

rng = np.random.default_rng(0)

# RegularGridInterpolator 2-D and 3-D
x2 = np.linspace(0.0, 10.0, 129)
y2 = np.linspace(0.0, 10.0, 129)
X2, Y2 = np.meshgrid(x2, y2, indexing="ij")
v2 = np.sin(X2) * np.cos(Y2)
rgi2_lin = RegularGridInterpolator((x2, y2), v2, method="linear")
rgi2_near = RegularGridInterpolator((x2, y2), v2, method="nearest")

q2_tiny = rng.uniform(0.0, 10.0, (64, 2))
q2_med = rng.uniform(0.0, 10.0, (4096, 2))
q2_big = rng.uniform(0.0, 10.0, (65536, 2))
q2_sorted = np.column_stack([
    np.repeat(np.linspace(0.0, 10.0, 256), 256),
    np.tile(np.linspace(0.0, 10.0, 256), 256),
])

x3 = np.linspace(0.0, 5.0, 33)
y3 = np.linspace(0.0, 5.0, 33)
z3 = np.linspace(0.0, 5.0, 33)
X3, Y3, Z3 = np.meshgrid(x3, y3, z3, indexing="ij")
v3 = np.sin(X3) + np.cos(Y3) - 0.5 * Z3
rgi3_lin = RegularGridInterpolator((x3, y3, z3), v3, method="linear")
rgi3_near = RegularGridInterpolator((x3, y3, z3), v3, method="nearest")
q3_tiny = rng.uniform(0.0, 5.0, (64, 3))
q3_med = rng.uniform(0.0, 5.0, (4096, 3))
q3_big = rng.uniform(0.0, 5.0, (65536, 3))

# NdBSpline 2-D and 3-D
xb = np.linspace(0.0, 5.0, 20)
yb = np.linspace(0.0, 5.0, 20)
Xb, Yb = np.meshgrid(xb, yb, indexing="ij")
ndb2 = make_ndbspl((xb, yb), np.sin(Xb) * np.cos(Yb), k=3)
qb2_tiny = rng.uniform(0.0, 5.0, (64, 2))
qb2_med = rng.uniform(0.0, 5.0, (4096, 2))
qb2_big = rng.uniform(0.0, 5.0, (32768, 2))

zb = np.linspace(0.0, 5.0, 10)
Xb3, Yb3, Zb3 = np.meshgrid(xb[:10], yb[:10], zb, indexing="ij")
ndb3 = make_ndbspl((xb[:10], yb[:10], zb), np.sin(Xb3) + np.cos(Yb3) + Zb3, k=3)
qb3_med = rng.uniform(0.0, 5.0, (2048, 3))

# RectBivariateSpline (bispev / bispeu)
xs = np.linspace(0.0, 10.0, 65)
ys = np.linspace(0.0, 10.0, 65)
Xs, Ys = np.meshgrid(xs, ys, indexing="ij")
rbs = RectBivariateSpline(xs, ys, np.sin(Xs) * np.cos(Ys), kx=3, ky=3)
xg_small = np.linspace(0.0, 10.0, 32)
xg_big = np.linspace(0.0, 10.0, 256)
xu_small = rng.uniform(0.0, 10.0, 128)
yu_small = rng.uniform(0.0, 10.0, 128)
xu_big = rng.uniform(0.0, 10.0, 65536)
yu_big = rng.uniform(0.0, 10.0, 65536)

# RBFInterpolator
yr = rng.uniform(-1.0, 1.0, (200, 3))
dr = np.sin(yr[:, 0]) * np.cos(yr[:, 1]) + yr[:, 2]
rbf_tps = RBFInterpolator(yr, dr, kernel="thin_plate_spline")
rbf_gauss = RBFInterpolator(yr, dr, kernel="gaussian", epsilon=1.5)
qr_tiny = rng.uniform(-1.0, 1.0, (64, 3))
qr_med = rng.uniform(-1.0, 1.0, (1024, 3))
qr_big = rng.uniform(-1.0, 1.0, (8192, 3))

# Legacy Rbf
xl = rng.uniform(-1.0, 1.0, 150)
yl = rng.uniform(-1.0, 1.0, 150)
zl = np.sin(xl) * np.cos(yl)
lrbf_mq = Rbf(xl, yl, zl, function="multiquadric")
lrbf_tps = Rbf(xl, yl, zl, function="thin_plate")
ql_x_tiny = rng.uniform(-1.0, 1.0, 64)
ql_y_tiny = rng.uniform(-1.0, 1.0, 64)
ql_x_big = rng.uniform(-1.0, 1.0, 4096)
ql_y_big = rng.uniform(-1.0, 1.0, 4096)

CASES = [
    ("interpolate.rgi_linear", "RGI 2D linear, 64 rand", lambda: rgi2_lin(q2_tiny)),
    ("interpolate.rgi_linear", "RGI 2D linear, 4096 rand", lambda: rgi2_lin(q2_med)),
    ("interpolate.rgi_linear", "RGI 2D linear, 65536 rand", lambda: rgi2_lin(q2_big)),
    ("interpolate.rgi_linear", "RGI 2D linear, 65536 grid", lambda: rgi2_lin(q2_sorted)),
    ("interpolate.rgi_linear", "RGI 3D linear, 64 rand", lambda: rgi3_lin(q3_tiny)),
    ("interpolate.rgi_linear", "RGI 3D linear, 4096 rand", lambda: rgi3_lin(q3_med)),
    ("interpolate.rgi_linear", "RGI 3D linear, 65536 rand", lambda: rgi3_lin(q3_big)),
    ("interpolate.rgi_nearest", "RGI 2D nearest, 64 rand", lambda: rgi2_near(q2_tiny)),
    ("interpolate.rgi_nearest", "RGI 2D nearest, 65536 rand", lambda: rgi2_near(q2_big)),
    ("interpolate.rgi_nearest", "RGI 3D nearest, 65536 rand", lambda: rgi3_near(q3_big)),
    ("interpolate.ndbspline_eval", "NdBSpline 2D k=3, 64", lambda: ndb2(qb2_tiny)),
    ("interpolate.ndbspline_eval", "NdBSpline 2D k=3, 4096", lambda: ndb2(qb2_med)),
    ("interpolate.ndbspline_eval", "NdBSpline 2D k=3, 32768", lambda: ndb2(qb2_big)),
    ("interpolate.ndbspline_eval", "NdBSpline 3D k=3, 2048", lambda: ndb3(qb3_med)),
    ("interpolate.bispev", "bispev k=3, 32x32", lambda: rbs(xg_small, xg_small, grid=True)),
    ("interpolate.bispev", "bispev k=3, 256x256", lambda: rbs(xg_big, xg_big, grid=True)),
    ("interpolate.bispeu", "bispeu k=3, 128", lambda: rbs.ev(xu_small, yu_small)),
    ("interpolate.bispeu", "bispeu k=3, 65536", lambda: rbs.ev(xu_big, yu_big)),
    ("interpolate.rbf_eval", "RBFInterpolator TPS 200x3, 64", lambda: rbf_tps(qr_tiny)),
    ("interpolate.rbf_eval", "RBFInterpolator TPS 200x3, 1024", lambda: rbf_tps(qr_med)),
    ("interpolate.rbf_eval", "RBFInterpolator TPS 200x3, 8192", lambda: rbf_tps(qr_big)),
    ("interpolate.rbf_eval", "RBFInterpolator Gauss 200x3, 1024", lambda: rbf_gauss(qr_med)),
    ("interpolate.legacy_rbf_eval", "Rbf MQ 150x2, 64", lambda: lrbf_mq(ql_x_tiny, ql_y_tiny)),
    ("interpolate.legacy_rbf_eval", "Rbf MQ 150x2, 4096", lambda: lrbf_mq(ql_x_big, ql_y_big)),
    ("interpolate.legacy_rbf_eval", "Rbf TPS 150x2, 4096", lambda: lrbf_tps(ql_x_big, ql_y_big)),
]
