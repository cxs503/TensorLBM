import numpy as np, sys
print("node numpy", np.__version__)
sys.path.insert(0, "src")
from tensorlbm.cascaded_collision import _M19_DATA, _M19_INV_DATA
print("M finite:", bool(np.isfinite(_M19_DATA).all()))
print("M_inv finite:", bool(np.isfinite(_M19_INV_DATA).all()))
print("M_inv max abs:", float(np.abs(_M19_INV_DATA).max()))
bad = ~np.isfinite(_M19_INV_DATA)
print("bad count:", int(bad.sum()))
if bad.any():
    idx = np.argwhere(bad)[:5]
    for i in idx:
        print("  bad at", i, _M19_INV_DATA[tuple(i)])
# recompute independently
try:
    inv2 = np.linalg.inv(_M19_DATA)
    print("recomputed inv finite:", bool(np.isfinite(inv2).all()))
except Exception as e:
    print("recompute failed:", type(e).__name__, e)
# check product
try:
    prod = _M19_DATA @ _M19_INV_DATA
    print("M@Minv max dev from I:", float(np.abs(prod - np.eye(19)).max()))
except Exception as e:
    print("product failed:", type(e).__name__, e)
import numpy.linalg as la
print("LAPACK ok:", la._umath_lapack)
