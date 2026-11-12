"""
Equivalence tests for the vectorized primitive evaluation, the eigh-based
G-matrix pseudo-inverse and the cached eigendecomposition in the trust-radius
step: each fast path must reproduce the original per-object / SVD code path.
"""

import os

import numpy as np
import pytest

import geometric
from geometric import internal
from geometric.step import get_delta_prime_trm
from . import addons

datad = addons.datad

MOLECULES = ['cholesterol.xyz', 'chromophore.xyz', 'bicyclo222octane.xyz', 'water5.xyz', 'hcn_tsguess.xyz',
             'propynimine-ts-optimized.xyz']

# (coordinate class, keyword arguments); TRIC is DLC on top of primitives with translations and rotations
SYSTEMS = [
    ('prim', internal.PrimitiveInternalCoordinates, dict(build=True, connect=False, addcart=False)),
    ('tric', internal.DelocalizedInternalCoordinates, dict(build=True, connect=False, addcart=False)),
    ('dlc', internal.DelocalizedInternalCoordinates, dict(build=True, connect=True, addcart=False)),
    ('hdlc', internal.DelocalizedInternalCoordinates, dict(build=True, connect=False, addcart=True)),
]


def _molecule(name):
    M = geometric.molecule.Molecule(os.path.join(datad, name))
    return M, M.xyzs[0].flatten() * geometric.nifty.ang2bohr


def _prims(IC):
    return IC.Prims if hasattr(IC, 'Prims') else IC


@pytest.fixture(autouse=True)
def restore_flag():
    yield
    internal.VECTORIZE_PRIMITIVES = True


def _both(func):
    internal.VECTORIZE_PRIMITIVES = False
    ref = func()
    internal.VECTORIZE_PRIMITIVES = True
    return ref, func()


@pytest.mark.parametrize("name", MOLECULES)
@pytest.mark.parametrize("label,cls,kw", SYSTEMS)
def test_primitives_match_loop(name, label, cls, kw):
    M, x0 = _molecule(name)
    IC = cls(M, **kw)
    P = _prims(IC)
    types = {type(p).__name__ for p in P.Internals}
    rng = np.random.default_rng(1)
    for _ in range(3):
        x1 = x0 + rng.normal(0, 0.05, x0.shape)
        x2 = x1 + rng.normal(0, 0.05, x0.shape)
        for fn in (lambda: P.calculate(x1), lambda: P.derivatives(x1), lambda: P.calcDiff(x1, x2)):
            ref, new = _both(fn)
            assert ref.shape == new.shape
            np.testing.assert_allclose(new, ref, rtol=0, atol=1e-11, err_msg=f"{label} {name} {types}")
        # derived quantities on the full coordinate system
        P.clearCache() if hasattr(P, 'clearCache') else None
        IC.clearCache()
        ref, new = _both(lambda: (IC.clearCache(), IC.wilsonB(x1))[1])
        np.testing.assert_allclose(new, ref, rtol=0, atol=1e-11)


def test_angle_parallel_fallback():
    """ Collinear angle vectors take the object's special-case branch. """
    xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    plan_ic = [internal.Angle(0, 1, 2), internal.Angle(0, 1, 3), internal.Distance(0, 3)]
    ref = np.array([ic.derivative(xyz) for ic in plan_ic])
    out = np.zeros((3, 4, 3))
    plan = internal._PrimitivePlan(plan_ic)
    rows, idx = plan.ang
    fallback = internal._angle_derivatives(xyz, idx, rows, out)
    for k in fallback:
        out[rows[k]] = plan_ic[rows[k]].derivative(xyz)
    internal._distance_derivatives(xyz, plan.dist[1], plan.dist[0], out)
    assert list(rows[fallback]) == [0]
    np.testing.assert_allclose(out, ref, rtol=0, atol=1e-14)


@pytest.mark.parametrize("name", MOLECULES)
@pytest.mark.parametrize("label,cls,kw", SYSTEMS)
def test_ginverse_eigh_matches_svd(name, label, cls, kw):
    M, x0 = _molecule(name)
    IC = cls(M, **kw)
    IC.clearCache()
    ref = IC.GInverse_SVD(x0)
    IC.clearCache()
    new = IC.GInverse_EIGH(x0)
    scale = np.max(np.abs(ref))
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-9 * scale)


@pytest.mark.parametrize("name", ['cholesterol.xyz', 'chromophore.xyz', 'water5.xyz'])
def test_trm_step_matches_svd(name):
    M, x0 = _molecule(name)
    IC = internal.DelocalizedInternalCoordinates(M, build=True, connect=False, addcart=False)
    H = IC.guess_hessian(x0)
    rng = np.random.default_rng(2)
    A = rng.normal(size=H.shape) * 0.01
    H = H + 0.5 * (A + A.T)            # indefinite in places, like a BFGS-updated Hessian
    G = rng.normal(size=H.shape[0]) * 0.01
    for v in (0.0, 1e-5, 0.01, 0.3, 2.0):
        ref = get_delta_prime_trm(v, x0, G, H, None)   # IC=None: original SVD path
        new = get_delta_prime_trm(v, x0, G, H, IC)     # cached eigendecomposition
        np.testing.assert_allclose(new[0], ref[0], rtol=1e-8, atol=1e-12)
        assert abs(new[1] - ref[1]) <= 1e-8 * max(1.0, abs(ref[1]))
        assert abs(new[2] - ref[2]) <= 1e-8 * max(1.0, abs(ref[2]))
