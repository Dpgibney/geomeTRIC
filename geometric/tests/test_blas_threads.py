"""
Tests for the BLAS thread policy in geometric.blas_threads: the scopes set and
restore the thread counts, the kernels that run threaded reproduce the
single-thread code paths, and an optimization leaves the caller's thread
counts as it found them.
"""

import os
import tempfile

import numpy as np
import pytest

import geometric
from geometric import blas_threads, internal
from geometric.step import _symmetric_eigh_cached
from . import addons

datad = addons.datad
localizer = addons.in_folder

needs_pools = pytest.mark.skipif(not blas_threads._get_pools(), reason="threadpoolctl >= 3.0 or a BLAS it knows is not available")
# Two BLAS threads sharing one CPU busy-wait on each other: correct, but an optimization then takes minutes.
_ncpu = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
needs_two_cpus = pytest.mark.skipif(_ncpu < 2, reason="needs two CPUs to run two BLAS threads")


def _counts():
    return [lib.get_num_threads() for lib in blas_threads._get_pools()]


@pytest.fixture(autouse=True)
def restore_policy():
    setting, min_dim, per_thread, counts = blas_threads._setting, blas_threads.MIN_DIM, blas_threads.DIM_PER_THREAD, _counts()
    yield
    blas_threads.MIN_DIM, blas_threads.DIM_PER_THREAD = min_dim, per_thread
    blas_threads.set_max_threads(setting)
    for lib, n in zip(blas_threads._get_pools(), counts):
        lib.set_num_threads(n)


def _thread_everything(count=2):
    """ Make every kernel take its threaded path, whatever the matrix size. """
    blas_threads.MIN_DIM, blas_threads.DIM_PER_THREAD = 0, 1
    blas_threads.set_max_threads(count)


@needs_pools
def test_kernel_threads_follow_size_and_limit():
    blas_threads.set_max_threads(8)
    assert blas_threads.kernel_threads(54) == 1
    assert blas_threads.kernel_threads(blas_threads.MIN_DIM - 1) == 1
    assert blas_threads.kernel_threads(blas_threads.MIN_DIM) == 2
    assert blas_threads.kernel_threads(4 * blas_threads.DIM_PER_THREAD) == 4
    assert blas_threads.kernel_threads(5000) == 8
    blas_threads.set_max_threads(1)
    assert blas_threads.kernel_threads(5000) == 1


def test_off_leaves_pools_alone():
    blas_threads.set_max_threads('off')
    assert blas_threads._get_pools() == []
    assert blas_threads.kernel_threads(5000) == 1
    with blas_threads.serial():
        with blas_threads.restored():
            pass


@needs_pools
def test_auto_limit_is_the_callers_thread_count():
    blas_threads.set_max_threads('auto')
    pools = blas_threads._get_pools()
    for lib in pools:
        lib.set_num_threads(2)
    assert blas_threads.max_threads() == min(2, blas_threads.physical_cores())
    with blas_threads.serial():
        # inside the scope the pools are at 1, the limit is still what the caller had
        assert blas_threads.max_threads() == min(2, blas_threads.physical_cores())
    # libraries with different counts: the lowest one is the caller's limit
    for i, lib in enumerate(pools):
        lib.set_num_threads(2 if i == 0 else 3)
    assert blas_threads.max_threads() == min(2, blas_threads.physical_cores())
    for lib in pools:
        lib.set_num_threads(1)
    assert blas_threads.max_threads() == 1


@pytest.mark.skipif(not hasattr(os, 'sched_setaffinity'), reason="needs CPU affinity")
def test_physical_cores_follow_affinity():
    cpus = os.sched_getaffinity(0)
    assert 1 <= blas_threads.physical_cores() <= len(cpus)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        assert blas_threads.physical_cores() == 1
    finally:
        os.sched_setaffinity(0, cpus)
    assert 1 <= blas_threads.physical_cores() <= len(cpus)


@needs_pools
def test_scopes_set_and_restore():
    pools = blas_threads._get_pools()
    for lib in pools:
        lib.set_num_threads(2)
    with blas_threads.serial():
        assert _counts() == [1] * len(pools)
        with blas_threads.serial():
            with blas_threads.restored():
                assert _counts() == [2] * len(pools)
            assert _counts() == [1] * len(pools)
        with blas_threads.threads(2):
            assert _counts() == [2] * len(pools)
        assert _counts() == [1] * len(pools)
    assert _counts() == [2] * len(pools)
    with pytest.raises(RuntimeError):
        with blas_threads.serial():
            raise RuntimeError
    assert _counts() == [2] * len(pools)
    assert blas_threads._scopes == []


@needs_pools
def test_threaded_eigh_matches_numpy():
    rng = np.random.default_rng(0)
    A = rng.standard_normal((120, 120))
    A = A + A.T
    w0, v0 = np.linalg.eigh(A)
    _thread_everything()
    assert blas_threads.kernel_threads(120) == 2
    w1, v1 = blas_threads.eigh(A)
    np.testing.assert_allclose(w1, w0, rtol=0, atol=1e-11 * np.abs(w0).max())
    np.testing.assert_allclose(np.dot(v1 * w1, v1.T), A, rtol=0, atol=1e-11 * np.abs(A).max())
    # eigenvectors agree up to sign (the eigenvalues of a random matrix are distinct)
    np.testing.assert_allclose(np.abs(np.sum(v0 * v1, axis=0)), 1.0, rtol=0, atol=1e-9)
    # other precisions are left to NumPy
    assert blas_threads.eigh(A.astype(np.float32))[0].dtype == np.float32


@needs_pools
@pytest.mark.parametrize("name", ['cholesterol.xyz', 'chromophore.xyz', 'water5.xyz'])
@pytest.mark.parametrize("connect", [True, False])
def test_threaded_ginverse_matches_single_thread(name, connect):
    M = geometric.molecule.Molecule(os.path.join(datad, name))
    x0 = M.xyzs[0].flatten() * geometric.nifty.ang2bohr
    IC = internal.DelocalizedInternalCoordinates(M, build=True, connect=connect, addcart=False)
    blas_threads.set_max_threads(1)
    ref = IC.GInverse(x0)
    IC.clearCache()
    _thread_everything()
    counts = _counts()
    new = IC.GInverse(x0)
    assert _counts() == counts
    np.testing.assert_allclose(new, ref, rtol=0, atol=1e-9 * np.abs(ref).max())
    np.testing.assert_array_equal(new, new.T)
    # the cached Hessian eigendecomposition takes the threaded path too
    H = IC.guess_hessian(x0)
    w0, v0 = np.linalg.eigh(H)
    w1, v1 = _symmetric_eigh_cached(IC, H)
    np.testing.assert_allclose(w1, w0, rtol=0, atol=1e-11 * np.abs(w0).max())


class _Model(geometric.engine.Engine):
    """ Harmonic springs between all atom pairs at their distances in a reference geometry. """
    def __init__(self, molecule, reference):
        super(_Model, self).__init__(molecule)
        self.ref = np.linalg.norm(reference[:, None, :] - reference, axis=2)
        self.seen = []

    def calc_new(self, coords, dirname):
        self.seen.append(_counts())
        x = coords.reshape(-1, 3)
        dr = x[:, None, :] - x
        dist = np.linalg.norm(dr, axis=2)
        k = 0.05 / (1.0 + self.ref)**2
        np.fill_diagonal(k, 0.0)
        energy = 0.5 * np.sum(k * (dist - self.ref)**2)
        gradient = 2 * np.einsum('ij,ijx->ix', k * (dist - self.ref) / (dist + 1e-60), dr)
        return {'energy': energy, 'gradient': gradient.ravel()}


def _optimize():
    M = geometric.molecule.Molecule(os.path.join(datad, 'cholesterol.xyz'))
    reference = M.xyzs[0] * geometric.nifty.ang2bohr
    rng = np.random.default_rng(7)
    M.xyzs[0] = M.xyzs[0] + 0.05 * rng.standard_normal(M.xyzs[0].shape)
    engine = _Model(M, reference)
    with tempfile.NamedTemporaryFile(mode="w+", delete=False) as tmpf:
        progress = geometric.optimize.run_optimizer(customengine=engine, check=0, input=tmpf.name, coordsys='dlc')
    return progress, engine


@needs_pools
def test_optimization_restores_thread_counts(localizer):
    pools = blas_threads._get_pools()
    for lib in pools:
        lib.set_num_threads(2)
    blas_threads.set_max_threads(1)
    progress, engine = _optimize()
    # the engine computed with the caller's thread counts, and they are back afterwards
    assert len(engine.seen) == len(progress.xyzs)
    assert all(seen == [2] * len(pools) for seen in engine.seen)
    assert _counts() == [2] * len(pools)
    assert blas_threads._scopes == []


@needs_pools
@needs_two_cpus
def test_threaded_optimization_same_result(localizer):
    pools = blas_threads._get_pools()
    for lib in pools:
        lib.set_num_threads(2)
    blas_threads.set_max_threads(1)
    ref, engine = _optimize()
    _thread_everything()
    new, engine = _optimize()
    assert all(seen == [2] * len(pools) for seen in engine.seen)
    assert _counts() == [2] * len(pools)
    assert abs(new.qm_energies[-1] - ref.qm_energies[-1]) < 1e-8
    assert abs(len(new.xyzs) - len(ref.xyzs)) <= 2
    np.testing.assert_allclose(new.xyzs[-1], ref.xyzs[-1], rtol=0, atol=2e-3)
