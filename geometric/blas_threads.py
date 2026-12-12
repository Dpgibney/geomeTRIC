"""
blas_threads.py: Thread counts for geomeTRIC's own dense linear algebra.

An optimization step is mostly Python code and small BLAS calls, which can use
one core, plus a few O(n^3) LAPACK kernels on n-by-n matrices (n = number of
internal coordinates): the eigendecomposition of the Hessian and the inverse
of the G matrix. NumPy and SciPy by default run every BLAS call on as many
threads as the process has CPUs. That makes an optimization slower, not
faster, for three reasons:

1. Below a few hundred coordinates the kernels do not speed up with threads.
2. The BLAS worker threads busy-wait between calls (OpenBLAS: 75 ms, MKL:
   200 ms). geomeTRIC calls BLAS more often than that, so they never sleep;
   they lower the turbo frequency of the core running Python and, at one
   thread per logical CPU, share its physical core.
3. NumPy and SciPy wheels each bring their own OpenBLAS with its own pool.
   Code that uses both keeps two sets of workers busy-waiting, which is more
   threads than CPUs.

This module therefore
- runs the optimizer's own work on one BLAS thread (serial()), giving the
  caller's thread counts back to the engine during its calculation
  (restored()), and
- runs the O(n^3) kernels on several threads when n is large enough for that
  to pay (kernel_threads()), all of them in SciPy's BLAS so that only one pool
  is ever active (eigh(), and GInverse_CHOL in internal.py).

The thread counts are set with threadpoolctl (>= 3.0). Without it nothing is
changed: every call runs on the thread counts the caller left in force.

GEOMETRIC_BLAS_THREADS in the environment, or set_max_threads(), chooses the
largest number of threads a kernel may use:
  auto (default)  the smaller of the BLAS thread count the caller had set (the
                  lowest one, if the BLAS libraries differ) and the number of
                  physical cores the process may run on
  N               at most N threads (1 = everything on one thread)
  off             do not touch the thread pools at all

BLAS thread counts belong to the process, not to the calling thread: while an
optimization runs, BLAS calls made by other Python threads see them too.
"""

from __future__ import division

import os
from contextlib import contextmanager

import numpy as np

# Kernels on fewer coordinates than this stay on one thread.
MIN_DIM = 250
# From MIN_DIM up: two threads, or one per this many coordinates if that is more.
DIM_PER_THREAD = 150

_setting = os.environ.get('GEOMETRIC_BLAS_THREADS', 'auto').strip().lower()
_pools = None       # threadpoolctl controllers of the BLAS libraries in this process
_scopes = []        # thread counts saved by the enclosing serial() scopes
_cores = {}         # number of physical cores, by set of CPUs the process may run on

def set_max_threads(value):
    """ Choose the kernel thread limit: 'auto', 'off' or an integer (see module docstring). """
    global _setting, _pools
    _setting = str(value).strip().lower()
    _pools = None

def _get_pools():
    global _pools
    if _pools is None:
        _pools = []
        if _setting != 'off':
            try:
                # SciPy's BLAS is loaded on first use of scipy.linalg; load it so that it is found.
                import scipy.linalg  # noqa: F401
                from threadpoolctl import ThreadpoolController
                _pools = [lib for lib in ThreadpoolController().lib_controllers if lib.user_api == 'blas']
            except Exception:
                # threadpoolctl missing or older than 3.0: leave the pools alone.
                _pools = []
    return _pools

def physical_cores():
    """ Number of physical cores among the CPUs this process may run on. """
    try:
        cpus = tuple(sorted(os.sched_getaffinity(0)))
    except AttributeError:
        cpus = tuple(range(os.cpu_count() or 1))
    if cpus not in _cores:
        cores = set()
        for cpu in cpus:
            topology = '/sys/devices/system/cpu/cpu%i/topology/' % cpu
            try:
                with open(topology + 'physical_package_id') as f: package = f.read().strip()
                with open(topology + 'core_id') as f: core = f.read().strip()
                cores.add((package, core))
            except (IOError, OSError):
                cores = set(cpus)
                break
        _cores[cpus] = max(1, len(cores))
    return _cores[cpus]

def max_threads():
    """ Largest number of threads a kernel may use right now. """
    pools = _get_pools()
    if not pools:
        return 1
    if _setting != 'auto':
        try:
            return max(1, int(_setting))
        except ValueError:
            pass
    # The caller's own limit: what the pools were set to outside serial(), or are set to now.
    outside = _scopes[0] if _scopes else [lib.get_num_threads() for lib in pools]
    return max(1, min(min(outside), physical_cores()))

def kernel_threads(dim):
    """ Number of threads for an O(dim^3) LAPACK kernel on a dim-by-dim matrix. """
    if dim < MIN_DIM:
        return 1
    return max(1, min(max_threads(), max(2, dim // DIM_PER_THREAD)))

@contextmanager
def threads(count):
    """ Run the enclosed BLAS calls on this many threads, then put the thread counts back. """
    pools = _get_pools()
    saved = [lib.get_num_threads() for lib in pools]
    for lib in pools:
        lib.set_num_threads(count)
    try:
        yield
    finally:
        for lib, n in zip(pools, saved):
            lib.set_num_threads(n)

@contextmanager
def serial():
    """
    Run the enclosed code with every BLAS pool on one thread, remembering the
    thread counts in force outside, which bound what the kernels may use and
    which restored() hands back to the engine.
    """
    pools = _get_pools()
    saved = [lib.get_num_threads() for lib in pools]
    _scopes.append(saved)
    for lib in pools:
        lib.set_num_threads(1)
    try:
        yield
    finally:
        _scopes.pop()
        for lib, n in zip(pools, saved):
            lib.set_num_threads(n)

@contextmanager
def restored():
    """ Inside serial(): run the enclosed code (the engine) with the thread counts in force outside it. """
    if not _scopes:
        yield
        return
    pools = _get_pools()
    for lib, n in zip(pools, _scopes[0]):
        lib.set_num_threads(n)
    try:
        yield
    finally:
        for lib in pools:
            lib.set_num_threads(1)

def eigh(a):
    """
    Eigenvalues (ascending) and eigenvectors of a real symmetric matrix, as
    np.linalg.eigh(a): the same LAPACK routine (dsyevd, lower triangle), run
    in SciPy's BLAS on several threads when the matrix is large enough.
    """
    count = kernel_threads(a.shape[0])
    if count > 1 and a.dtype == np.float64:
        from scipy.linalg import lapack
        with threads(count):
            w, v, info = lapack.dsyevd(a, compute_v=1, lower=1)
        if info == 0:
            return w, v
    return np.linalg.eigh(a)
