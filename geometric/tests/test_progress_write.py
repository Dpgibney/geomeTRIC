"""
Tests for Optimizer.writeProgress: the trajectory files always hold exactly the
frames of the optimizer's progress object, although a step only appends the
new frames to them.
"""

import os

import numpy as np
import pytest

import geometric
from geometric.molecule import Molecule
from . import addons

datad = addons.datad
localizer = addons.in_folder


class _Springs(geometric.engine.Engine):
    """ Harmonic springs between all atom pairs at their distances in a reference geometry. """
    def __init__(self, molecule, reference):
        super(_Springs, self).__init__(molecule)
        self.ref = np.linalg.norm(reference[:, None, :] - reference, axis=2)

    def calc_new(self, coords, dirname):
        x = coords.reshape(-1, 3)
        dr = x[:, None, :] - x
        dist = np.linalg.norm(dr, axis=2)
        k = 0.05 / (1.0 + self.ref)**2
        np.fill_diagonal(k, 0.0)
        energy = 0.5 * np.sum(k * (dist - self.ref)**2)
        gradient = 2 * np.einsum('ij,ijx->ix', k * (dist - self.ref) / (dist + 1e-60), dr)
        return {'energy': energy, 'gradient': gradient.ravel()}


@pytest.fixture
def writes(monkeypatch):
    """ A list of (file name, appended?, frames) for every Molecule.write call. """
    calls = []
    original = Molecule.write

    def write(self, fnm=None, ftype=None, append=False, selection=None, **kwargs):
        calls.append((fnm, append, None if selection is None else list(selection)))
        return original(self, fnm, ftype=ftype, append=append, selection=selection, **kwargs)
    monkeypatch.setattr(Molecule, 'write', write)
    return calls


def _holds(fnm, progress, ftype):
    """ True if the file is what writing the whole trajectory gives. """
    progress.write('expected', ftype=ftype)
    with open(fnm, 'rb') as f, open('expected', 'rb') as g:
        return f.read() == g.read()


def test_optimization_appends_to_trajectory(localizer, writes):
    M = Molecule(os.path.join(datad, 'water5.xyz'))
    reference = M.xyzs[0] * geometric.nifty.ang2bohr
    rng = np.random.default_rng(7)
    M.xyzs[0] = M.xyzs[0] + 0.05 * rng.standard_normal(M.xyzs[0].shape)
    M.write('start.xyz')
    progress = geometric.optimize.run_optimizer(customengine=_Springs(M, reference), input='start.xyz', check=0, qdata=True)
    nframes = len(progress)
    assert nframes > 4
    for fnm, ftype in (('start_optim.xyz', 'xyz'), ('qdata.txt', 'qdata')):
        mine = [(append, frames) for name, append, frames in writes if name == fnm]
        # The first evaluated step writes the starting geometry and its own frame, every later one appends its frame.
        assert mine[0] == (False, None)
        assert mine[1:] == [(True, [i]) for i in range(2, nframes)]
        assert _holds(fnm, progress, ftype)


def test_trajectory_rewritten_when_frames_change(localizer, writes):
    M = Molecule(os.path.join(datad, 'water5.xyz'))
    opt = geometric.optimize.Optimizer.__new__(geometric.optimize.Optimizer)
    opt._progress_files = {}
    opt.progress = M[0]
    opt.progress.xyzs = []
    opt.progress.qm_energies = []
    opt.progress.qm_grads = []
    opt.progress.comms = []
    count = [0]

    def add():
        i = count[0]
        count[0] += 1
        opt.progress.xyzs.append(M.xyzs[0] + 0.01 * i)
        opt.progress.qm_energies.append(-1.0 * i)
        opt.progress.qm_grads.append(np.full(M.xyzs[0].size, 0.1 * i))
        opt.progress.comms.append('Iteration %i Energy % .8f' % (i, -1.0 * i))

    def update():
        """ Bring both files up to date, check them, and return how the trajectory file was written. """
        del writes[:]
        for fnm, ftype in (('traj.xyz', 'xyz'), ('qdata.txt', 'qdata')):
            opt.writeProgress(fnm, ftype)
            assert _holds(fnm, opt.progress, ftype)
        how = [append for name, append, frames in writes if name == 'traj.xyz']
        return 'nothing' if not how else 'appended' if how[0] else 'rewritten'

    add()
    assert update() == 'rewritten'
    add()
    assert update() == 'appended'
    add()
    add()
    assert update() == 'appended'
    assert update() == 'nothing'
    # An IRC drops the frame of a rejected step and later reverses the trajectory. Both replace the progress object.
    opt.progress = opt.progress[:-1]
    add()
    assert update() == 'rewritten'
    add()
    assert update() == 'appended'
    opt.progress = opt.progress[::-1]
    add()
    assert update() == 'rewritten'
    # The file was removed, or changed by someone else.
    os.remove('traj.xyz')
    add()
    assert update() == 'rewritten'
    with open('traj.xyz', 'a') as f:
        f.write('one more line\n')
    add()
    assert update() == 'rewritten'
    # Frames that were written before were replaced or removed.
    add()
    assert update() == 'appended'
    opt.progress.xyzs[-1] = opt.progress.xyzs[-1] + 1.0
    assert update() == 'rewritten'
    opt.progress.xyzs[1] = opt.progress.xyzs[1] + 1.0
    add()
    assert update() == 'rewritten'
    del opt.progress[-1]
    assert update() == 'rewritten'
    del opt.progress[0]
    add()
    assert update() == 'rewritten'
    add()
    assert update() == 'appended'
    # A link is replaced by a file, as Molecule.write does it.
    os.rename('traj.xyz', 'target.xyz')
    try:
        os.symlink('target.xyz', 'traj.xyz')
    except (AttributeError, NotImplementedError, OSError):
        os.rename('target.xyz', 'traj.xyz')
    else:
        add()
        assert update() == 'rewritten'
        assert not os.path.islink('traj.xyz')
