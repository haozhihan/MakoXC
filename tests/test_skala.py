"""Skala's own GPU4PySCF classes against the same objects on MakoXC. Needs the skala package and its model file."""
import pickle
import numpy as np, pytest
cp = pytest.importorskip('cupy'); pytest.importorskip('skala')
import torch
from pyscf import gto
from skala.functional import LDA, PBE, TPSS, load_functional
from skala.gpu4pyscf import dft
import makoxc
W2 = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587; O 0 0 2.9; H 0 .757 3.487; H 0 -.757 3.487'
W1 = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'

@pytest.fixture(scope='module')
def skala(): return load_functional('skala-1.1', device=torch.device('cuda:0'))

def make(xc, atom=W1, basis='def2-svp', spin=0, df=True, cart=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, cart=cart, verbose=0)
    mf = (dft.SkalaUKS if spin else dft.SkalaRKS)(mol, xc)
    if df: mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf.grids.level = 2; mf.conv_tol = 1e-9
    return mf

def density(mf):
    mf.grids.build(); d = cp.asarray(mf.get_init_guess(key='minao')).view(cp.ndarray)
    return d if mf.mol.spin == 0 or d.ndim == 3 else cp.array([.5 * d, .5 * d])

def build(mf, dm): return (mf._numint.nr_rks if dm.ndim == 2 else mf._numint.nr_uks)(mf.mol, mf.grids, None, dm)

@pytest.mark.parametrize('basis', ['def2-svp', 'def2-tzvp'])
@pytest.mark.parametrize('spin', [0, 2])
def test_single_build(skala, spin, basis):
    a, b = make(skala, W2, basis, spin), makoxc.accelerate(make(skala, W2, basis, spin)); dm = density(a); b.grids.build()
    for f in (1, .97): # the second density must not see anything left over from the first
        n0, e0, v0 = build(a, f * dm); n1, e1, v1 = build(b, f * dm)
        assert abs(e1 - e0) < 1e-6 and abs(cp.asarray(n1) - cp.asarray(n0)).max() < 1e-7 and abs(v1 - v0).max() < 1e-6
    assert b._numint.makoxc_stats['n_grid_used'] == b.grids.size

@pytest.mark.parametrize('xc', [LDA, PBE, TPSS])
def test_semilocal_torch_functionals(xc): # the same path without a network, in double precision
    a, b = make(xc()), makoxc.accelerate(make(xc())); dm = density(a); b.grids.build()
    (_, e0, v0), (_, e1, v1) = build(a, dm), build(b, dm)
    assert abs(e1 - e0) < 1e-8 and abs(v1 - v0).max() < 1e-7 and b._numint.makoxc_stats

@pytest.mark.parametrize('spin,df', [(0, True), (0, False), (2, True)])
def test_scf_and_gradient(skala, spin, df):
    a, b = make(skala, spin=spin, df=df), makoxc.accelerate(make(skala, spin=spin, df=df)); ea, eb = a.kernel(), b.kernel()
    assert a.converged and b.converged and abs(ea - eb) < 1e-6 and b._numint.makoxc_stats
    assert abs(cp.asnumpy(a.nuc_grad_method().kernel()) - cp.asnumpy(b.nuc_grad_method().kernel())).max() < 1e-5

def test_density_fit_after_accelerate(skala):
    b = makoxc.accelerate(make(skala, df=False)).density_fit(auxbasis='def2-universal-jkfit'); b.grids.level = 2; b.conv_tol = 1e-9
    assert abs(b.kernel() - make(skala).kernel()) < 1e-6 and b._numint.makoxc_stats

def test_new_geometry(skala):
    b = makoxc.accelerate(make(skala)); b.kernel(); old = b._numint._makoxc[1]; W = 'O 0 0 0; H 0 .8 .6; H 0 -.7 .55'
    e = b.reset(gto.M(atom=W, basis='def2-svp', verbose=0)).kernel()
    assert abs(e - make(skala, W).kernel()) < 1e-6 and b._numint._makoxc[1] is not old

def test_engine_options_and_copy(skala):
    b = makoxc.accelerate(make(skala), eps_gate=1e-11); e = b.kernel(); old = b._numint._makoxc[1]; b.kernel(); assert b._numint._makoxc[1] is old
    c = makoxc.accelerate(b); assert c._numint.makoxc_options == {'eps_gate': 1e-11}
    assert abs(b.copy().kernel() - e) < 1e-6
    with pytest.raises(TypeError, match='unknown MakoXC option'): makoxc.accelerate(make(skala), keep_all_points=0)

def test_cartesian_basis_falls_back(skala):
    a, b = make(skala, cart=True), makoxc.accelerate(make(skala, cart=True)); dm = density(a); b.grids.build()
    assert abs(build(a, dm)[1] - build(b, dm)[1]) < 1e-6 and b._numint.makoxc_stats is None
