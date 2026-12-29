"""MakoXC inside GPU4PySCF: same energies and forces, and the rest of the program keeps working."""
import pickle
import numpy as np, pytest
cp = pytest.importorskip('cupy'); pytest.importorskip('gpu4pyscf')
from pyscf import gto
from gpu4pyscf import dft
import makoxc
from makoxc.gpu4pyscf import NumInt
W2 = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587; O 0 0 2.9; H 0 .757 3.487; H 0 -.757 3.487'
W1 = 'O 0 0 0; H 0 .757 .587; H 0 -.757 .587'

def make(xc='b3lyp', atom=W2, basis='def2-svp', spin=0, kind=None, df=True, cart=False):
    mol = gto.M(atom=atom, basis=basis, spin=spin, cart=cart, verbose=0)
    mf = (kind or (dft.UKS if spin else dft.RKS))(mol, xc=xc)
    if df: mf = mf.density_fit()
    mf.grids.level = 2; mf.conv_tol = 1e-11
    return mf

def pair(**k):
    a, b = make(**k), makoxc.accelerate(make(**k)); ea, eb = a.kernel(), b.kernel()
    assert a.converged and b.converged and abs(ea - eb) < 1e-8
    return a, b

@pytest.mark.parametrize('xc', ['lda,vwn', 'pbe', 'b3lyp', 'wb97x', 'tpss', 'r2scan', 'm06-2x', 'wb97m-v'])
def test_rks(xc): assert pair(xc=xc)[1]._numint.makoxc_stats
@pytest.mark.parametrize('xc', ['lda,vwn', 'b3lyp', 'tpss'])
def test_uks(xc): assert pair(xc=xc, spin=2)[1]._numint.makoxc_stats
def test_roks(): assert pair(atom='O 0 0 0; O 0 0 1.2', spin=2, kind=dft.ROKS)[1]._numint.makoxc_stats
def test_direct_scf(): assert pair(df=False)[1]._numint.makoxc_stats
def test_one_electron(): assert pair(atom='H 0 0 0', spin=1)[1]._numint.makoxc_stats

def test_g_functions(): assert pair(atom='H 0 0 0; F 0 0 .92', basis='cc-pvqz', df=False)[1]._numint.makoxc_stats # f and g shells rebuild their gradients

@pytest.mark.parametrize('spin', [0, 2])
def test_gradient(spin):
    a, b = pair(spin=spin)
    assert abs(cp.asnumpy(a.nuc_grad_method().kernel()) - cp.asnumpy(b.nuc_grad_method().kernel())).max() < 1e-6
def test_hessian():
    a, b = pair(atom=W1)
    assert abs(cp.asnumpy(a.Hessian().kernel()) - cp.asnumpy(b.Hessian().kernel())).max() < 1e-5
def test_tddft():
    a, b = pair(atom=W1); x, y = a.TDA(), b.TDA(); x.nstates = y.nstates = 3; x.kernel(); y.kernel()
    assert abs(cp.asnumpy(x.e) - cp.asnumpy(y.e)).max() < 1e-6

def test_new_geometry():
    b = makoxc.accelerate(make(atom=W1)); b.kernel(); old = b._numint._makoxc[1]
    mol = gto.M(atom='O 0 0 0; H 0 .8 .6; H 0 -.7 .55', basis='def2-svp', verbose=0)
    e = b.reset(mol).kernel(); a = make(atom='O 0 0 0; H 0 .8 .6; H 0 -.7 .55')
    assert abs(e - a.kernel()) < 1e-8 and b._numint._makoxc[1] is not old
def test_engine_is_reused():
    b = makoxc.accelerate(make(atom=W1)); b.kernel(); old = b._numint._makoxc[1]; b.kernel(); assert b._numint._makoxc[1] is old
    b.xc = 'pbe'; e = b.kernel(); assert b._numint._makoxc[1] is not old and abs(e - make('pbe', atom=W1).kernel()) < 1e-8

def test_cartesian_basis_falls_back(): assert pair(atom='H 0 0 0; F 0 0 .92', cart=True)[1]._numint.makoxc_stats is None
def test_high_angular_momentum_is_declined(): # GPU4PySCF has no l = 5 integrals either, so only the decision is tested
    mol = gto.M(atom='F 0 0 0; H 0 0 .92', basis='cc-pv5z', verbose=0)
    assert not NumInt()._supported(mol, 'pbe', np.zeros((mol.nao, mol.nao)), 1, 2)
def test_batched_density_falls_back():
    b = makoxc.accelerate(make(atom=W1)); b.kernel(); a = make(atom=W1); a.grids.build(); dm = b.make_rdm1().view(cp.ndarray)
    ref = a._numint.nr_rks(a.mol, a.grids, 'pbe', dm)
    out = b._numint.nr_rks(b.mol, a.grids, 'pbe', dm)
    assert abs(float(ref[1]) - out[1]) < 1e-9 and abs(ref[2] - out[2]).max() < 1e-8

def test_custom_functional():
    b = makoxc.accelerate(make('b3lyp', atom=W1)); ni = b._numint; f = type(ni).eval_xc_eff
    ni.eval_xc_eff = lambda xc, rho, deriv=1, **k: f(ni, 'pbe', rho, deriv, **k)
    b.grids.build(); dm = cp.asarray(b.get_init_guess()).view(cp.ndarray)
    a = make('pbe', atom=W1); a.grids.build()
    assert abs(ni.nr_rks(b.mol, b.grids, 'b3lyp', dm)[1] - float(a._numint.nr_rks(a.mol, a.grids, 'pbe', dm)[1])) < 1e-8

def test_copy_pickle_to_cpu():
    b = makoxc.accelerate(make(atom=W1), eps_gate=1e-11); e = b.kernel()
    ni = pickle.loads(pickle.dumps(b._numint)); assert ni._makoxc is None and ni.makoxc_options == {'eps_gate': 1e-11}
    assert abs(b.copy().kernel() - e) < 1e-8
    assert abs(b.to_cpu().kernel() - e) < 1e-7

def test_install():
    makoxc.install(eps_gate=1e-11)
    try:
        b = make(atom=W1); assert type(b._numint) is NumInt and b._numint.makoxc_options == {'eps_gate': 1e-11}; e = b.kernel(); assert b._numint.makoxc_stats
    finally: makoxc.uninstall()
    a = make(atom=W1); assert type(a._numint) is not NumInt and abs(a.kernel() - e) < 1e-8
def test_bad_input():
    with pytest.raises(TypeError, match='unknown MakoXC option'): makoxc.accelerate(make(), nope=1)
    with pytest.raises(TypeError, match='GPU4PySCF'): makoxc.accelerate(object())
