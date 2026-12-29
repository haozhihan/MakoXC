"""The engine by itself: PySCF CPU reference, V = dE/dD, and the options that must not change results."""
import numpy as np, pytest
cp = pytest.importorskip('cupy'); pytest.importorskip('gpu4pyscf')
from pyscf import dft, gto
from makoxc import MakoXC
from makoxc.gpu4pyscf import _view

@pytest.fixture(scope='module')
def system():
    mol = gto.M(atom='''O 0 0 0; H 0 .757 .587; H 0 -.757 .587; O 0 0 2.9; H 0 .757 3.487; H 0 -.757 3.487
                        N 3 0 0; H 3.9 .3 .2; H 2.8 -.6 .8; H 2.6 .8 .3''', basis='def2-tzvp', verbose=0)
    g = dft.gen_grid.Grids(mol); g.level = 1; g.build()
    mf = dft.RKS(mol).density_fit(); mf.grids.level = 0; mf.max_cycle = 3; mf.kernel()
    return mol, g, mf.make_rdm1()

def engine(system, **o):
    mol, g, _ = system
    return MakoXC(mol._atm, mol._bas, mol._env, g.coords, g.weights, **o)

@pytest.mark.parametrize('name,xc', [('svwn', 'lda,vwn'), ('blyp', 'blyp'), ('b3lyp', 'b3lyp'), ('pbe', 'pbe'), ('pbe0', 'pbe0')])
def test_builtin_against_pyscf(system, name, xc):
    mol, g, dm = system
    ni = dft.numint.NumInt(); ni.cutoff = 1e-15
    n0, e0, v0 = ni.nr_rks(mol, g, xc, dm)
    e = engine(system); e.set_functional(name); e.before_scf()
    for d in (dm, cp.asarray(dm)): # host and device arrays
        x, n, v = e.build_xc(d)
        assert abs(x - e0) < 1e-9 and abs(n - n0) < 1e-8 and abs(cp.asnumpy(v) - v0).max() < 1e-8

def quadratic(nspin, nvar, n, rho, exc, v):
    """f = sum_s c_s (r^2 + 0.1 |g|^2 + 0.05 r t) + 0.02 ra rb: central differences in D are exact."""
    q, u = _view(rho, (nspin, nvar, n)), _view(v, (nspin, nvar, n)); f = cp.zeros(n)
    for s in range(nspin):
        c, r = 1 + s, q[s, 0]; f += c * r * r; u[s, 0] = 2 * c * r
        if nvar > 1: f += .1 * c * (q[s, 1:4] ** 2).sum(0); u[s, 1:4] = .2 * c * q[s, 1:4]
        if nvar > 4: f += .05 * c * r * q[s, 4]; u[s, 0] += .05 * c * q[s, 4]; u[s, 4] = .05 * c * r
    if nspin == 2: f += .02 * q[0, 0] * q[1, 0]; u[0, 0] += .02 * q[1, 0]; u[1, 0] += .02 * q[0, 0]
    t = q[:, 0].sum(0); _view(exc, (n,))[:] = cp.where(t != 0, f / cp.where(t != 0, t, 1), 0)
    cp.cuda.get_current_stream().synchronize()

@pytest.mark.parametrize('family', ['LDA', 'GGA', 'MGGA'])
@pytest.mark.parametrize('nspin', [1, 2])
def test_potential_is_energy_derivative(system, family, nspin):
    dm = system[2]; D = dm if nspin == 1 else np.array([.6 * dm, .4 * dm])
    dD = np.random.default_rng(0).normal(size=D.shape) * 1e-2; dD = dD + np.swapaxes(dD, -1, -2)
    e = engine(system, nspin=nspin, eps_gate=1e-14); e.set_functional_callback(family, quadratic); e.before_scf()
    V = e.build_xc(D)[2]; fd = e.build_xc(D + .5 * dD)[0] - e.build_xc(D - .5 * dD)[0]
    assert abs(fd - (V * dD).sum()) < 1e-9 * abs(fd)

def test_execution_options_do_not_change_results(system):
    dm = system[2]
    def run(pairs=None, **o):
        e = engine(system, **o); e.set_functional_callback('MGGA', quadratic); e.before_scf(pairs); return e.build_xc(dm)
    x, n, v = run(); nb = system[0].nbas
    cases = [run([(i, j) for i in range(nb) for j in range(i + 1)]), run(buffer_gb=.02), run(sort_by_norm=0)] + \
            [run(rho_width=a, vxc_width=b) for a, b in ((1, 1), (2, 2), (2, 3))]
    parts = [run(rank=k, nranks=3) for k in range(3)]; cases.append([sum(p[i] for p in parts) for i in range(3)])
    for x1, n1, v1 in cases: assert abs(x1 - x) < 1e-8 and abs(n1 - n) < 1e-8 and abs(v1 - v).max() < 1e-8

@pytest.mark.parametrize('npt', [1, 128, 129, 300, 2000, 5000])
def test_kernel_widths(system, npt):
    """The wide GGA kernels equal the narrow ones, with a single last row and with rows that no AO reaches."""
    mol, g, dm = system
    x = np.vstack([g.coords[:npt], g.coords[:200] + 200.0, g.coords[npt:npt + 77]]); w = np.resize(g.weights[:npt], len(x))
    def run(ranks=1, **o):
        E, V = 0, 0
        for r in range(ranks):
            e = MakoXC(mol._atm, mol._bas, mol._env, x, w, nranks=ranks, rank=r, eps_gate=0.0, **o); e.set_functional('b3lyp'); e.before_scf(); u, _, v = e.build_xc(dm); E += u; V = V + v
        return E, V
    e0, a = run(rho_width=1, vxc_width=1); assert abs(a).max() > 1e-6
    for o in [dict()] + [dict(rho_width=2, vxc_width=k, **q) for k in (2, 3) for q in (dict(), dict(buffer_gb=1e-3), dict(sort_by_norm=0)) + ((dict(ranks=2),) if npt > 4000 else ())]:
        e1, v = run(**o); assert abs(e1 - e0) < 1e-11 * max(1, abs(e0)) and abs(v - a).max() < 1e-11 * max(1, abs(a).max())

@pytest.mark.parametrize('apart,dense', [(2.9, True), (20.0, False)])
@pytest.mark.parametrize('basis', ['def2-svp', 'def2-qzvp'])
def test_storage_of_the_density(apart, dense, basis):
    """D is one square array if at least half of its tiles are active, otherwise a list of tiles."""
    n = 16 if basis == 'def2-svp' else 4
    mol = gto.M(atom=[(s, (x, y, z + apart * i)) for i in range(n) for s, x, y, z in (('O', 0, 0, 0), ('H', 0, .757, .587), ('H', 0, -.757, .587))], basis=basis, verbose=0)
    g = dft.gen_grid.Grids(mol); g.level = 0; g.build(); dm = dft.RKS(mol).get_init_guess(key='minao')
    dm = dm + 1e-2 * mol.intor('int1e_ovlp')
    ni = dft.numint.NumInt(); ni.cutoff = 1e-15; n0, e0, v0 = ni.nr_rks(mol, g, 'b3lyp', dm)
    for width in (1, 2):
        e = MakoXC(mol._atm, mol._bas, mol._env, g.coords, g.weights, rho_width=width, eps_ao=1e-12, eps_pair=1e-12, eps_gate=1e-12); e.set_functional('b3lyp'); e.before_scf()
        x, n1, v = e.build_xc(dm); s = e.stats
        assert (2 * s['n_pair_tiles'] >= s['n_pair_tiles_total']) == dense
        assert abs(x - e0) < 1e-9 and abs(n1 - n0) < 1e-8 and abs(cp.asnumpy(v) - v0).max() < 1e-8

@pytest.mark.parametrize('nspin', [1, 2])
def test_grid_functional(system, nspin):
    """The whole grid arrives in host order with zero-weight points, and coupled points give V = dE/dD."""
    mol, g, dm = system; D = dm if nspin == 1 else np.array([.6 * dm, .4 * dm]); w = g.weights.copy(); w[::5] = 0; seen = []
    a = cp.cos(.1 * cp.arange(len(w))) * 1e-3
    def f(ns, nvar, n, rho, v): # E = (sum_p a_p rho_p)^2 + sum_p a_p^2 (|grad rho_p|^2 + rho_p tau_p)
        q, u = _view(rho, (ns, nvar, n)), _view(v, (ns, nvar, n)); seen[:] = [cp.asnumpy(q)]; S = (a * q[:, 0].sum(0)).sum()
        u[:, 0] = 2 * S * a + a * a * q[:, 4]; u[:, 1:4] = 2 * a * a * q[:, 1:4]; u[:, 4] = a * a * q[:, 0]
        cp.cuda.get_current_stream().synchronize()
        return S ** 2 + (a * a * ((q[:, 1:4] ** 2).sum(1) + q[:, 0] * q[:, 4])).sum()
    e = MakoXC(mol._atm, mol._bas, mol._env, g.coords, w, nspin=nspin, keep_all_points=1, eps_gate=1e-14); e.set_grid_functional('MGGA', f); e.before_scf()
    _, nel, V = e.build_xc(D); ao = dft.numint.eval_ao(mol, g.coords, deriv=1)
    ref = np.array([dft.numint.eval_rho(mol, ao, d, xctype='MGGA', with_lapl=False) for d in D.reshape(-1, mol.nao, mol.nao)])
    assert abs(seen[0] - ref).max() < 1e-8 and abs(np.ravel(nel) - ref[:, 0] @ w).max() < 1e-8
    dD = np.random.default_rng(0).normal(size=D.shape) * 1e-2; dD = dD + np.swapaxes(dD, -1, -2)
    fd = e.build_xc(D + .5 * dD)[0] - e.build_xc(D - .5 * dD)[0]
    assert abs(fd - (V * dD).sum()) < 1e-9 * abs(fd)

def test_errors(system):
    e = engine(system)
    with pytest.raises(RuntimeError, match='not built in'): e.set_functional('nope')
    with pytest.raises(RuntimeError, match='set a functional'): e.before_scf()
    e.set_functional('pbe')
    with pytest.raises(RuntimeError, match='before_scf'): e.build_xc(system[2])
    e.before_scf()
    with pytest.raises(ValueError): e.build_xc(system[2][:5, :5])
    with pytest.raises(TypeError): engine(system, nope=1)
    with pytest.raises(RuntimeError, match='keep_all_points'): e.set_grid_functional('LDA', None)
    e = engine(system, keep_all_points=1); e.set_grid_functional('LDA', lambda *a: 1 / 0); e.before_scf()
    with pytest.raises(RuntimeError, match='callback failed'): e.build_xc(system[2])
