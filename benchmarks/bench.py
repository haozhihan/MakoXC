"""One XC build of MakoXC and GPU4PySCF (density and orbital path) for one system per process, so that running out of memory
stays local.  bench.py GEOMETRY.xyz basis [ref=0]   prints one JSON line."""
import sys, time, json, os
import numpy as np, cupy as cp, makoxc, gpu4pyscf
from pyscf import gto
from gpu4pyscf import dft
f, basis = sys.argv[1:3]; ref = 'ref=0' not in sys.argv; pool = cp.get_default_memory_pool()
mol = gto.M(atom=f, basis=basis, verbose=0, charge=0, spin=None)
if mol.nelectron % 2: mol = gto.M(atom=f, basis=basis, verbose=0, charge=1)
r = dict(mol=os.path.basename(f)[:-4], basis=basis, nao=mol.nao, natm=mol.natm, charge=mol.charge, gpu4pyscf=gpu4pyscf.__version__)
mf = dft.RKS(mol, xc='b3lyp'); mf.grids.level = 5; mf.grids.build(); r['ngrid'] = len(mf.grids.weights)
sync = lambda: cp.cuda.get_current_stream().synchronize()
def best(fn): # the first call includes the set-up; three more calls, or one more if a call takes over 8 s
    t = []; out = None
    while len(t) < 4 and not (len(t) >= 2 and t[-1] > 8):
        out = None; sync(); t0 = time.perf_counter(); out = fn(); sync(); t.append(time.perf_counter() - t0)
    return out, round(min(t[1:]), 4), round(t[0], 3)
def step(name, fn):
    pool.free_all_blocks()
    try: return fn()
    except Exception as e: r[name + '_error'] = repr(e)[:160]; pool.free_all_blocks(); return None
dm = cp.asarray(mf.get_init_guess(key='minao')).view(cp.ndarray); ni = mf._numint
k = makoxc.accelerate(dft.RKS(mol, xc='b3lyp')); k.grids = mf.grids; mk = k._numint
def mako():
    (n, x, v), r['mako'], r['mako_first'] = best(lambda: mk.nr_rks(mol, mf.grids, 'b3lyp', dm))
    s = mk.makoxc_stats; r.update(exc=float(x), nelec=float(n), cached=s['ao_cached'], batches=s['n_batches'], tiles=round(s['n_pair_tiles'] / s['n_pair_tiles_total'], 3), gemm_tflop=round(s['gemm_flops'] / 1e12, 3))
    r['mem_used_gb'] = round((lambda m: (m[1] - m[0]) / 1e9)(cp.cuda.runtime.memGetInfo()), 1); return v.get()
v = step('mako', mako); mk.reset() if v is not None else None
if ref:
    def density():
        (n, x, v1), r['gpu4pyscf_dm'], _ = best(lambda: ni.nr_rks(mol, mf.grids, 'b3lyp', dm))
        if v is not None:
            v1 = cp.asnumpy(v1); r.update(dexc=r['exc'] - float(x), dv=max(float(np.abs(v[i:i + 2048] - v1[i:i + 2048]).max()) for i in range(0, len(v), 2048)))
    step('gpu4pyscf_dm', density)
    def orbital(): # this path costs the same for any set of occupied orbitals: natural orbitals of the atomic blocks, no big eigenproblem
        a = mol.aoslice_by_atom()[:, 2:]; h = cp.asnumpy(dm); w, c, at = [], [], []
        for i, (p, q) in enumerate(a): e, u = np.linalg.eigh(h[p:q, p:q]); w.append(e); c.append(u); at += [(i, m) for m in range(q - p)]
        top = np.argsort(-np.concatenate(w), kind='stable')[:mol.nelectron // 2]; o = np.zeros((mol.nao, len(top)))
        for n, j in enumerate(top): i, m = at[j]; o[a[i, 0]:a[i, 1], n] = c[i][:, m]
        d = dm.view(type('T', (cp.ndarray,), {})); d.mo_coeff, d.mo_occ = cp.asarray(o), cp.full(len(top), 2.)
        _, r['gpu4pyscf_mo'], _ = best(lambda: ni.nr_rks(mol, mf.grids, 'b3lyp', d))
    step('gpu4pyscf_mo', orbital)
print(json.dumps(r), flush=True)
