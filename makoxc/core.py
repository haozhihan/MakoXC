"""Python face of the C interface. Needs numpy only; cupy arrays are taken as they are."""
import ctypes as ct, os
import numpy as np
_d, _i = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)

class _System(ct.Structure):
    _fields_ = [('nshell', ct.c_int), ('center', _d), ('l', _i), ('nprim', _i), ('prim_offset', _i), ('ao_offset', _i),
                ('nprim_total', ct.c_int), ('exps', _d), ('coeffs', _d), ('nao', ct.c_int), ('ngrid', ct.c_long),
                ('coords', _d), ('weights', _d)]
class Options(ct.Structure):
    _fields_ = [('eps_ao', ct.c_double), ('eps_pair', ct.c_double), ('eps_gate', ct.c_double), ('buffer_gb', ct.c_double),
                ('sort_by_norm', ct.c_int), ('nspin', ct.c_int), ('device', ct.c_int), ('rho_width', ct.c_int), ('vxc_width', ct.c_int), ('rank', ct.c_int), ('nranks', ct.c_int), ('keep_all_points', ct.c_int)]
class _Stats(ct.Structure):
    _fields_ = [(n, ct.c_long) for n in ('n_cell_rows', 'n_macs', 'n_dense_macs', 'n_batches', 'n_grid_used', 'n_pair_tiles', 'n_pair_tiles_total')] + \
               [(n, ct.c_double) for n in ('nao_per_row', 'gemm_flops', 't_mac', 't_sga', 't_ao', 't_rho', 't_func', 't_vxc')] + [(n, ct.c_int) for n in ('ao_cached', 'rho_width', 'vxc_width')]
CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_long, ct.c_void_p, ct.c_void_p, ct.c_void_p)
GRID_CALLBACK = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_int, ct.c_long, ct.c_void_p, _d, ct.c_void_p)

_lib = ct.CDLL(os.environ.get('MAKOXC_LIB', os.path.join(os.path.dirname(__file__), 'libmakoxc.so')))
_lib.makoxc_create.restype = ct.c_void_p
_lib.makoxc_last_error.restype = ct.c_char_p
_lib.makoxc_create.argtypes = [ct.POINTER(_System), ct.POINTER(Options)]
_lib.makoxc_destroy.argtypes = [ct.c_void_p]
_lib.makoxc_set_functional.argtypes = [ct.c_void_p, ct.c_char_p]
_lib.makoxc_set_functional_callback.argtypes = [ct.c_void_p, ct.c_int, CALLBACK, ct.c_void_p]
_lib.makoxc_set_grid_functional_callback.argtypes = [ct.c_void_p, ct.c_int, GRID_CALLBACK, ct.c_void_p]
_lib.makoxc_before_scf.argtypes = [ct.c_void_p, ct.c_long, ct.c_void_p]
_lib.makoxc_build_xc.argtypes = [ct.c_void_p, ct.c_void_p, _d, _d, ct.c_void_p]
_lib.makoxc_get_stats.argtypes = [ct.c_void_p, ct.POINTER(_Stats)]
_lib.makoxc_set_profiling.argtypes = [ct.c_void_p, ct.c_int]

def _check(rc):
    if rc: raise RuntimeError('MakoXC: ' + _lib.makoxc_last_error().decode())
def _ptr(a): return a.data.ptr if hasattr(a.data, 'ptr') else a.ctypes.data
FAMILY = {'LDA': 0, 'GGA': 1, 'MGGA': 2}

class MakoXC:
    """engine = MakoXC(atm, bas, env, coords, weights)    Matrix-Aligned Cells
       engine.set_functional('b3lyp')
       engine.before_scf(shell_pairs=None)                Sparsity-Guided Activation, once
       exc, nelec, vxc = engine.build_xc(dm)              Kernel-Fused Pipeline, every iteration"""
    def __init__(self, atm, bas, env, coords, weights, **options):
        self._h = None
        o = Options(); _lib.makoxc_default_options(ct.byref(o))
        for k, v in options.items():
            if k not in dict(Options._fields_): raise TypeError(f'unknown option {k}')
            setattr(o, k, v)
        self.options = o
        fac = (0.282094791773878143, 0.488602511902919921)
        cen, l, npr, pof, aof, ex, cf, self.host_shell = [], [], [], [], [], [], [], []
        nao = 0
        for ib, b in enumerate(np.asarray(bas)):
            at, ang, n, nctr, pe, pc = int(b[0]), int(b[1]), int(b[2]), int(b[3]), int(b[5]), int(b[6])
            for c in range(nctr):
                cen.append(env[atm[at, 1]:atm[at, 1] + 3]); l.append(ang); pof.append(len(ex)); aof.append(nao)
                k = env[pc + c * n:pc + (c + 1) * n] * (fac[ang] if ang < 2 else 1.0)
                keep = k != 0
                ex += list(env[pe:pe + n][keep]); cf += list(k[keep]); npr.append(int(keep.sum()))
                nao += 2 * ang + 1; self.host_shell.append(ib)
        a = lambda x, t: np.ascontiguousarray(x, dtype=t)
        k = [a(cen, float), a(l, np.int32), a(npr, np.int32), a(pof, np.int32), a(aof, np.int32), a(ex, float), a(cf, float), a(coords, float), a(weights, float)]
        p = lambda x: x.ctypes.data_as(_d if x.dtype == float else _i)
        s = _System(len(l), p(k[0]), p(k[1]), p(k[2]), p(k[3]), p(k[4]), len(ex), p(k[5]), p(k[6]), nao, len(k[8]), p(k[7]), p(k[8]))
        self.nao = nao
        self._h = _lib.makoxc_create(ct.byref(s), ct.byref(o))
        if not self._h: _check(1)
    def set_functional(self, name): _check(_lib.makoxc_set_functional(self._h, name.lower().encode()))
    def set_functional_callback(self, family, fn):
        """fn(nspin, nvar, np, rho_ptr, exc_ptr, v_ptr) with device pointers"""
        def wrap(_, *a):
            try: fn(*a); return 0
            except Exception:
                import traceback; traceback.print_exc(); return 1
        self._cb = CALLBACK(wrap)
        _check(_lib.makoxc_set_functional_callback(self._h, FAMILY[family], self._cb, None))
    def set_grid_functional(self, family, fn):
        """For functionals that couple grid points. energy = fn(nspin, nvar, ngrid, rho_ptr, v_ptr) sees the whole
        grid in the order of coords and writes v = dE/drho, weights included. Needs keep_all_points=1."""
        def wrap(_, ns, nv, n, rho, exc, v):
            try: exc[0] = float(fn(ns, nv, n, rho, v)); return 0
            except Exception:
                import traceback; traceback.print_exc(); return 1
        cb = GRID_CALLBACK(wrap)
        _check(_lib.makoxc_set_grid_functional_callback(self._h, FAMILY[family], cb, None)); self._cb = cb
    def before_scf(self, shell_pairs=None):
        if shell_pairs is None: _check(_lib.makoxc_before_scf(self._h, 0, None))
        else: # host shells may hold several contractions
            m = {}
            for i, h in enumerate(self.host_shell): m.setdefault(h, []).append(i)
            q = np.array([(i, j) for a, b in shell_pairs for i in m[int(a)] for j in m[int(b)]], dtype=np.int32).reshape(-1, 2)
            _check(_lib.makoxc_before_scf(self._h, len(q), q.ctypes.data))
        return self
    def build_xc(self, dm, out=None):
        if not hasattr(dm.data, 'ptr'): dm = np.ascontiguousarray(dm, dtype=float)
        elif not dm.flags.c_contiguous or dm.dtype != np.float64: dm = dm.astype(np.float64, order='C')
        want = (self.nao, self.nao) if self.options.nspin == 1 else (2, self.nao, self.nao)
        if dm.shape != want: raise ValueError(f'density has shape {dm.shape}, expected {want}')
        if out is None:
            if hasattr(dm.data, 'ptr'): import cupy as xp
            else: xp = np
            out = xp.empty(dm.shape)
        e, n = ct.c_double(), (ct.c_double * self.options.nspin)()
        _check(_lib.makoxc_build_xc(self._h, _ptr(dm), ct.byref(e), n, _ptr(out)))
        return e.value, (n[0] if self.options.nspin == 1 else np.array(n[:])), out
    def profile(self, on=True): _lib.makoxc_set_profiling(self._h, int(on))
    @property
    def stats(self):
        s = _Stats(); _lib.makoxc_get_stats(self._h, ct.byref(s)); return {n: getattr(s, n) for n, _ in s._fields_}
    def __del__(self):
        if getattr(self, '_h', None): _lib.makoxc_destroy(self._h); self._h = None
