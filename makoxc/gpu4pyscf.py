"""GPU4PySCF interface: a NumInt whose nr_rks / nr_uks run in MakoXC.

Only the ground-state E_xc and V_xc are replaced. Gradients, Hessians, response, VV10 and
everything MakoXC does not cover (Cartesian AOs, l > 4, non-Hermitian or batched densities)
are inherited from GPU4PySCF. Skala's network functional is handled in skala.py."""
import weakref
import cupy as cp
import numpy as np
from gpu4pyscf.dft import numint as _host
from .core import MakoXC, Options

_HostNumInt = _host.NumInt
# Names whose GPU4PySCF definition is identical to a built-in functional; the rest goes through libxc.
_BUILTIN = {'b3lyp': 'b3lyp', 'b3lypg': 'b3lyp', 'pbe': 'pbe', 'pbe,pbe': 'pbe', 'pbe0': 'pbe0', 'blyp': 'blyp',
            'b88,lyp': 'blyp', 'lda,vwn': 'svwn', 'svwn': 'svwn'}
_MANAGED = ('nspin', 'device', 'keep_all_points')
_OPTIONS = [k for k, _ in Options._fields_ if k not in _MANAGED + ('rank', 'nranks')]

def _view(ptr, shape):
    mem = cp.cuda.UnownedMemory(ptr, int(np.prod(shape)) * 8, None)
    return cp.ndarray(shape, np.float64, memptr=cp.cuda.MemoryPointer(mem, 0))

def _libxc(ni, xc_code, xctype):
    ref = weakref.ref(ni)
    def fn(nspin, nvar, n, rho, exc, v):
        shape = ((2,) if nspin == 2 else ()) + ((nvar,) if nvar > 1 else ()) + (n,)
        e, vx = ref().eval_xc_eff(xc_code, _view(rho, shape), deriv=1, xctype=xctype)[:2]
        _view(exc, (n,))[:] = e.reshape(-1)
        _view(v, (nspin * nvar, n))[:] = vx.reshape(nspin * nvar, n)
        cp.cuda.get_current_stream().synchronize()
    return fn

class Accelerated:
    """What every NumInt running in MakoXC shares: options, and one engine cached per geometry and functional."""
    _keys = {'makoxc_options', '_makoxc'}

    @staticmethod
    def check_options(options):
        for k in options:
            if k not in _OPTIONS: raise TypeError(f'unknown MakoXC option {k!r}; choose from {_OPTIONS}')
        return dict(options)

    def __getstate__(self): # device memory and ctypes handles are rebuilt on demand
        d = super().__getstate__()
        d = dict(self.__dict__ if d is None else d); d['_makoxc'] = None; d.pop('gdftopt', None)
        return d
    def __setstate__(self, d): self.__dict__.update(d)

    def reset(self):
        self._makoxc = None
        return super().reset()

    @property
    def makoxc_stats(self):
        """Statistics of the current engine; None if MakoXC has not been used."""
        return self._makoxc and self._makoxc[1].stats

    @staticmethod
    def _basis_supported(mol): return not mol.cart and mol._bas[:, 1].max() <= 4

    def _cached_engine(self, mol, grids, nspin, functional, setup, **fixed):
        """functional: hashable identity of the functional; setup(engine) installs it."""
        if grids.coords is None: grids.build()
        dev = cp.cuda.get_device_id()
        key = (dev, nspin, functional, mol._atm.tobytes(), mol._bas.tobytes(), mol._env.tobytes(), id(grids.coords), id(grids.weights))
        if self._makoxc is not None and self._makoxc[0] == key: return self._makoxc[1]
        self._makoxc = None
        self._release_memory()
        opt = dict(self.makoxc_options)
        opt.setdefault('buffer_gb', min(8.0, cp.cuda.Device(dev).mem_info[0] * .25e-9))
        e = MakoXC(mol._atm, mol._bas, mol._env, cp.asnumpy(grids.coords), cp.asnumpy(grids.weights), nspin=nspin, device=dev, **fixed, **opt)
        setup(e); e.before_scf()
        self._makoxc = (key, e, grids.coords, grids.weights) # the arrays stay alive so that their ids stay unique
        return e
    def _release_memory(self): cp.get_default_memory_pool().free_all_blocks()

class NumInt(Accelerated, _HostNumInt):
    """Drop-in replacement of gpu4pyscf.dft.numint.NumInt. Keyword options are those of
    makoxc.Options (eps_ao, eps_pair, eps_gate, buffer_gb, ...)."""
    default_options = {}

    def __init__(self, **options):
        super().__init__()
        self.makoxc_options = self.check_options({**self.default_options, **options})
        self._makoxc = None

    def _supported(self, mol, xc_code, dms, hermi, ndim):
        return (hermi == 1 and getattr(dms, 'ndim', 0) == ndim and self._basis_supported(mol)
                and self._xc_type(xc_code) in ('LDA', 'GGA', 'MGGA'))

    def _engine(self, mol, grids, xc_code, nspin):
        custom = 'eval_xc_eff' in self.__dict__ # user-defined functional
        def setup(e):
            name = _BUILTIN.get(xc_code.lower().replace(' ', ''))
            if name and nspin == 1 and not custom: return e.set_functional(name)
            t = self._xc_type(xc_code); e.set_functional_callback(t, _libxc(self, xc_code, t))
        return self._cached_engine(mol, grids, nspin, (xc_code, custom), setup)

    def _run(self, mol, grids, xc_code, dms, nspin):
        dm = cp.asarray(dms).view(cp.ndarray)
        e = self._engine(mol, grids, xc_code, nspin)
        cp.cuda.get_current_stream().synchronize() # MakoXC works on the default stream
        exc, n, vxc = e.build_xc(dm)
        return n, exc, vxc

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._supported(mol, xc_code, dms, hermi, 2):
            return super().nr_rks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        return self._run(mol, grids, xc_code, dms, 1)

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        if not self._supported(mol, xc_code, dms, hermi, 3):
            return super().nr_uks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        return self._run(mol, grids, xc_code, dms, 2)

def _replacement(ni):
    if type(ni) in (_HostNumInt, NumInt): return NumInt
    if type(ni).__module__ in ('skala.pyscf.numint', 'makoxc.skala') and ni.device.type == 'cuda':
        from .skala import SkalaNumInt
        return SkalaNumInt

def accelerate(mf, **options):
    ni = getattr(mf, '_numint', None)
    cls = _replacement(ni)
    if cls is None:
        raise TypeError('makoxc.accelerate needs a molecular GPU4PySCF RKS, UKS or ROKS object, or SkalaRKS / SkalaUKS from '
                        f'skala.gpu4pyscf, got {type(mf).__module__}.{type(mf).__name__}')
    old = getattr(ni, 'makoxc_options', getattr(cls, 'default_options', {}))
    new = cls.__new__(cls)
    new.__dict__.update(ni.__dict__) # omega, user-defined functionals, the network
    new.makoxc_options, new._makoxc = cls.check_options({**old, **options}), None
    mf._numint = new
    return mf

def install(**options):
    NumInt(**options) # validates the names
    NumInt.default_options = options
    _host.NumInt = NumInt

def uninstall():
    NumInt.default_options = {}
    _host.NumInt = _HostNumInt
