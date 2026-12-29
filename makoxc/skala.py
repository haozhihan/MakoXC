"""Skala, Microsoft's neural-network functional (github.com/microsoft/skala), on MakoXC.

    from skala.gpu4pyscf import SkalaKS
    mf = makoxc.accelerate(SkalaKS(mol, xc='skala-1.1'))

MakoXC computes rho, grad rho and tau on the whole grid and later V. In between, the network runs in
PyTorch with Skala's own code, which feeds it whole atoms at a time. Gradients, response and the total
density are inherited from Skala. Needs the skala package; imported by makoxc.accelerate on demand."""
import cupy as cp
import torch
from skala.features import Feature
from skala.gpu4pyscf.grids import SkalaGrids
from skala.pyscf.model_chunking import ModelFeatureChunker, ModelFeaturePlan
from skala.pyscf.numint import SkalaNumInt as _HostNumInt
from .gpu4pyscf import Accelerated, _view

# AO-derived inputs in the order both programs store them: rho | dx dy dz | tau = 1/2 sum |grad psi|^2
_FAMILY = {frozenset({Feature.DENSITY}): 'LDA', frozenset({Feature.DENSITY, Feature.GRAD}): 'GGA',
           frozenset({Feature.DENSITY, Feature.GRAD, Feature.KIN}): 'MGGA'}

def _network(functional, plan, safety, mol, grids):
    """energy(rho) and dE/drho on the whole grid: the steps of skala's XCIntegrator.__call__ without its AO part."""
    def fn(nspin, nvar, n, rho, v):
        shape = ((2,) if nspin == 2 else ()) + (nvar, n)
        x, g = torch.from_dlpack(_view(rho, shape)), torch.from_dlpack(_view(v, shape))
        like_dm = x.new_empty(shape[:-2] + (0, 0)) # the chunker only takes device, dtype and the number of spins from it
        energy = x.new_zeros(())
        for chunk in ModelFeatureChunker(mol, like_dm, grids, atom_major_raw_features=x, feature_plan=plan, deriv_order=1, safety_fraction=safety):
            e = functional.get_exc(chunk.model_features)
            d, = torch.autograd.grad(e, chunk.raw_features, torch.ones_like(e))
            g.index_copy_(-1, chunk.grid_indices, d) # the chunks cover every point exactly once
            energy += e.detach()
        torch.cuda.synchronize()
        return energy.item()
    return fn

class SkalaNumInt(Accelerated, _HostNumInt):
    """Drop-in replacement of skala.pyscf.numint.SkalaNumInt on a GPU, made by makoxc.accelerate."""
    def _release_memory(self): # CuPy allocates through PyTorch once skala is imported
        super()._release_memory(); torch.cuda.empty_cache()

    def _run(self, mol, grids, dms, nspin):
        """(energy, electrons, V), or None if this case is left to Skala"""
        f, spec = self.func, self.integrator.feature_spec | {Feature.DENSITY, Feature.GRID_WEIGHTS}
        family = _FAMILY.get(frozenset(k for k, _ in spec.ao_features))
        if family is None or not self._basis_supported(mol) or not isinstance(grids, SkalaGrids): return None
        plan = ModelFeaturePlan(spec | {Feature.ATOMIC_GRID_SIZES}, spec)
        safety = self.integrator.evaluation_policy.safety_fraction
        e = self._cached_engine(mol, grids, nspin, id(f), lambda e: e.set_grid_functional(family, _network(f, plan, safety, mol, grids)), keep_all_points=1)
        dm = cp.asarray(dms).view(cp.ndarray)
        cp.cuda.get_current_stream().synchronize() # MakoXC works on the default stream
        return e.build_xc(dm)

    def nr_rks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        out = self._run(mol, grids, dms, 1) if relativity == 0 and hermi == 1 and dms.ndim == 2 else None
        if out is None: return super().nr_rks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        return out[1], out[0], out[2]

    def nr_uks(self, mol, grids, xc_code, dms, relativity=0, hermi=1, max_memory=2000, verbose=None):
        out = self._run(mol, grids, dms, 2) if relativity == 0 and hermi == 1 and dms.ndim == 3 and len(dms) == 2 else None
        if out is None: return super().nr_uks(mol, grids, xc_code, dms, relativity, hermi, max_memory, verbose)
        return cp.asarray(out[1]), out[0], out[2]
