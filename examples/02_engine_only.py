"""The three stages of the engine without a DFT program around it."""
from pyscf import dft, gto
from makoxc import MakoXC

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-tzvp')
grids = dft.gen_grid.Grids(mol).build()
dm = dft.RKS(mol).get_init_guess()

engine = MakoXC(mol._atm, mol._bas, mol._env, grids.coords, grids.weights)  # Matrix-Aligned Cells
engine.set_functional('pbe')
engine.before_scf()                                                         # Sparsity-Guided Activation
exc, nelec, vxc = engine.build_xc(dm)                                       # Kernel-Fused Pipeline
print(exc, nelec, vxc.shape)
