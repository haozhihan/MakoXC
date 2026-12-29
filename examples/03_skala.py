"""Skala, Microsoft's neural-network functional, on MakoXC. Needs the skala package for GPU4PySCF."""
from pyscf import gto
from skala.gpu4pyscf import SkalaKS
import makoxc
mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-tzvp')
mf = SkalaKS(mol, xc='skala-1.1', with_density_fit=True, auxbasis='def2-universal-jkfit')
mf = makoxc.accelerate(mf)
mf.kernel()
print(mf.nuc_grad_method().kernel())
print(mf._numint.makoxc_stats)
