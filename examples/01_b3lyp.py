"""GPU4PySCF with MakoXC: one extra line."""
from pyscf import gto
from gpu4pyscf import dft
import makoxc

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-tzvp', verbose=4)
mf = dft.RKS(mol, xc='b3lyp').density_fit()
mf = makoxc.accelerate(mf)          # <- this line
mf.kernel()
mf.nuc_grad_method().kernel()       # still GPU4PySCF
print(mf._numint.makoxc_stats)
