# Installation and use

## Install

You need Linux, `nvcc` from CUDA 12, an NVIDIA GPU of the Ampere generation (sm_80) or newer, and a working [GPU4PySCF](https://github.com/pyscf/gpu4pyscf).

```bash
export CUDA_HOME=/usr/local/cuda
pip install .
```

Start Python from another folder: inside the repository, `import makoxc` finds the source files, which have no compiled library.

`pip install pytest && pytest` runs the tests; they need a GPU.

## With GPU4PySCF

```python
from pyscf import gto
from gpu4pyscf import dft
import makoxc

mol = gto.M(atom='O 0 0 0; H 0 .757 .587; H 0 -.757 .587', basis='def2-tzvp')
mf = dft.RKS(mol, xc='b3lyp').density_fit()
mf = makoxc.accelerate(mf)      # the only new line
mf.kernel()
```

To leave a script unchanged, call `makoxc.install()` once before the `RKS` / `UKS` objects are made; `makoxc.uninstall()` undoes it.

| | |
|---|---|
| Runs in MakoXC | RKS, UKS, ROKS; LDA, GGA, meta-GGA and the semilocal part of hybrids and range-separated hybrids; Skala; spherical basis functions up to g |
| Falls back to GPU4PySCF | Cartesian basis functions, h functions and higher, non-Hermitian or batched density matrices |
| Always GPU4PySCF | J and K, VV10, gradients, Hessians, TDDFT, solvent models |
| Not supported | GKS, periodic systems, meta-GGAs with the Laplacian, more than one GPU |

`mf._numint.makoxc_stats` describes the current engine. It is `None` if MakoXC was not used.

## Options

Pass them as keywords, for example `makoxc.accelerate(mf, eps_gate=1e-11, buffer_gb=20)`.

| Option | Default | Meaning |
|---|---|---|
| `eps_ao` | 1e-10 | screening of orbital values |
| `eps_pair` | 1e-10 | screening of density-matrix blocks |
| `eps_gate` | 1e-10 | skipping of cells by their norms in each iteration |
| `buffer_gb` | 8, at most 25% of the free memory | memory for orbital values; much faster if all of them fit |

The error follows the three thresholds. Set all of them to 1e-12 if you need an accurate density matrix with a nearly linearly dependent basis; this costs 20–40% more time.

## Skala

[Skala](https://github.com/microsoft/skala) needs its own package.

```python
from skala.gpu4pyscf import SkalaKS
mf = makoxc.accelerate(SkalaKS(mol, xc='skala-1.1', with_density_fit=True, auxbasis='def2-universal-jkfit'))
mf.conv_tol = 1e-8
mf.kernel()
```

The numerical noise of the network is about 1e-8 E<sub>h</sub>, so the default `conv_tol` of 1e-9 is met only by chance and can cost many extra iterations. `makoxc.install()` does not affect Skala objects.

## Without GPU4PySCF

[examples/02_engine_only.py](../examples/02_engine_only.py) uses the engine directly. The C interface is [include/makoxc/makoxc.h](../include/makoxc/makoxc.h).

| Stage in the paper | Python | C | Source |
|---|---|---|---|
| Matrix-Aligned Cells, once per grid | `MakoXC(...)` | `makoxc_create` | `src/mac.*` |
| Sparsity-Guided Activation, once before the SCF | `.before_scf()` | `makoxc_before_scf` | `src/sga.*` |
| Kernel-Fused Pipeline, every iteration | `.build_xc(dm)` | `makoxc_build_xc` | `src/kfp.*` |

`set_functional_callback` adds a semilocal functional, `set_grid_functional` one that couples grid points.

[Design notes](design.md) list what differs from the paper.
