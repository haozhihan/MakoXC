# Benchmarks

All timings are for version 0.2.0 on one NVIDIA A100-SXM4-80GB, December 2026. They are the shortest of several calls after the first, for one XC build with the initial-guess density (`minao`) and all thresholds at 1e-10.

```bash
python benchmarks/bench.py molecule.xyz def2-tzvp   # MakoXC and GPU4PySCF for one molecule
python benchmarks/summary.py                        # averages from the recorded timings, no GPU needed
```

## B3LYP, level-5 grid

The table is in the [README](../README.md#performance), the data in [a100_b3lyp.jsonl](../benchmarks/a100_b3lyp.jsonl). Average speedups over the five systems, with the range in brackets:

| Basis | GPU4PySCF, faster path | GPU4PySCF, orbital path | GauXC |
|---|---|---|---|
| def2-SVP | 15.0 (12.9–16.5) | 26.6 (16.0–42.3) | 15.5 (10.4–21.3) |
| def2-TZVP | 8.8 (7.4–11.5) | 17.5 (11.7–26.5) | 12.0 (7.4–19.8) |
| def2-QZVP | 7.3 (5.3–11.1) | 11.1 (7.6–15.8) | 13.4 (6.9–22.9), 4 systems |

- **GPU4PySCF** 1.9.0, same card and same run. It has two code paths, from the density matrix or from the occupied orbitals; a real SCF takes the orbital path.
- **GauXC** 1.0 with the CUTLASS backend, on the grid and density of PySCF. Backend and batch size (512–8192) were tuned on (H₂O)₆₀. Times are the faster of runs on two servers with the same card. (Gly)₁₀₀ with def2-QZVP does not fit in memory.
- In a real SCF with density fitting, the XC step for (H₂O)₆₀ drops from 0.81 to 0.049 s (def2-SVP) and from 1.19 to 0.097 s (def2-TZVP).

## Skala, level-3 grid

Closed shell, Skala 2026.10 with model skala-1.1, GPU4PySCF 1.9.3, PyTorch 2.14.1. Times in seconds; “network” is part of the MakoXC time. Data: [a100_skala.jsonl](../benchmarks/a100_skala.jsonl).

| System | Basis | Orbitals | Skala’s own integration | MakoXC | Speedup | Network | GauXC |
|---|---|---|---|---|---|---|---|
| (H₂O)₃₀ | def2-SVP | 720 | 0.65 | 0.36 | 1.83× | 0.34 | 1.13 |
| (H₂O)₆₀ | def2-SVP | 1,440 | 1.27 | 0.70 | 1.81× | 0.63 | 2.96 |
| (H₂O)₁₂₀ | def2-SVP | 2,880 | 2.56 | 1.41 | 1.82× | 1.23 | out of memory |
| (Gly)₃₀ | def2-SVP | 2,154 | 1.63 | 0.88 | 1.85× | 0.81 | out of memory |
| (Gly)₆₀ | def2-SVP | 4,284 | 3.21 | 1.72 | 1.87× | 1.59 | out of memory |
| (H₂O)₃₀ | def2-TZVP | 1,290 | 0.69 | 0.39 | 1.78× | 0.34 | 1.69 |
| (H₂O)₆₀ | def2-TZVP | 2,580 | 1.60 | 0.77 | 2.08× | 0.63 | 4.74 |
| (H₂O)₁₂₀ | def2-TZVP | 5,160 | 3.61 | 1.57 | 2.30× | 1.23 | out of memory |
| (Gly)₃₀ | def2-TZVP | 4,303 | 1.69 | 0.97 | 1.73× | 0.81 | out of memory |
| (Gly)₆₀ | def2-TZVP | 8,563 | 3.34 | 1.91 | 1.75× | 1.59 | out of memory |

- The energies differ by less than 1e-8 E<sub>h</sub> here and by up to 3e-8 E<sub>h</sub> in repeated runs. Skala’s own integration is not reproducible beyond about 1e-8 E<sub>h</sub> either.
- GauXC (branch `skala`, 2c236c4) evaluates Skala only with two spins, about twice the work for a closed shell, and runs out of memory on the larger systems.

## Share of the peak

Floating-point operations done on the Tensor Cores, counted on the card after screening, divided by the time of the whole XC build and by 19.5 TFLOPS. B3LYP, level-5 grid, all orbital values in memory:

| System | Basis | Orbitals | Time (s) | TFLOPS | Share of peak |
|---|---|---|---|---|---|
| C₆₀ | aug-cc-pVTZ | 2,760 | 0.765 | 15.2 | 78.1% |
| C₃₅H₃₆ | aug-cc-pVTZ | 2,438 | 0.684 | 15.2 | 77.8% |
| (MgO)₃₂ | def2-QZVP | 3,456 | 0.513 | 15.1 | 77.2% |
| (H₂O)₂₀ | aug-cc-pVQZ | 3,440 | 0.329 | 14.9 | 76.3% |
| C₆₀ | def2-QZVP | 3,420 | 0.389 | 14.8 | 75.9% |
| Paclitaxel | aug-cc-pVTZ | 3,933 | 0.801 | 14.8 | 75.7% |

With the default buffer, glycine chains and water clusters reach 38–40% with def2-SVP, 48–53% with def2-TZVP and 62–63% with def2-QZVP, almost independent of their size.

## The charts “Efficient” and “Scalable” in the README

- **Efficient:** the systems of the table above, orbital evaluation not included. Only multiplications that survive the screening count. DGEMM is cuBLAS in batches of the same block shapes; on very large square matrices it reaches 18.7 TFLOPS.
- **Scalable:** the systems made longer in one direction, def2-TZVP, level-5 grid, orbital evaluation included. C₆₀ becomes a carbon nanotube, C₃₅H₃₆ a diamond rod, (MgO)₃₂ a longer crystal, and the water clusters form a row. N is the number of atoms, and each exponent is taken between the two longest systems. Compact clusters still grow faster at these sizes.

## Accuracy

Difference from GPU4PySCF for B3LYP on the same level-3 grid and initial-guess density, with all three thresholds set to the same value:

| System | Basis | ΔE<sub>xc</sub> (E<sub>h</sub>) at 1e-10 / 1e-11 / 1e-12 | max ΔV |
|---|---|---|---|
| (H₂O)₆₀ | def2-SVP | 9e-11 / 8e-12 / 2e-12 | 3e-9 / 2e-10 / 2e-11 |
| (Gly)₃₀ | def2-TZVP | 2e-10 / 2e-11 / 6e-12 | 2e-9 / 2e-10 / 1e-11 |
| (H₂O)₆₀ | def2-QZVP | 7e-10 / 7e-11 / 7e-12 | 1e-8 / 9e-10 / 9e-11 |
| (MgO)₃₂ | def2-QZVP | 2e-9 / 1e-10 / 3e-11 | 1e-8 / 9e-10 / 7e-11 |
| C₆₀ | aug-cc-pVTZ | 4e-10 / 3e-11 / 2e-12 | 5e-9 / 6e-10 / 8e-11 |

After a full SCF (B3LYP/def2-SVP, level 3), energies agree to about 1e-10 E<sub>h</sub>. Forces differ by at most 1.5e-5 E<sub>h</sub>/bohr for (MgO)₃₂ and 7e-7 for paclitaxel, no more than two GPU4PySCF runs that start from different densities.
