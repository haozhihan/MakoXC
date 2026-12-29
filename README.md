<p align="center"><a href="https://haozhihan.github.io/blog/2026/makoxc/"><img src="docs/images/banner.webp" width="100%" alt="MakoXC: efficient and scalable exchange–correlation for DFT on GPUs. 7–15× faster than GPU4PySCF, 12–15× faster than GauXC, 15 TFLOPS in FP64 on one A100, O(N) as molecules grow."></a></p>

<p align="center">
<a href="https://www.computer.org/csdl/proceedings-article/sc/2026/478900c457/2lkuBd8T32g"><img src="https://img.shields.io/badge/SC26-Paper-c2354f" alt="Paper at SC26"></a>
<a href="https://arxiv.org/abs/2609.01025"><img src="https://img.shields.io/badge/arXiv-2609.01025-c2354f" alt="arXiv 2609.01025"></a>
<a href="#quick-start"><img src="https://img.shields.io/badge/CUDA-12-1f5fbf" alt="CUDA 12"></a>
<a href="https://github.com/pyscf/gpu4pyscf"><img src="https://img.shields.io/badge/GPU4PySCF-one_line-1f5fbf" alt="Works with GPU4PySCF"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0a2540" alt="Apache License 2.0"></a>
</p>

<p align="center">
<a href="https://haozhihan.github.io/blog/2026/makoxc/"><b>Blog</b></a> ·
<a href="https://arxiv.org/abs/2609.01025">Paper</a> ·
<a href="#performance">Performance</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="docs/usage.md">Documentation</a> ·
<a href="#citation">Citation</a>
</p>

<h3 align="center">Near-peak GPU throughput. Near-linear scaling. For the first time, both.</h3>

Exchange–correlation (XC) codes for DFT had to choose: dense matrices that fill the GPU but scale as N<sup>3</sup>, or sparse ones that scale but starve it. **MakoXC ends the trade-off:** up to **15 TFLOPS in FP64 on one A100, 78% of its peak**, at near-linear cost.

- **Fast.** Up to 16× over GPU4PySCF and 22× over GauXC.
- **Protein-scale.** One XC build for crambin, 642 atoms, in 0.4 s.
- **Accurate.** XC energies within 4×10<sup>−9</sup> E<sub>h</sub> of GPU4PySCF.
- **General.** LDA to hybrids, and Microsoft’s neural functional [Skala](#skala).

One line adds it to [GPU4PySCF](https://github.com/pyscf/gpu4pyscf):

```python
mf = dft.RKS(mol, xc='b3lyp').density_fit()
mf = makoxc.accelerate(mf)      # the only new line
mf.kernel()
```

## News

- 🚀 **29 Dec 2026** MakoXC is open source under the Apache License 2.0
- 📝 **27 Dec 2026** [Blog post: how MakoXC works](https://haozhihan.github.io/blog/2026/makoxc/)
- ⚡ **26 Dec 2026** New kernels, [new A100 timings](#performance), and support for [Skala](#skala)
- 🎤 **19 Nov 2026** [MakoXC presented at SC26 in Chicago](https://sc26.conference-program.com/presentation/?id=pap732&sess=sess226)

<details><summary>Earlier news</summary>

- 📖 **15 Nov 2026** [Paper published in the SC26 proceedings (IEEE)](https://www.computer.org/csdl/proceedings-article/sc/2026/478900c457/2lkuBd8T32g)
- 🎤 **20 Oct 2026** [MakoXC presented at CCF HPC China 2026 in Shenzhen](https://ccf.org.cn/hpcchina2026/schedule_d_4013)
- 🌟 **9 Sep 2026** [Research Spotlight from Tsinghua AIR](https://mp.weixin.qq.com/s/JwN5XQppjFvLexsnEe-UhA)
- 📄 **1 Sep 2026** [Paper available on arXiv](https://arxiv.org/abs/2609.01025)

</details>

## Performance

<p align="center"><img src="docs/images/performance.png" width="100%" alt="Time of one XC build relative to MakoXC for five systems and three basis sets. Average speedups over GPU4PySCF: 15.0, 8.8 and 7.3 with def2-SVP, def2-TZVP and def2-QZVP. Over GauXC: 15.5, 12.0 and 13.4."></p>

One A100, B3LYP, level-5 grid, the same grid and density for all codes. In a real SCF for (H<sub>2</sub>O)<sub>60</sub> with def2-SVP, the XC step drops from 0.81 s to 0.05 s per iteration. Crambin takes 0.40 s with def2-SVP and 3.4 s with def2-QZVP.

<details><summary>All numbers</summary>

| System | Basis | Atoms | Orbitals | MakoXC (s) | GPU4PySCF (s) | GauXC (s) | ΔE<sub>xc</sub> (E<sub>h</sub>) | max ΔV |
|---|---|---|---|---|---|---|---|---|
| (H<sub>2</sub>O)<sub>60</sub> | def2-SVP | 180 | 1,440 | 0.048 | 0.622 | 0.936 | 2.0×10<sup>−10</sup> | 1.2×10<sup>−8</sup> |
| (H<sub>2</sub>O)<sub>120</sub> | def2-SVP | 360 | 2,880 | 0.114 | 1.510 | 2.433 | 4.7×10<sup>−10</sup> | 1.3×10<sup>−8</sup> |
| (Gly)<sub>30</sub> | def2-SVP | 213 | 2,154 | 0.047 | 0.752 | 0.704 | 1.8×10<sup>−10</sup> | 3.3×10<sup>−9</sup> |
| (Gly)<sub>60</sub> | def2-SVP | 423 | 4,284 | 0.095 | 1.570 | 1.068 | 3.7×10<sup>−10</sup> | 3.2×10<sup>−9</sup> |
| (Gly)<sub>100</sub> | def2-SVP | 703 | 7,124 | 0.158 | 2.541 | 1.646 | 6.0×10<sup>−10</sup> | 3.4×10<sup>−9</sup> |
| (H<sub>2</sub>O)<sub>60</sub> | def2-TZVP | 180 | 2,580 | 0.094 | 0.911 | 1.612 | 4.9×10<sup>−10</sup> | 1.9×10<sup>−8</sup> |
| (H<sub>2</sub>O)<sub>120</sub> | def2-TZVP | 360 | 5,160 | 0.229 | 2.630 | 4.547 | 1.2×10<sup>−9</sup> | 1.9×10<sup>−8</sup> |
| (Gly)<sub>30</sub> | def2-TZVP | 213 | 4,303 | 0.119 | 0.885 | 0.966 | 5.0×10<sup>−10</sup> | 5.5×10<sup>−9</sup> |
| (Gly)<sub>60</sub> | def2-TZVP | 423 | 8,563 | 0.239 | 1.913 | 1.795 | 9.7×10<sup>−10</sup> | 5.5×10<sup>−9</sup> |
| (Gly)<sub>100</sub> | def2-TZVP | 703 | 14,243 | 0.399 | 3.053 | 2.965 | 1.7×10<sup>−9</sup> | 5.6×10<sup>−9</sup> |
| (H<sub>2</sub>O)<sub>60</sub> | def2-QZVP | 180 | 7,020 | 0.330 | 2.692 | 5.505 | 1.2×10<sup>−9</sup> | 4.2×10<sup>−8</sup> |
| (H<sub>2</sub>O)<sub>120</sub> | def2-QZVP | 360 | 14,040 | 0.809 | 8.959 | 18.522 | 2.8×10<sup>−9</sup> | 4.9×10<sup>−8</sup> |
| (Gly)<sub>30</sub> | def2-QZVP | 213 | 9,657 | 0.325 | 1.737 | 2.232 | 1.0×10<sup>−9</sup> | 1.4×10<sup>−8</sup> |
| (Gly)<sub>60</sub> | def2-QZVP | 423 | 19,197 | 0.657 | 4.037 | 4.728 | 2.1×10<sup>−9</sup> | 1.4×10<sup>−8</sup> |
| (Gly)<sub>100</sub> | def2-QZVP | 703 | 31,917 | 1.103 | 6.165 | out of memory | 3.5×10<sup>−9</sup> | 1.4×10<sup>−8</sup> |

GPU4PySCF: the faster of its two code paths. GauXC: the faster of runs on two servers; its def2-QZVP average covers the four systems that fit in memory. Timed in December 2026 with the current code, so the numbers differ from those in the paper.

</details>

<p align="center"><img src="docs/images/overview.png" width="100%" alt="Left: MakoXC reaches 14.9 to 15.2 TFLOPS on four systems, 76 to 78% of the A100’s peak, as fast as cuBLAS DGEMM on the same matrix shapes. Right: the time grows as N to the power 1.02 to 1.15 as four systems are made longer."></p>

### Skala

| One XC build, average speedup | def2-SVP | def2-TZVP |
|---|---|---|
| over Skala’s own GPU4PySCF integration | **1.8×** | **1.9×** |
| over GauXC | **3.7×** | **5.3×** |

The neural network itself takes 78–94% of MakoXC’s time, so little is left to gain outside it.

[How we measured, accuracy, and more numbers →](docs/benchmarks.md)

## Quick start

You need Linux, `nvcc` from CUDA 12, an NVIDIA GPU of the Ampere generation or newer, and a working [GPU4PySCF](https://github.com/pyscf/gpu4pyscf).

```bash
git clone https://github.com/haozhihan/MakoXC && cd MakoXC
CUDA_HOME=/usr/local/cuda pip install .
python examples/01_b3lyp.py
```

| | Supported |
|---|---|
| **Methods** | RKS, UKS, ROKS |
| **Functionals** | LDA, GGA, meta-GGA; the semilocal part of hybrid and range-separated functionals; Skala |
| **Basis sets** | spherical functions up to g; Cartesian functions fall back to GPU4PySCF |

Not supported: periodic systems, GKS, more than one GPU.

Next: [options and limits](docs/usage.md) · [use the engine without GPU4PySCF](examples/02_engine_only.py) · [run Skala](examples/03_skala.py)

## Citation

If you use MakoXC in your research, please cite the paper.

```bibtex
@inproceedings{han2026makoxc,
  author    = {Han, Haozhi and Ju, Fusong and Bai, Jing and Zhang, Ruge and
               Zhao, Xiang and Yuan, Liang and Zhang, Yunquan and Cao, Ting and
               Liu, Yunxin and Chen, Yifeng and Li, Kun},
  title     = {{MakoXC: Rearchitecting DFT Exchange--Correlation with
               Matrix-Aligned and Knowledge-Organized Sparsity}},
  booktitle = {SC26: International Conference for High Performance Computing,
               Networking, Storage and Analysis},
  year      = {2026},
  month     = nov,
  pages     = {2504--2520},
  doi       = {10.1109/SC51908.2026.00152},
  url       = {https://doi.ieeecomputersociety.org/10.1109/SC51908.2026.00152},
  publisher = {IEEE Computer Society},
  address   = {Los Alamitos, CA, USA}
}
```

## Acknowledgments

Part of this work was done at Microsoft Research and subsequently supported by PerfXLab Technologies.

## License

[Apache License 2.0](LICENSE). Redistributions must keep the attribution in [NOTICE](NOTICE).
