#pragma once
// Kernel-Fused Pipeline (paper III-C). Runs every SCF iteration on the activated workload.
#include "sga.hpp"
namespace makoxc {
struct FuncMix;
// Grid-AO MACs of one batch: v[comp][mac - mac0][32 AOs][128 points]
// (points run fastest, so every warp of eval_ao writes whole cache lines)
// Densities and potentials that need grad phi, but not as a GEMM operand, keep only phi. Their second factor is rebuilt per shell
// from phi = R(r) Y(x,y,z), grad phi = R' (x,y,z) Y + R grad Y with R' = (dR/dr) / r: q[column - rad0][128 points] holds
// R (l > 0; an s function is its own R) and then R' (contracted shells; it is -2 a R otherwise). Null: gradients are in v.
struct AoBlock { double* v; long stride; int mac0; double* q; int rad0; };
void eval_ao(const Basis&, const GridCells&, const ActivatedWorkload&, const Batch&, bool grad, AoBlock);
// rho_c += factor * sum_ij phi_a(i) D_ij phi_c(j): fused GEMM + DOT, nothing written in between.
// mode 0: a = 0, c = 0, symmetry folded (LDA); 1: a = 0, c = 0..3 (GGA); 2: a = comp, c = comp, folded (tau)
void compute_rho(const ActivatedWorkload&, const Basis&, const GridCells&, const Batch&, AoBlock, const double* Dt, int nt, double dmax, double eps,
                 int mode, int comp, int width, double* rho, long ld);
// width: MAC columns handled together by one block (1 or 2). For the potential of a GGA, 2 means two neighbouring cell rows instead,
// and 3 two rows with two MAC columns.
// V_ij += phi_a(i) [w v phi](j), in tile storage; the caller adds the transpose afterwards.
void compute_vxc(const ActivatedWorkload&, const Basis&, const GridCells&, const Batch&, AoBlock, const double* wv, long ld, int nt, double eps, int mode,
                 int comp, int width, double* Vt);
void eval_functional(const FuncMix&, const GridCells&, const Batch&, int nvar, const double* rho, double* v, long ld, double* acc);
void gather_density(const double* D, const Basis&, const TileMatrixIndex&, double* Dt);
void scatter_potential(const double* Vt, const Basis&, const TileMatrixIndex&, double* V);
double abs_max(const double* x, size_t n);
}
