#pragma once
// Sparsity-Guided Activation (paper III-B). Runs once, before the SCF loop.
#include "mac.hpp"
namespace makoxc {
struct Batch { int row0, row1, mac0, mac1, rho0, rho1, vxc0, vxc1, pair0, pair1, quad0, quad1; };
struct ActivatedWorkload {
  MacIndex ao;                    // stage 1, value-based filtering
  PairIndex two;                  // only if paired
  bool paired = false;            // the potential kernels for two rows can be used
  TileMatrixIndex pair;           // stage 2, correspondence activation
  std::vector<Batch> batch;
  std::vector<int> rho_task, vxc_task; // (cell row, first MAC) pairs
  std::vector<int> pair_task;     // (pair of rows, MAC of the pair)
  std::vector<int> quad_task;     // the same with two MACs of the pair
  DArray<int> d_rho_task, d_vxc_task, d_pair_task, d_quad_task;
  int max_macs = 0;
  size_t ao_size = 0;             // doubles needed for the AO data of the largest batch (or of all, if cached)
  bool cached = false;            // every Grid-AO MAC fits on the device: evaluate once
};
// ncomp: stored components of phi; radial: store the radial parts instead of the gradient
struct SgaOptions { double eps_ao, eps_pair; bool sort_by_norm, grad; double buffer_bytes; int ncomp; bool radial; int vxc_width; };
void value_based_filtering(const Basis&, const GridCells&, const SgaOptions&, ActivatedWorkload&);
void correspondence_activation(const Basis&, const SgaOptions&, long npair, const int* host_pairs, ActivatedWorkload&);
void plan_batches(const GridCells&, const SgaOptions&, ActivatedWorkload&);
}
