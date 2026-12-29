#pragma once
// Matrix-Aligned Cells (paper III-A).
//
// A cell row is 128 neighbouring grid points. The AOs that are significant there are packed
// next to each other and cut into 128 x 32 dense MACs, so the irregular Grid-AO sparsity
// disappears before the arithmetic starts. The density and potential matrices use 32 x 32
// MACs in a locality-preserving AO order.
#include "common.hpp"
namespace makoxc {
struct ShellD { double x, y, z; int l, nprim, prim, ao; double m2a; }; // ao: first AO in cell order; m2a: -2 x exponent of an uncontracted shell

struct Basis {
  int nsh = 0, nao = 0, ntile = 0;     // ntile includes one extra all-zero padding tile
  std::vector<ShellD> sh;              // cell order: atoms along a space partition, tight shells first
  std::vector<int> host_shell;         // cell order -> host shell
  std::vector<int> perm;               // cell-order AO -> host AO
  std::vector<double> exps, coeffs;
  std::vector<int> at_ptr;             // centre -> shell range
  std::vector<int> type;               // radial type of each shell
  int ntype = 0;
  std::vector<double> env;             // [ntype][NENV] monotone envelope of max(|phi|,|grad phi|)
  static constexpr int NENV = 640;
  static constexpr double DR = 0.0625;
  DArray<ShellD> d_sh; DArray<double> d_exps, d_coeffs; DArray<int> d_perm;
  double envelope(int t, double r) const { int i = int(r / DR); return i >= NENV ? 0.0 : env[size_t(t) * NENV + i]; }
};

struct GridCells {
  long npt = 0;                        // padded to a multiple of CELL_G
  long nused = 0;
  int nrow = 0;
  long nhost = 0;                      // points of the host grid
  std::vector<double> xyz, w;          // [3][npt], [npt]
  DArray<double> d_xyz, d_w;
  DArray<int> d_host;                  // cell order -> host point, -1 for padding
};

struct MacIndex { // MAC-based sparse storage format of the Grid-AO matrix (paper Fig. 2)
  std::vector<int> row_ptr;            // [nrow+1] MACs per cell row
  std::vector<int> col_index;          // [nmac][32] AO ids (cell order) of each MAC column
  std::vector<double> norm0, norm1;    // normcache: phi only / phi and gradient
  std::vector<unsigned char> is_dense;
  std::vector<int> nao, sh_ptr, sh, sh_off;
  std::vector<int> mac_sh;             // [nmac] first entry of sh that reaches into the MAC
  std::vector<int> rad;                // [size of sh + 1] radial columns of each entry, see AoBlock
  DArray<int> d_row_ptr, d_col, d_nao, d_sh_ptr, d_sh, d_sh_off, d_mac_sh, d_rad;
  DArray<double> d_norm0, d_norm1;
};

constexpr int QUAD_MAX = 256; // most MACs of a pair of rows that the widest potential kernel takes
struct PairIndex { // MACs of the potential over two cell rows 2p, 2p + 1: the AOs of either row, cut into 32s; phi stays where the rows keep it
  std::vector<int> ptr;                // [npair+1] MACs per pair
  int most = 0;                        // MACs of the longest pair
  std::vector<double> norm[2];         // [nmac] norm of phi in the row
  std::vector<int> sh_ptr, sh_off, ent[2], mac_sh; // shells of a pair: first column, entry in MacIndex::sh of either row or -1; first shell of a MAC
  DArray<int> d_ptr, d_sh_ptr, d_sh_off, d_ent[2], d_mac_sh;
  DArray<int> d_col;                   // [nmac][32] AO ids
  DArray<int> d_phi[2];                // [nmac][32] column of the AO in the row, -1 if it is not significant there
  DArray<double> d_norm[2];
};

struct TileMatrixIndex { // activated MACs of the density / potential matrix
  int nslot = 1;                       // slot 0: inactive (reads as zero, writes are discarded)
  long nactive = 0;
  bool dense = false;                  // most tiles are active: the density matrix is one square array [ntile 32][ntile 32], nothing to look up
  std::vector<int> slot;               // [ntile][ntile]
  size_t density_size() const { return (dense ? slot.size() : size_t(nslot)) * TILE * TILE; } // doubles
  DArray<int> d_slot;
};

} // namespace makoxc
