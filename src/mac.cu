#include "mac_build.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
namespace makoxc {
// Recursive bisection into leaves holding exact multiples of `leaf` items.
static void bisect(const double* x, int* b, int* e, long leaf, int depth) {
  const long n = e - b;
  if (n <= leaf) return;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (int* p = b; p < e; p++)
    for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], x[3L * *p + d]); hi[d] = std::max(hi[d], x[3L * *p + d]); }
  int d = 0;
  for (int k = 1; k < 3; k++) if (hi[k] - lo[k] > hi[d] - lo[d]) d = k;
  int* m = b + ((n + leaf - 1) / leaf + 1) / 2 * leaf;
  std::nth_element(b, m, e, [&](int i, int j) { double u = x[3L * i + d], v = x[3L * j + d]; return u < v || (u == v && i < j); });
#pragma omp task if (depth < 10)
  bisect(x, b, m, leaf, depth + 1);
#pragma omp task if (depth < 10)
  bisect(x, m, e, leaf, depth + 1);
#pragma omp taskwait
}
static void order(const double* x, std::vector<int>& idx, long leaf) {
#pragma omp parallel
#pragma omp single
  bisect(x, idx.data(), idx.data() + idx.size(), leaf, 0);
}

void build_basis(const makoxc_system& s, Basis& B) {
  B.nsh = s.nshell; B.nao = s.nao;
  B.exps.assign(s.exps, s.exps + s.nprim_total);
  B.coeffs.assign(s.coeffs, s.coeffs + s.nprim_total);
  // radial types
  std::map<std::vector<double>, int> types;
  std::vector<int> ty(s.nshell);
  for (int i = 0; i < s.nshell; i++) {
    if (s.l[i] < 0 || s.l[i] > 4) throw std::runtime_error("MakoXC supports l <= 4");
    std::vector<double> key{double(s.l[i])};
    for (int p = 0; p < s.nprim[i]; p++) { key.push_back(s.exps[s.prim_offset[i] + p]); key.push_back(s.coeffs[s.prim_offset[i] + p]); }
    auto it = types.find(key);
    if (it == types.end()) {
      it = types.emplace(key, int(types.size())).first;
      const int l = s.l[i];
      const double A = l < 2 ? 1.0 : std::sqrt((2 * l + 1) / (4 * M_PI));
      std::vector<double> f(Basis::NENV);
      constexpr int SUB = 4; // sample inside each bin, then take the running maximum from outside
      for (int k = 0; k < Basis::NENV; k++) {
        double m = 0;
        for (int q = 0; q <= SUB; q++) {
          const double r = (k + double(q) / SUB) * Basis::DR;
          double R = 0, dR = 0;
          for (size_t p = 1; p < key.size(); p += 2) { double e = std::abs(key[p + 1]) * std::exp(-key[p] * r * r); R += e; dR += 2 * key[p] * e; }
          const double rl = std::pow(r, l);
          m = std::max({m, A * R * rl, A * (dR * rl * r + (l ? std::sqrt(l * (2.0 * l + 1)) * R * std::pow(r, l - 1) : 0.0))});
        }
        f[k] = m;
      }
      for (int k = Basis::NENV - 2; k >= 0; k--) f[k] = std::max(f[k], f[k + 1]);
      B.env.insert(B.env.end(), f.begin(), f.end());
    }
    ty[i] = it->second;
  }
  B.ntype = types.size();
  // centres
  std::map<std::array<double, 3>, int> cid;
  std::vector<double> cx; std::vector<std::vector<int>> csh;
  for (int i = 0; i < s.nshell; i++) {
    std::array<double, 3> c{s.center[3 * i], s.center[3 * i + 1], s.center[3 * i + 2]};
    auto r = cid.emplace(c, int(csh.size()));
    if (r.second) { cx.insert(cx.end(), c.begin(), c.end()); csh.emplace_back(); }
    csh[r.first->second].push_back(i);
  }
  std::vector<int> ord(csh.size()); std::iota(ord.begin(), ord.end(), 0);
  order(cx.data(), ord, 1);
  auto extent = [&](int i) { int k = 0; const double* f = &B.env[size_t(ty[i]) * Basis::NENV]; while (k < Basis::NENV && f[k] > 1e-10) k++; return k; };
  int ao = 0;
  B.at_ptr = {0};
  for (int c : ord) {
    auto v = csh[c];
    std::stable_sort(v.begin(), v.end(), [&](int a, int b) { return extent(a) < extent(b); });
    for (int i : v) {
      B.sh.push_back({s.center[3 * i], s.center[3 * i + 1], s.center[3 * i + 2], s.l[i], s.nprim[i], s.prim_offset[i], ao, -2 * s.exps[s.prim_offset[i]]});
      B.host_shell.push_back(i); B.type.push_back(ty[i]);
      for (int m = 0; m < 2 * s.l[i] + 1; m++, ao++) B.perm.push_back(s.ao_offset[i] + m);
    }
    B.at_ptr.push_back(B.sh.size());
  }
  if (ao != s.nao) throw std::runtime_error("AO count does not match the shells (spherical AOs required)");
  B.ntile = (B.nao + TILE - 1) / TILE + 1;
  B.d_sh.upload(B.sh); B.d_exps.upload(B.exps); B.d_coeffs.upload(B.coeffs); B.d_perm.upload(B.perm);
}

void build_cells(const makoxc_system& s, int rank, int nranks, bool keep_all, GridCells& g) {
  std::vector<int> idx; idx.reserve(s.ngrid);
  for (long i = 0; i < s.ngrid; i++) if (keep_all || std::abs(s.weights[i]) > 1e-16) idx.push_back(i);
  order(s.coords, idx, 2 * CELL_G); // rows 2r and 2r + 1 are the halves of one cell
#pragma omp parallel for schedule(dynamic, 64)
  for (long b = 0; b < (long)idx.size(); b += 2 * CELL_G) bisect(s.coords, idx.data() + b, idx.data() + std::min(b + 2 * CELL_G, (long)idx.size()), CELL_G, 99);
  if (nranks > 1) { // interleave blocks of 16 neighbouring cell rows over the ranks
    std::vector<int> mine; const long B = 16L * CELL_G;
    for (long b = 0; b * B < (long)idx.size(); b++)
      if (b % nranks == rank) mine.insert(mine.end(), idx.begin() + b * B, idx.begin() + std::min((b + 1) * B, (long)idx.size()));
    idx.swap(mine);
  }
  if (idx.empty()) throw std::runtime_error("no grid points");
  g.nused = idx.size(); g.nrow = (g.nused + CELL_G - 1) / CELL_G; g.npt = long(g.nrow) * CELL_G;
  g.xyz.resize(3 * g.npt); g.w.assign(g.npt, 0.0);
#pragma omp parallel for
  for (long i = 0; i < g.npt; i++) {
    const long p = idx[std::min(i, g.nused - 1)];
    for (int d = 0; d < 3; d++) g.xyz[d * g.npt + i] = s.coords[3 * p + d];
    if (i < g.nused) g.w[i] = s.weights[p];
  }
  g.d_xyz.upload(g.xyz); g.d_w.upload(g.w);
  g.nhost = s.ngrid;
  idx.resize(g.npt, -1); g.d_host.upload(idx);
}
} // namespace makoxc
