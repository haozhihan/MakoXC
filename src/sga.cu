#include "sga.hpp"
#include "ao_eval.cuh"
#include <algorithm>
#include <cmath>
#include <numeric>
namespace makoxc {
// max over the cell row of |phi|_shell and of |(phi, grad phi)|_shell
template<int L, bool GRAD>
__device__ void shell_max(const ShellD& s, const double* ex, const double* cf, double x, double y, double z, double& a, double& b) {
  double v[2 * L + 1][4];
  eval_shell<L, GRAD>(s, ex, cf, x - s.x, y - s.y, z - s.z, v);
  double s0 = 0, s1 = 0;
  for (int m = 0; m < 2 * L + 1; m++) {
    s0 += v[m][0] * v[m][0];
    if constexpr (GRAD) s1 = max(s1, max(max(fabs(v[m][1]), fabs(v[m][2])), fabs(v[m][3])));
  }
  a = sqrt(s0); b = max(a, s1);
}
template<bool GRAD>
__global__ void filter_kernel(const ShellD* sh, const double* ex, const double* cf, const double* xyz, long npt,
                              const int* row, const int* cand, int n, double* n0, double* n1) {
  // one warp per (cell row, shell) candidate, 4 passes of 32 points
  const int it = blockIdx.x * 8 + threadIdx.x / 32, t = threadIdx.x % 32;
  if (it >= n) return;
  const ShellD s = sh[cand[it]];
  double ma = 0, mb = 0;
  for (int q = 0; q < CELL_G / 32; q++) {
    const long p = long(row[it]) * CELL_G + q * 32 + t;
    const double x = xyz[p], y = xyz[npt + p], z = xyz[2 * npt + p];
    double a = 0, b = 0;
    switch (s.l) {
    case 0: shell_max<0, GRAD>(s, ex, cf, x, y, z, a, b); break;
    case 1: shell_max<1, GRAD>(s, ex, cf, x, y, z, a, b); break;
    case 2: shell_max<2, GRAD>(s, ex, cf, x, y, z, a, b); break;
    case 3: shell_max<3, GRAD>(s, ex, cf, x, y, z, a, b); break;
    case 4: shell_max<4, GRAD>(s, ex, cf, x, y, z, a, b); break;
    }
    ma = max(ma, a); mb = max(mb, b);
  }
  for (int d = 16; d; d >>= 1) { ma = max(ma, __shfl_xor_sync(~0u, ma, d)); mb = max(mb, __shfl_xor_sync(~0u, mb, d)); }
  if (t == 0) { n0[it] = ma; n1[it] = mb; }
}

// AO ids and phi columns of a pair of rows (see PairIndex) from its shells
__global__ void columns_kernel(const ShellD* sh, const int* msh, const int* moff, const int* ptr, const int* sh_ptr, const int* off, const int* ea, const int* eb, int pad,
                               int* col, int* pa, int* pb) {
  const int p = blockIdx.x, q0 = sh_ptr[p], q1 = sh_ptr[p + 1];
  const long c0 = long(ptr[p]) * CELL_K, c1 = long(ptr[p + 1]) * CELL_K;
  for (int q = q0 + threadIdx.x; q < q1; q += blockDim.x) {
    const int a = ea[q], b = eb[q];
    const ShellD& s = sh[msh[a >= 0 ? a : b]];
    const long c = c0 + off[q];
    for (int m = 0; m < 2 * s.l + 1; m++) { col[c + m] = s.ao + m; pa[c + m] = a < 0 ? -1 : moff[a] + m; pb[c + m] = b < 0 ? -1 : moff[b] + m; }
    if (q == q1 - 1) for (long e = c + 2 * s.l + 1; e < c1; e++) { col[e] = pad; pa[e] = pb[e] = -1; }
  }
}

void value_based_filtering(const Basis& B, const GridCells& g, const SgaOptions& o, ActivatedWorkload& w) {
  MacIndex& M = w.ao;
  const int nat = B.at_ptr.size() - 1;
  std::vector<double> atr(nat, 0.0), shr(B.nsh); // extents
  for (int s = 0; s < B.nsh; s++) { int k = 0; while (k < Basis::NENV && B.envelope(B.type[s], k * Basis::DR) > o.eps_ao) k++; shr[s] = k * Basis::DR; }
  for (int a = 0; a < nat; a++) for (int s = B.at_ptr[a]; s < B.at_ptr[a + 1]; s++) atr[a] = std::max(atr[a], shr[s]);
  M.row_ptr.assign(g.nrow + 1, 0); M.nao.assign(g.nrow, 0); M.sh_ptr.assign(g.nrow + 1, 0);
  M.sh.clear(); M.sh_off.clear(); M.mac_sh.clear(); M.col_index.clear(); M.norm0.clear(); M.norm1.clear(); M.is_dense.clear();
  PairIndex& U = w.two;
  U.ptr.assign(1, 0); U.sh_ptr.assign(1, 0); U.sh_off.clear(); U.mac_sh.clear();
  for (int h = 0; h < 2; h++) { U.norm[h].clear(); U.ent[h].clear(); }
  const int CH = 16384; // cell rows per filtering pass, even
  struct RowOut { std::vector<int> sh, off, col, first; std::vector<double> n0, n1, k0, k1; std::vector<unsigned char> dense; int nao; };
  struct PairOut { std::vector<int> off, ent[2], first; std::vector<double> n[2]; };
  DArray<int> drow, dcand; DArray<double> d0, d1;
  // Two rows at once pay off with many AOs per row; the tables cost set-up time, so with few they are not built. -1: the first rows decide.
  int pairs = !o.radial || o.vxc_width == 1 ? 0 : o.vxc_width ? 1 : -1;
  for (int r0 = 0; r0 < g.nrow; r0 += CH) {
    const int nr = std::min(CH, g.nrow - r0);
    std::vector<std::vector<int>> cand(nr);
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < nr; i++) {
      const long p0 = long(r0 + i) * CELL_G;
      double lo[3], hi[3];
      for (int d = 0; d < 3; d++) {
        lo[d] = 1e300; hi[d] = -1e300;
        for (int p = 0; p < CELL_G; p++) { double v = g.xyz[d * g.npt + p0 + p]; lo[d] = std::min(lo[d], v); hi[d] = std::max(hi[d], v); }
      }
      for (int a = 0; a < nat; a++) {
        const ShellD& c = B.sh[B.at_ptr[a]];
        const double x[3] = {c.x, c.y, c.z};
        double d2 = 0; // distance to the bounding box
        for (int d = 0; d < 3; d++) { double t = std::max({lo[d] - x[d], x[d] - hi[d], 0.0}); d2 += t * t; }
        const double dist = std::sqrt(d2);
        if (dist > atr[a]) continue;
        for (int s = B.at_ptr[a]; s < B.at_ptr[a + 1]; s++) if (dist <= shr[s]) cand[i].push_back(s);
      }
    }
    std::vector<long> off(nr + 1, 0);
    for (int i = 0; i < nr; i++) off[i + 1] = off[i] + cand[i].size();
    const int n = off[nr];
    if (!n) { for (int i = 0; i < nr; i++) { M.row_ptr[r0 + i + 1] = M.row_ptr[r0 + i]; M.sh_ptr[r0 + i + 1] = M.sh_ptr[r0 + i]; if (pairs && i % 2 == 0) { U.ptr.push_back(U.ptr.back()); U.sh_ptr.push_back(U.sh_ptr.back()); } } continue; }
    std::vector<int> hr(n), hc(n);
#pragma omp parallel for
    for (int i = 0; i < nr; i++) for (size_t k = 0; k < cand[i].size(); k++) { hr[off[i] + k] = r0 + i; hc[off[i] + k] = cand[i][k]; }
    drow.upload(hr); dcand.upload(hc); d0.alloc(n); d1.alloc(n);
    auto k = o.grad ? filter_kernel<true> : filter_kernel<false>;
    k<<<(n + 7) / 8, 256>>>(B.d_sh.get(), B.d_exps.get(), B.d_coeffs.get(), g.d_xyz.get(), g.npt, drow.get(), dcand.get(), n, d0.get(), d1.get());
    CU(cudaGetLastError());
    const auto h0 = d0.download(), h1 = d1.download();
    std::vector<RowOut> out(nr);
    // Which shells share a MAC is settled by the norms; inside each MAC order them by AO id, so that D and V are touched in runs.
    auto group = [&](auto& k, auto shell) {
      auto width = [&](int q) { return 2 * B.sh[shell(q)].l + 1; };
      for (size_t a = 0, o0 = 0; a < k.size();) { // shell a starts at AO o0
        const size_t end = (o0 / CELL_K + 1) * CELL_K; size_t b = a, o1 = o0;
        while (b < k.size() && o1 + width(k[b]) <= end) o1 += width(k[b++]);
        std::sort(k.begin() + a, k.begin() + b, [&](int x, int y) { return B.sh[shell(x)].ao < B.sh[shell(y)].ao; });
        if (b < k.size() && o1 < end) o1 += width(k[b++]); // straddles two MACs: stays where it is
        a = b; o0 = o1;
      }
    };
#pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < nr; i++) {
      std::vector<int> k;
      for (long q = off[i]; q < off[i + 1]; q++) if (h1[q] > o.eps_ao) k.push_back(q);
      if (o.sort_by_norm) std::stable_sort(k.begin(), k.end(), [&](int a, int b) { return h1[a] > h1[b]; });
      RowOut& R = out[i];
      int ao = 0;
      group(k, [&](int q) { return hc[q]; });
      for (int q : k) {
        const ShellD& s = B.sh[hc[q]];
        R.sh.push_back(hc[q]); R.off.push_back(ao); R.k0.push_back(h0[q]); R.k1.push_back(h1[q]);
        const int nf = 2 * s.l + 1;
        for (int m = 0; m < nf; m++, ao++) {
          if (ao % CELL_K == 0) { R.n0.push_back(0); R.n1.push_back(0); R.first.push_back(R.sh.size() - 1); }
          R.col.push_back(s.ao + m);
          R.n0.back() += h0[q] * h0[q] / nf; R.n1.back() += h1[q] * h1[q] / nf;
        }
      }
      R.nao = ao;
      for (size_t c = 0; c < R.n0.size(); c++) { R.n0[c] = std::sqrt(R.n0[c]); R.n1[c] = std::sqrt(R.n1[c]); R.dense.push_back(ao - int(c) * CELL_K >= 4); }
      R.col.resize(R.n0.size() * CELL_K, (B.ntile - 1) * TILE); // padding columns read the zero tile
    }
    if (pairs < 0) { double sum = 0; for (const RowOut& R : out) sum += R.nao; pairs = sum >= 230.0 * nr; }
    std::vector<PairOut> two(pairs ? (nr + 1) / 2 : 0);
#pragma omp parallel
    {
    struct Shell { double key; int sh, e[2]; };
    std::vector<Shell> v; std::vector<int> k, at(B.nsh, -1); // at: place in v of the shells of the first row
#pragma omp for schedule(dynamic, 64)
    for (int p = 0; p < (int)two.size(); p++) {
      PairOut& P = two[p];
      const RowOut &R0 = out[2 * p], *R1 = 2 * p + 1 < nr ? &out[2 * p + 1] : nullptr;
      v.clear();
      for (int e = 0; e < (int)R0.sh.size(); e++) { at[R0.sh[e]] = e; v.push_back({R0.k1[e], R0.sh[e], {e, -1}}); }
      if (R1) for (int e = 0; e < (int)R1->sh.size(); e++) {
        const int q = at[R1->sh[e]];
        if (q < 0) v.push_back({R1->k1[e], R1->sh[e], {-1, e}});
        else { v[q].e[1] = e; v[q].key = std::max(v[q].key, R1->k1[e]); }
      }
      for (int x : R0.sh) at[x] = -1;
      k.resize(v.size()); std::iota(k.begin(), k.end(), 0);
      if (o.sort_by_norm) std::sort(k.begin(), k.end(), [&](int a, int b) { return v[a].key > v[b].key || (v[a].key == v[b].key && v[a].sh < v[b].sh); });
      group(k, [&](int q) { return v[q].sh; });
      int ao = 0;
      for (int q : k) {
        const int nf = 2 * B.sh[v[q].sh].l + 1;
        P.off.push_back(ao);
        for (int h = 0; h < 2; h++) P.ent[h].push_back(v[q].e[h]); // relative to the row, for now
        for (int m = 0; m < nf; m++, ao++) {
          if (ao % CELL_K == 0) { for (auto& n : P.n) n.push_back(0); P.first.push_back(P.off.size() - 1); }
          for (int h = 0; h < 2; h++) if (v[q].e[h] >= 0) { const double x = (h ? *R1 : R0).k0[v[q].e[h]]; P.n[h].back() += x * x / nf; }
        }
      }
      for (auto& n : P.n) for (double& x : n) x = std::sqrt(x);
    }
    }
    for (int i = 0; i < nr; i++) {
      if (pairs && i % 2 == 0) {
        PairOut& P = two[i / 2];
        auto app = [](auto& a, auto& b) { a.insert(a.end(), b.begin(), b.end()); };
        const int e0[2] = {int(M.sh.size()), int(M.sh.size() + out[i].sh.size())};
        for (int f : P.first) U.mac_sh.push_back(int(U.sh_off.size()) + f);
        for (int h = 0; h < 2; h++) { for (int& e : P.ent[h]) if (e >= 0) e += e0[h]; app(U.ent[h], P.ent[h]); app(U.norm[h], P.n[h]); }
        app(U.sh_off, P.off);
        U.ptr.push_back(U.mac_sh.size()); U.sh_ptr.push_back(U.sh_off.size());
      }
      RowOut& R = out[i];
      auto app = [](auto& a, auto& b) { a.insert(a.end(), b.begin(), b.end()); };
      for (int f : R.first) M.mac_sh.push_back(int(M.sh.size()) + f);
      app(M.sh, R.sh); app(M.sh_off, R.off); app(M.col_index, R.col); app(M.norm0, R.n0); app(M.norm1, R.n1); app(M.is_dense, R.dense);
      M.nao[r0 + i] = R.nao; M.row_ptr[r0 + i + 1] = M.norm0.size(); M.sh_ptr[r0 + i + 1] = M.sh.size();
    }
  }
  M.rad.assign(M.sh.size() + 1, 0);
  for (size_t q = 0; q < M.sh.size(); q++) M.rad[q + 1] = M.rad[q] + (B.sh[M.sh[q]].l > 0) + (B.sh[M.sh[q]].nprim > 1);
  M.d_mac_sh.upload(M.mac_sh); M.d_rad.upload(M.rad);
  M.d_row_ptr.upload(M.row_ptr); M.d_col.upload(M.col_index); M.d_nao.upload(M.nao); M.d_sh_ptr.upload(M.sh_ptr);
  M.d_sh.upload(M.sh); M.d_sh_off.upload(M.sh_off); M.d_norm0.upload(M.norm0); M.d_norm1.upload(M.norm1);
  w.paired = pairs == 1;
  if (!w.paired) { U.ptr.assign(1, 0); U.sh_ptr.assign(1, 0); }
  U.most = 0;
  for (size_t p = 1; p < U.ptr.size(); p++) U.most = std::max(U.most, U.ptr[p] - U.ptr[p - 1]);
  U.d_ptr.upload(U.ptr); U.d_sh_ptr.upload(U.sh_ptr); U.d_sh_off.upload(U.sh_off); U.d_mac_sh.upload(U.mac_sh);
  const size_t nc = std::max<size_t>(1, U.mac_sh.size() * CELL_K);
  U.d_col.alloc(nc);
  for (int h = 0; h < 2; h++) { U.d_norm[h].upload(U.norm[h]); U.d_ent[h].upload(U.ent[h]); U.d_phi[h].alloc(nc); }
  if (const int np = U.ptr.size() - 1) {
    columns_kernel<<<np, 128>>>(B.d_sh.get(), M.d_sh.get(), M.d_sh_off.get(), U.d_ptr.get(), U.d_sh_ptr.get(), U.d_sh_off.get(), U.d_ent[0].get(), U.d_ent[1].get(),
                                (B.ntile - 1) * TILE, U.d_col.get(), U.d_phi[0].get(), U.d_phi[1].get());
    CU(cudaGetLastError());
  }
}

void correspondence_activation(const Basis& B, const SgaOptions& o, long np, const int* hp, ActivatedWorkload& w) {
  TileMatrixIndex& T = w.pair;
  const int nt = B.ntile;
  std::vector<unsigned char> act(size_t(nt) * nt, 0);
  auto mark = [&](int a, int b) { // Algorithm 1: shell pair -> MACs of D, both triangles
    const ShellD &s = B.sh[a], &t = B.sh[b];
    for (int i = s.ao / TILE; i <= (s.ao + 2 * s.l) / TILE; i++)
      for (int j = t.ao / TILE; j <= (t.ao + 2 * t.l) / TILE; j++) {
#pragma omp atomic write
        act[size_t(i) * nt + j] = 1;
#pragma omp atomic write
        act[size_t(j) * nt + i] = 1;
      }
  };
  if (hp) {
    std::vector<int> inv(B.nsh);
    for (int i = 0; i < B.nsh; i++) inv[B.host_shell[i]] = i;
    for (long k = 0; k < np; k++) {
      if (hp[2 * k] < 0 || hp[2 * k] >= B.nsh || hp[2 * k + 1] < 0 || hp[2 * k + 1] >= B.nsh) throw std::runtime_error("shell pair index out of range");
      mark(inv[hp[2 * k]], inv[hp[2 * k + 1]]);
    }
  } else {
    // |phi_a phi_b|(r) <= max_x E_a(x) E_b(R - x) with monotone envelopes E: no false negatives.
    // Tabulate, for every pair of radial types, the largest R that still reaches eps_pair.
    std::vector<double> rmax(size_t(B.ntype) * B.ntype);
#pragma omp parallel for schedule(dynamic) collapse(2)
    for (int a = 0; a < B.ntype; a++)
      for (int b = 0; b < B.ntype; b++) {
        int best = -1; const double *ea = &B.env[size_t(a) * Basis::NENV], *eb = &B.env[size_t(b) * Basis::NENV];
        int y = Basis::NENV - 1;
        for (int x = 0; x < Basis::NENV; x++) { // as x grows the admissible y shrinks
          while (y >= 0 && ea[x] * eb[y] <= o.eps_pair) y--;
          if (y < 0) break;
          best = std::max(best, x + y + 2);
        }
        rmax[size_t(a) * B.ntype + b] = best * Basis::DR;
      }
#pragma omp parallel for schedule(dynamic, 16)
    for (int a = 0; a < B.nsh; a++)
      for (int b = 0; b <= a; b++) {
        const double x = B.sh[a].x - B.sh[b].x, y = B.sh[a].y - B.sh[b].y, z = B.sh[a].z - B.sh[b].z, r = rmax[size_t(B.type[a]) * B.ntype + B.type[b]];
        if (x * x + y * y + z * z <= r * r) mark(a, b);
      }
  }
  T.slot.assign(size_t(nt) * nt, 0); T.nslot = 1;
  for (size_t i = 0; i < act.size(); i++) if (act[i]) T.slot[i] = T.nslot++;
  T.nactive = T.nslot - 1;
  T.dense = 2 * T.nactive >= long(nt - 1) * (nt - 1);
  if (T.nslot > (1 << 21) - 1) throw std::runtime_error("too many active density MACs for 32-bit offsets");
  T.d_slot.upload(T.slot);
}

void plan_batches(const GridCells& g, const SgaOptions& o, ActivatedWorkload& w) {
  const MacIndex& M = w.ao;
  auto size = [&](int r0, int r1) { // AO data of a range of cell rows, in doubles
    return size_t(M.row_ptr[r1] - M.row_ptr[r0]) * CELL_SIZE * o.ncomp + (o.radial ? size_t(M.rad[M.sh_ptr[r1]] - M.rad[M.sh_ptr[r0]]) * CELL_G : 0);
  };
  const size_t cap = std::max(1.0, o.buffer_bytes / sizeof(double));
  w.cached = size(0, g.nrow) <= cap;
  w.batch.clear(); w.rho_task.clear(); w.vxc_task.clear(); w.pair_task.clear(); w.quad_task.clear(); w.max_macs = 0; w.ao_size = w.cached ? size(0, g.nrow) : 0;
  for (int r = 0; r < g.nrow;) {
    Batch b; b.row0 = r; b.mac0 = M.row_ptr[r]; b.rho0 = w.rho_task.size() / 2; b.vxc0 = w.vxc_task.size() / 2; b.pair0 = w.pair_task.size() / 2; b.quad0 = w.quad_task.size() / 2;
    for (int e; r < g.nrow && (e = std::min(r + 2, g.nrow), r == b.row0 || (M.row_ptr[e] - b.mac0 <= 40000 && (w.cached || size(b.row0, e) <= cap))); r = e) {
      for (int q = r; q < e; q++) { // rows come in pairs
        for (int j = M.row_ptr[q]; j < M.row_ptr[q + 1]; j += 2) { w.rho_task.push_back(q); w.rho_task.push_back(j); }
        for (int j = M.row_ptr[q]; j < M.row_ptr[q + 1]; j++) { w.vxc_task.push_back(q); w.vxc_task.push_back(j); }
      }
      if (!w.paired) continue;
      for (int j = w.two.ptr[r / 2]; j < w.two.ptr[r / 2 + 1]; j++) { w.pair_task.push_back(r / 2); w.pair_task.push_back(j); }
      for (int j = w.two.ptr[r / 2]; j < w.two.ptr[r / 2 + 1]; j += 2) { w.quad_task.push_back(r / 2); w.quad_task.push_back(j); }
    }
    b.row1 = r; b.mac1 = M.row_ptr[r]; b.rho1 = w.rho_task.size() / 2; b.vxc1 = w.vxc_task.size() / 2; b.pair1 = w.pair_task.size() / 2; b.quad1 = w.quad_task.size() / 2;
    w.max_macs = std::max(w.max_macs, b.mac1 - b.mac0);
    if (!w.cached) w.ao_size = std::max(w.ao_size, size(b.row0, r));
    if (b.mac1 > b.mac0) w.batch.push_back(b);
  }
  w.d_rho_task.upload(w.rho_task); w.d_vxc_task.upload(w.vxc_task); w.d_pair_task.upload(w.pair_task); w.d_quad_task.upload(w.quad_task);
}
} // namespace makoxc
