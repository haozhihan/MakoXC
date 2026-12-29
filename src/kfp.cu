#include "kfp.hpp"
#include "ao_eval.cuh"
#include "functional.cuh"
namespace makoxc {
// ---- FP64 tensor core tile: C[8x8] += A[8x4] B[4x8] ---------------------------------------
// lane t holds A[t/4][t%4], B[t%4][t/4], C[t/4][2(t%4) + {0,1}]
__device__ __forceinline__ void mma884(double (&c)[2], double a, double b) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64.rn {%0,%1},{%2},{%3},{%0,%1};\n"
               : "+d"(c[0]), "+d"(c[1]) : "d"(a), "d"(b));
}

// A pointer that was kept in shared memory could point anywhere as far as the compiler knows; these loads say that it is global.
__device__ __forceinline__ double global(const double* p) { double v; asm("ld.global.f64 %0,[%1];" : "=d"(v) : "l"(p)); return v; }
__device__ __forceinline__ unsigned global_hi(const double* p) { unsigned v; asm("ld.global.u32 %0,[%1+4];" : "=r"(v) : "l"(p)); return v; }
// Bring a 32-byte sector into the L1 cache ahead of its use. The A100 ignores the prefetch instruction, so this is a real load of
// the upper half of a double; landed() must look at the value once, or the compiler drops the load.
__device__ __forceinline__ unsigned touch(const double* p) { return global_hi(p); }
__device__ __forceinline__ void landed(unsigned h) { if (h == 0x7ff8deadu) __trap(); } // a NaN that no AO value can be

// Shared memory delivers 128 bytes per cycle from 32 banks. A tensor-core fragment takes 64 bytes from each of four neighbouring
// rows; were all rows aligned alike, the four would hit the same banks and take four cycles instead of two. So every other row
// is stored with its 64-byte halves exchanged: column n of row r is at skew(r, n).
__device__ __forceinline__ int skew(int r, int n) { return n ^ ((r & 1) << 3); }

template<int N> struct Int { __device__ constexpr operator int() const { return N; } };

// ---- Grid-AO MACs ---------------------------------------------------------------------------
template<int L, bool GRAD>
__device__ void ao_shell(const ShellD& s, const double* ex, const double* cf, double x, double y, double z, double* base,
                         long stride, int off, int g) {
  double v[2 * L + 1][4];
  eval_shell<L, GRAD>(s, ex, cf, x - s.x, y - s.y, z - s.z, v);
#pragma unroll
  for (int m = 0; m < 2 * L + 1; m++) {
    const int c = off + m;
    double* p = base + long(c / CELL_K) * CELL_SIZE + (c % CELL_K) * CELL_G + g;
#pragma unroll
    for (int k = 0; k < (GRAD ? 4 : 1); k++) p[k * stride] = v[m][k];
  }
}
template<bool GRAD>
__global__ void ao_kernel(const ShellD* sh, const double* ex, const double* cf, const double* xyz, long npt, int row0,
                          const int* row_ptr, const int* nao, const int* sh_ptr, const int* shl, const int* shoff, AoBlock A) {
  const int r = row0 + blockIdx.x, g = threadIdx.x;
  const long p = long(r) * CELL_G + g;
  const double x = xyz[p], y = xyz[npt + p], z = xyz[2 * npt + p];
  double* base = A.v + long(row_ptr[r] - A.mac0) * CELL_SIZE;
  for (int q = sh_ptr[r]; q < sh_ptr[r + 1]; q++) {
    const ShellD s = sh[shl[q]];
    switch (s.l) {
    case 0: ao_shell<0, GRAD>(s, ex, cf, x, y, z, base, A.stride, shoff[q], g); break;
    case 1: ao_shell<1, GRAD>(s, ex, cf, x, y, z, base, A.stride, shoff[q], g); break;
    case 2: ao_shell<2, GRAD>(s, ex, cf, x, y, z, base, A.stride, shoff[q], g); break;
    case 3: ao_shell<3, GRAD>(s, ex, cf, x, y, z, base, A.stride, shoff[q], g); break;
    case 4: ao_shell<4, GRAD>(s, ex, cf, x, y, z, base, A.stride, shoff[q], g); break;
    }
  }
  for (int c = nao[r]; c < (row_ptr[r + 1] - row_ptr[r]) * CELL_K; c++)
    for (int k = 0; k < (GRAD ? 4 : 1); k++) base[k * A.stride + long(c / CELL_K) * CELL_SIZE + (c % CELL_K) * CELL_G + g] = 0;
}
// phi and the radial parts (see AoBlock)
__global__ void ao_radial_kernel(const ShellD* sh, const double* ex, const double* cf, const double* xyz, long npt, int row0,
                                 const int* row_ptr, const int* nao, const int* sh_ptr, const int* shl, const int* shoff, const int* rad, AoBlock A) {
  const int r = row0 + blockIdx.x, g = threadIdx.x;
  const long p = long(r) * CELL_G + g;
  const double x = xyz[p], y = xyz[npt + p], z = xyz[2 * npt + p];
  double* base = A.v + long(row_ptr[r] - A.mac0) * CELL_SIZE + g;
  auto put = [&](auto L, double X, double Y, double Z, double R, double* out) {
    double P[2 * L + 1][4];
    Ang<L>::template eval<false>(X, Y, Z, P);
#pragma unroll
    for (int m = 0; m < 2 * L + 1; m++) out[m * CELL_G] = R * P[m][0];
  };
  for (int q = sh_ptr[r]; q < sh_ptr[r + 1]; q++) {
    const ShellD s = sh[shl[q]];
    const double X = x - s.x, Y = y - s.y, Z = z - s.z;
    double R, dR, *u = A.q + long(rad[q] - A.rad0) * CELL_G + g, *out = base + long(shoff[q]) * CELL_G;
    eval_radial<true>(s, ex, cf, X * X + Y * Y + Z * Z, R, dR);
    if (s.l) { *u = R; u += CELL_G; }
    if (s.nprim > 1) *u = dR;
    switch (s.l) {
    case 0: put(Int<0>(), X, Y, Z, R, out); break;
    case 1: put(Int<1>(), X, Y, Z, R, out); break;
    case 2: put(Int<2>(), X, Y, Z, R, out); break;
    case 3: put(Int<3>(), X, Y, Z, R, out); break;
    case 4: put(Int<4>(), X, Y, Z, R, out); break;
    }
  }
  for (int c = nao[r]; c < (row_ptr[r + 1] - row_ptr[r]) * CELL_K; c++) base[long(c) * CELL_G] = 0;
}
void eval_ao(const Basis& B, const GridCells& g, const ActivatedWorkload& w, const Batch& b, bool grad, AoBlock A) {
  const MacIndex& M = w.ao;
  if (A.q) {
    ao_radial_kernel<<<b.row1 - b.row0, CELL_G>>>(B.d_sh.get(), B.d_exps.get(), B.d_coeffs.get(), g.d_xyz.get(), g.npt, b.row0, M.d_row_ptr.get(),
                                                  M.d_nao.get(), M.d_sh_ptr.get(), M.d_sh.get(), M.d_sh_off.get(), M.d_rad.get(), A);
    CU(cudaGetLastError());
    return;
  }
  auto k = grad ? ao_kernel<true> : ao_kernel<false>;
  k<<<b.row1 - b.row0, CELL_G>>>(B.d_sh.get(), B.d_exps.get(), B.d_coeffs.get(), g.d_xyz.get(), g.npt, b.row0, M.d_row_ptr.get(),
                                 M.d_nao.get(), M.d_sh_ptr.get(), M.d_sh.get(), M.d_sh_off.get(), A);
  CU(cudaGetLastError());
}

// ---- density: X = phi_a D (tensor cores), rho_c = X . phi_c (registers) ----------------------
struct CellD { const int *row_ptr, *col, *nao; const double *n0, *n1; };
struct RowShells { const int *row, *mac, *sh, *off, *rad; const ShellD* s; const double* xyz; long npt; };
struct ColShell { double x, y, z, m2a; const double *R, *dR; int l, col; }; // columns of R and R', first AO column of the shell in the block
// q-th shell entry of a cell row, then the shell itself if it reaches into columns [c0, c1); l = -1 if not. Two steps, so that a
// kernel can do something else while the first loads are under way.
struct ShellRef { int off, sh, rad; };
__device__ __forceinline__ ShellRef shell_ref(const RowShells& S, int row, int q) {
  return q < S.row[row + 1] ? ShellRef{S.off[q], S.sh[q], S.rad[q]} : ShellRef{1 << 30, 0, 0};
}
__device__ __forceinline__ ColShell col_shell(const RowShells& S, const AoBlock& A, int m0, const ShellRef& e, int c0, int c1) {
  ColShell c;
  c.l = -1;
  if (e.off < c1) {
    const ShellD s = S.s[e.sh];
    const double* r = A.q + long(e.rad - A.rad0) * CELL_G;
    c.x = s.x; c.y = s.y; c.z = s.z; c.m2a = s.m2a; c.l = s.l; c.col = e.off - c0;
    c.R = s.l ? r : A.v + long(m0 - A.mac0) * CELL_SIZE + long(e.off) * CELL_G;
    c.dR = s.nprim > 1 ? r + (s.l ? CELL_G : 0) : nullptr;
  }
  return c;
}
// f(shell, R, R') at point g for the shells of a MAC column, whose radial parts are requested P shells ahead
template<int P, class F> __device__ __forceinline__ void each_shell(const ColShell* cs, int g, F f) {
  double R[P], dR[P];
  auto load = [&](int q, int k) {
    if (q < CELL_K && cs[q].l >= 0) {
      R[k] = cs[q].R[g];
      if (cs[q].dR) dR[k] = cs[q].dR[g];
    }
  };
#pragma unroll
  for (int k = 0; k < P; k++) load(k, k);
  for (int s = 0;; s += P)
#pragma unroll
    for (int k = 0; k < P; k++) {
      const int q = s + k;
      if (q >= CELL_K || cs[q].l == -1) return; // -2: a shell of the other row only
      const double r = R[k], d = cs[q].dR ? dR[k] : cs[q].m2a * r;
      load(q + P, k);
      if (cs[q].l >= 0) f(cs[q], r, d);
    }
}
template<class F> __device__ __forceinline__ void by_l(int l, F f) {
  switch (l) {
  case 0: f(Int<0>()); break;
  case 1: f(Int<1>()); break;
  case 2: f(Int<2>()); break;
  case 3: f(Int<3>()); break;
  case 4: f(Int<4>()); break;
  }
}
static RowShells shells(const MacIndex& M, const Basis& B, const GridCells& g) {
  return {M.d_sh_ptr.get(), M.d_mac_sh.get(), M.d_sh.get(), M.d_sh_off.get(), M.d_rad.get(), B.d_sh.get(), g.d_xyz.get(), g.npt};
}
static CellD view(const MacIndex& M) { return {M.d_row_ptr.get(), M.d_col.get(), M.d_nao.get(), M.d_norm0.get(), M.d_norm1.get()}; }

// Of the 16 points of a warp, half h of X holds the points 2 * (lane / 4) + h, so that one 16-byte load of phi covers whole cache lines.
__device__ __forceinline__ int skew_x(int r, int n) { return n ^ (r & 1); } // rows of X in shared memory: every other double
// rho_c(p) += X(p,:) . phi_c(p,:), loads kept R steps ahead of their use
template<int NC, int NF, int NX, int R>
__device__ __forceinline__ void contract(const double (&X)[2][NF][2], const double* pc, long stride, double* out, long ld, int lane) {
  constexpr int Z = NC * 2 * NX;
  double a[R], b[R];
  auto load = [&](int z) {
    const double* p = pc + (z / (2 * NX)) * stride + ((z % NX) >> 2) * CELL_SIZE + (z / NX) % 2 + (z % 4) * 8 * CELL_G;
    a[z % R] = p[0]; b[z % R] = p[CELL_G];
  };
#pragma unroll
  for (int z = 0; z < R; z++) load(z);
  double s = 0;
#pragma unroll
  for (int z = 0; z < Z; z++) {
    const int c = z / (2 * NX), r = (z / NX) % 2, n = z % NX;
    s += X[r][n][0] * a[z % R] + X[r][n][1] * b[z % R];
    if (z + R < Z) load(z + R);
    if (n == NX - 1) {
      s += __shfl_xor_sync(~0u, s, 1);
      s += __shfl_xor_sync(~0u, s, 2);
      if (lane % 4 == 0) atomicAdd(out + c * ld + r + 2 * (lane / 4), (c ? 2.0 : 1.0) * s);
      s = 0;
    }
  }
}

// One block: one cell row (128 points) x J MAC columns (32 J AOs of phi_c).
// 8 warps, each owning 16 points x 32 J AOs of X in registers; only D passes through SRAM. Memory latency is hidden behind the
// multiplications: phi_a is requested two steps ahead, and the next D block travels through a pipeline (AO id -> tile slot ->
// value -> shared memory), one stage per multiplication step, into a second buffer.
// RAD: phi_c comes from the radial parts. X moves to SRAM, one MAC at a time, where 2 x 128 threads take one point and every
// second shell each.
extern __shared__ double sram[];
// fragment of the n-th group of 8 columns: skew(lane, 8 n + lane / 4), written so that only two addresses are needed for all n
__device__ __forceinline__ double column(const double* row, int lane, int n) {
  return (row + lane / 4 + ((lane ^ n) & 1) * 8)[(n >> 1) * 16];
}
template<int J, bool RAD> __host__ __device__ constexpr int rho_flags() { // bytes before the progress counters: two D blocks, or 32 columns of X; the shells
  return RAD ? CELL_G * CELL_K * 8 + J * CELL_K * int(sizeof(ColShell)) : 2 * CELL_K * J * CELL_K * 8;
}
template<int J, bool RAD> constexpr int rho_sram() { return rho_flags<J, RAD>() + 8 * int(sizeof(int)); }
// Progress of the 8 warps of a block. A warp announces what it has written or finished reading and waits only for what it needs next, so the
// warps may be several steps apart; a barrier would stop them all at one point. MAC number k of a block: 2k + 1 = the next D block has been
// written, 2k + 2 = this one is not read any more.
__device__ __forceinline__ void spin() {} // the CPU emulator changes threads here
__device__ __forceinline__ void announce(int* done, int warp, int lane, int k) {
  __threadfence_block();
  __syncwarp(); // the writes of all lanes come before the flag
  if (lane == 0) *(volatile int*)(done + warp) = k;
}
__device__ __forceinline__ void wait_for(const int* done, int lane, int k) {
  while (__any_sync(~0u, *(const volatile int*)(done + lane % 8) < k)) spin();
  __threadfence_block();
}
// DENSE: D is one square array in cell order (nt TILE rows), so that no tile has to be looked up.
template<int NC, bool FOLD, int J, bool RAD, bool DENSE>
__global__ __launch_bounds__(256, 2) void rho_kernel(CellD M, RowShells S, const int* task, AoBlock A, int ca, int cc, const double* D, const int* slot, int nt, double dmax,
                           double eps, double* rho, long ld) {
  constexpr int NF = 4 * J, AHEAD = 2; // 8-wide MMA columns; steps ahead at which phi_a is loaded
  constexpr int PUT = DENSE ? 2 : 3; // step at which the next D block starts to arrive in shared memory
  auto Ds = (double(*)[CELL_K][J * CELL_K])sram;
  auto Xs = (double(*)[CELL_G])sram; // takes the place of Ds
  auto cs = (ColShell(*)[CELL_K])(sram + CELL_K * CELL_G);
  auto done = (int*)(sram + rho_flags<J, RAD>() / 8);
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int row = task[2 * (blockIdx.x / (2 / J))], j0 = task[2 * (blockIdx.x / (2 / J)) + 1] + (J == 1 ? blockIdx.x % 2 : 0);
  const int m0 = M.row_ptr[row], m1 = M.row_ptr[row + 1], nao = M.nao[row];
  if (j0 >= m1) return;
  const bool two = J == 2 && j0 + 1 < m1;
  // Two chains of dependent loads advance together: the shells of phi_c and the first D block.
  const int jt = t / CELL_K;
  const bool owner = RAD && (jt == 0 || (jt == 1 && two));
  int aj[J], q = 0;
#pragma unroll
  for (int n = 0; n < J; n++) aj[n] = n == 0 || two ? M.col[(j0 + n) * CELL_K + lane] : (nt - 1) * TILE;
  if (owner) q = S.mac[j0 + jt] + lane;
  const double nj = (two ? max(M.n1[j0], M.n1[j0 + 1]) : M.n1[j0]) * dmax;
  const int iend = FOLD ? min(j0 + J, m1) : m1;
  auto next = [&](int i) { // normcache gating
    while (i < iend && (FOLD ? M.n1[i] : M.n0[i]) * nj < eps) i++;
    return i;
  };
  int i = next(m0);
  if (i >= iend) return;
  auto put = [&](int buf, int g, int n, int im, double d) {
    if constexpr (FOLD) d *= im < j0 + n ? 2.0 : (im == j0 + n ? 1.0 : 0.0); // block upper triangle, off-diagonal part doubled
    Ds[buf][g * 8 + warp][skew(warp, n * 32 + lane)] = d;
  };
  const double* base = A.v + ca * A.stride + (lane % 4) * CELL_G + warp * 16 + 2 * (lane / 4);
  const double* pa = base + long(i - A.mac0) * CELL_SIZE;
  auto phi = [&](double (&u)[2], const double* p) { const double2 d = *reinterpret_cast<const double2*>(p); u[0] = d.x; u[1] = d.y; };
  double nu[AHEAD][2]; // phi_a of the next steps
#pragma unroll
  for (int k = 0; k < AHEAD; k++) phi(nu[k], pa + k * 4 * CELL_G);
  { // first D block
    ShellRef e;
    int ai[4], sl[4][J];
    double d[4][J];
    if (owner) e = shell_ref(S, row, q);
#pragma unroll
    for (int g = 0; g < 4; g++) ai[g] = M.col[i * CELL_K + g * 8 + warp];
    if constexpr (!DENSE)
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int n = 0; n < J; n++) sl[g][n] = slot[(ai[g] >> 5) * nt + (aj[n] >> 5)];
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int n = 0; n < J; n++) d[g][n] = DENSE ? D[long(ai[g]) * (nt * TILE) + aj[n]] : D[long(sl[g][n]) * (TILE * TILE) + (ai[g] & 31) * TILE + (aj[n] & 31)];
    if (owner) cs[jt][lane] = col_shell(S, A, m0, e, (j0 - m0 + jt) * CELL_K, (j0 - m0 + jt + 1) * CELL_K);
#pragma unroll
    for (int g = 0; g < 4; g++)
#pragma unroll
      for (int n = 0; n < J; n++) put(0, g, n, i, d[g][n]);
  }
  double X[2][NF][2];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int n = 0; n < NF; n++) X[r][n][0] = X[r][n][1] = 0;
  if (lane == 0) done[warp] = 0;
  __syncthreads();
  int step = 0;
  for (;; step++) {
    const int buf = step & 1, i2 = next(i + 1);
    const bool more = i2 < iend;
    const double* pb = base + long(i2 - A.mac0) * CELL_SIZE;
    const int steps = (min(CELL_K, nao - (i - m0) * CELL_K) + 3) / 4; // 8 unless this is the last MAC of the row
    int ai = 0, of = 0, sl[J];
    double dd[J];
    if (step) wait_for(done, lane, 2 * step - 1); // all of this D block has been written
    for (int s = 0; s < steps; s++) {
      double u[2] = {nu[0][0], nu[0][1]};
#pragma unroll
      for (int k = 1; k < AHEAD; k++) { nu[k - 1][0] = nu[k][0]; nu[k - 1][1] = nu[k][1]; }
      const int ahead = s + AHEAD;
      if (more || ahead < steps) phi(nu[AHEAD - 1], ahead < 8 ? pa + ahead * 4 * CELL_G : pb + (ahead - 8) * 4 * CELL_G);
      if (more) {
        if (s == PUT) wait_for(done, lane, 2 * step); // nobody reads the previous D block any more
        if (s >= PUT && s < PUT + 4)
#pragma unroll
          for (int n = 0; n < J; n++) put(buf ^ 1, s - PUT, n, i2, dd[n]);
        if (s == PUT + 3) announce(done, warp, lane, 2 * step + 1);
        if constexpr (DENSE) {
          if (s >= PUT - 1 && s < PUT + 3)
#pragma unroll
            for (int n = 0; n < J; n++) dd[n] = (D + aj[n])[long(ai) * (nt * TILE)];
          if (s >= PUT - 2 && s < PUT + 2) ai = M.col[i2 * CELL_K + (s - PUT + 2) * 8 + warp];
        } else {
          if (s >= 2 && s < 6)
#pragma unroll
            for (int n = 0; n < J; n++) dd[n] = D[long(sl[n]) * (TILE * TILE) + of + (aj[n] & 31)];
          if (s >= 1 && s < 5) {
            of = (ai & 31) * TILE;
#pragma unroll
            for (int n = 0; n < J; n++) sl[n] = slot[(ai >> 5) * nt + (aj[n] >> 5)];
          }
          if (s < 4) ai = M.col[i2 * CELL_K + s * 8 + warp];
        }
      }
      auto multiply = [&](auto nf) {
#pragma unroll
        for (int n = 0; n < nf; n++) {
          const double b = column(Ds[buf][s * 4 + lane % 4], lane, n);
          mma884(X[0][n], u[0], b);
          mma884(X[1][n], u[1], b);
        }
      };
      if (J == 1 || two) multiply(Int<NF>());
      else multiply(Int<4>()); // there is no second MAC
    }
    if (!more) break;
    announce(done, warp, lane, 2 * step + 2);
    i = i2; pa = pb;
  }
  if constexpr (RAD) {
    const int g = t % CELL_G;
    const long p = long(row) * CELL_G + g;
    const double x = S.xyz[p], y = S.xyz[S.npt + p], z = S.xyz[2 * S.npt + p];
    double r[4] = {0, 0, 0, 0};
    auto transfer = [&](auto k) { // 32 columns of X to shared memory
      __syncthreads(); // the last D block or the previous 32 columns are still being read
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int n = 0; n < 4; n++)
#pragma unroll
          for (int e = 0; e < 2; e++) Xs[n * 8 + 2 * (lane % 4) + e][skew_x(lane, warp * 16 + h + 2 * (lane / 4))] = k ? X[h][NF - 4 + n][e] : X[h][n][e];
      __syncthreads();
    };
    auto part = [&](auto k) {
      unsigned hr[4], hd[4]; // the radial parts are brought to the L1 cache while X is on its way; a warp takes a whole column
#pragma unroll
      for (int m = 0; m < 4; m++) {
        const ColShell& c = cs[k][m * 8 + warp];
        hr[m] = hd[m] = 0;
        if (c.l >= 0) { hr[m] = touch(c.R + 4 * lane); if (c.dR) hd[m] = touch(c.dR + 4 * lane); }
      }
      transfer(k);
#pragma unroll
      for (int m = 0; m < 4; m++) { landed(hr[m]); landed(hd[m]); }
#pragma unroll 1
      for (int s = t / CELL_G; s < CELL_K && cs[k][s].l >= 0; s += 2) { // one copy of this code: unrolled, it is slower
        const ColShell c = cs[k][s];
        const double R = global(c.R + g), dR = c.dR ? global(c.dR + g) : c.m2a * R;
        by_l(c.l, [&](auto L) {
          double v[2 * L + 1]; // a shell may continue in the neighbouring MAC
#pragma unroll
          for (int m = 0; m < 2 * L + 1; m++) v[m] = unsigned(c.col + m) < CELL_K ? Xs[c.col + m][skew_x((c.col + m) >> 1, g)] : 0.0;
          dot_shell<L>(x - c.x, y - c.y, z - c.z, R, dR, v, r);
        });
      }
    };
    part(Int<0>());
    if constexpr (J == 2) if (two) part(Int<1>());
#pragma unroll
    for (int c = 0; c < 4; c++) atomicAdd(rho + c * ld + p, (c ? 2.0 : 1.0) * r[c]);
  } else {
    const double* pc = A.v + cc * A.stride + long(j0 - A.mac0) * CELL_SIZE + 2 * (lane % 4) * CELL_G + warp * 16 + 2 * (lane / 4);
    double* out = rho + long(row) * CELL_G + warp * 16;
    if (J == 1 || !two) contract<NC, NF, 4, 4>(X, pc, A.stride, out, ld, lane);
    else contract<NC, NF, 4 * J, 4>(X, pc, A.stride, out, ld, lane);
  }
}
template<int NC, bool FOLD, int J, bool RAD, class... T> static void launch_rho(bool dense, int n, T... a) {
  const auto k = dense ? rho_kernel<NC, FOLD, J, RAD, true> : rho_kernel<NC, FOLD, J, RAD, false>;
  constexpr int bytes = rho_sram<J, RAD>();
  CU(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  k<<<n * (2 / J), 256, bytes>>>(a...);
  CU(cudaGetLastError());
}
void compute_rho(const ActivatedWorkload& w, const Basis& B, const GridCells& G, const Batch& b, AoBlock A, const double* Dt, int nt, double dmax,
                 double eps, int mode, int comp, int width, double* rho, long ld) {
  const bool two = width == 2;
  auto run = [&](auto... a) {
    if (mode != 1) two ? launch_rho<1, true, 2, false>(a...) : launch_rho<1, true, 1, false>(a...);
    else if (A.q) two ? launch_rho<4, false, 2, true>(a...) : launch_rho<4, false, 1, true>(a...);
    else two ? launch_rho<4, false, 2, false>(a...) : launch_rho<4, false, 1, false>(a...);
  };
  run(w.pair.dense, b.rho1 - b.rho0, view(w.ao), shells(w.ao, B, G), (const int*)w.d_rho_task.get() + 2L * b.rho0, A, comp, comp, Dt, (const int*)w.pair.d_slot.get(), nt, dmax, eps, rho, ld);
}

// A tensor-core fragment leaves every lane with two neighbouring columns of C. Exchange them within four lanes, so that one atomic
// instruction of a warp covers whole 32-byte sectors: the A100 then adds 160 instead of 97 G doubles/s. Lane q gets columns q and 4 + q.
__device__ __forceinline__ void repack(double (&c)[2]) {
  const int lane = threadIdx.x % 32, q = lane % 4, s = lane - q + q / 2;
  const double a0 = __shfl_sync(~0u, c[0], s), b0 = __shfl_sync(~0u, c[1], s), a1 = __shfl_sync(~0u, c[0], s + 2), b1 = __shfl_sync(~0u, c[1], s + 2);
  c[0] = q & 1 ? b0 : a0; c[1] = q & 1 ? b1 : a1;
}

// ---- potential: V_ij += phi_i^T W_j, W_j = sum_c wv_c phi_c(j) formed on chip -----------------
// One block: one cell row x one MAC column j; I MACs i at a time. 4 warps, each owning 8 I AOs i x 32 AOs j.
template<int NC, bool FOLD, int I, bool RAD>
__global__ void vxc_kernel(CellD M, RowShells S, const int* task, AoBlock A, int ca, const double* wv, long ld, const int* slot, int nt, double eps, double* V) {
  __shared__ double Ws[CELL_K][CELL_G];
  // One column per row, so that writing 32 points of a column is one contiguous access; the rows are shifted against each other,
  // because a tensor-core fragment reads 4 points of 8 columns (see skew).
  auto W = [&](int g, int n) -> double& { return Ws[n][g ^ ((n & 3) << 2)]; };
  __shared__ double red[4];
  __shared__ int ja[CELL_K];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int row = task[2 * blockIdx.x], j = task[2 * blockIdx.x + 1];
  const int m0 = M.row_ptr[row], m1 = M.row_ptr[row + 1];
  if (t < CELL_K) ja[t] = M.col[j * CELL_K + t];
  double wmax = 0;
  if constexpr (RAD) {
    __shared__ ColShell cs[CELL_K];
    if (t < CELL_K) cs[t] = col_shell(S, A, m0, shell_ref(S, row, S.mac[j] + t), (j - m0) * CELL_K, (j - m0 + 1) * CELL_K);
    __syncthreads();
    const long p = long(row) * CELL_G + t;
    const double x = S.xyz[p], y = S.xyz[S.npt + p], z = S.xyz[2 * S.npt + p], u[4] = {wv[p], wv[ld + p], wv[2 * ld + p], wv[3 * ld + p]};
    for (int n = M.nao[row] - (j - m0) * CELL_K; n < CELL_K; n++) W(t, n) = 0; // padding columns
    each_shell<4>(cs, t, [&](const ColShell& c, double R, double dR) {
      by_l(c.l, [&](auto L) {
        double v[2 * L + 1];
        mul_shell<L>(x - c.x, y - c.y, z - c.z, R, dR, u, v);
#pragma unroll
        for (int m = 0; m < 2 * L + 1; m++)
          if (unsigned(c.col + m) < CELL_K) { W(t, c.col + m) = v[m]; wmax = max(wmax, fabs(v[m])); }
      });
    });
  } else
#pragma unroll 4
  for (int q = 0; q < CELL_K; q++) {
    const int g = (q % 4) * 32 + lane, n = (q / 4) * 4 + warp;
    const long p = long(row) * CELL_G + g;
    const double* a = A.v + ca * A.stride + long(j - A.mac0) * CELL_SIZE + n * CELL_G + g;
    double s = 0;
#pragma unroll
    for (int c = 0; c < NC; c++) s += wv[c * ld + p] * a[c * A.stride];
    W(g, n) = s;
    wmax = max(wmax, fabs(s));
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) wmax = max(wmax, __shfl_xor_sync(~0u, wmax, d));
  if (lane == 0) red[warp] = wmax;
  __syncthreads();
  wmax = max(max(red[0], red[1]), max(red[2], red[3])) * CELL_K;
  auto next = [&](int i) { // normcache gating on the larger of the I MACs
    for (; i < m1; i += I) {
      double ni = FOLD ? M.n1[i] : M.n0[i];
      if (I == 2 && i + 1 < m1) ni = max(ni, FOLD ? M.n1[i + 1] : M.n0[i + 1]);
      if (ni * wmax >= eps) break;
    }
    return i;
  };
  double un[4][I]; // four k-steps ahead of the multiplication
  auto fetch = [&](int i, int k) {
    const double* pa = A.v + ca * A.stride + long(i - A.mac0) * CELL_SIZE + (warp * 8 + lane / 4) * CELL_G + lane % 4 + k;
    const bool two = I == 2 && i + 1 < m1;
#pragma unroll
    for (int h = 0; h < 4; h++) {
      un[h][0] = pa[4 * h];
      if constexpr (I == 2) un[h][1] = two ? pa[CELL_SIZE + 4 * h] : 0.0;
    }
  };
  int i = next(FOLD ? j : m0);
  if (i < m1) fetch(i, 0);
  while (i < m1) {
    const bool two = I == 2 && i + 1 < m1;
    int to[I][4][2]; // targets in V, looked up while the MMAs run
#pragma unroll
    for (int m = 0; m < I; m++) {
      const int ai = (m && !two) ? (nt - 1) * TILE : M.col[(i + m) * CELL_K + warp * 8 + lane / 4];
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int aj = ja[n * 8 + 4 * e + lane % 4]; // after repacking
          to[m][n][e] = slot[(ai >> 5) * nt + (aj >> 5)] * (TILE * TILE) + (ai & 31) * TILE + (aj & 31);
        }
    }
    const int i2 = next(i + I);
    double C[I][4][2] = {};
    for (int k = 0; k < CELL_G; k += 16) {
      double u[4][I];
#pragma unroll
      for (int h = 0; h < 4; h++)
#pragma unroll
        for (int m = 0; m < I; m++) u[h][m] = un[h][m];
      if (k + 16 < CELL_G) fetch(i, k + 16);
      else if (i2 < m1) fetch(i2, 0);
#pragma unroll
      for (int h = 0; h < 4; h++)
#pragma unroll
        for (int n = 0; n < 4; n++) {
          const double b = W(k + 4 * h + lane % 4, n * 8 + lane / 4);
#pragma unroll
          for (int m = 0; m < I; m++) mma884(C[m][n], u[h][m], b);
        }
    }
#pragma unroll
    for (int m = 0; m < I; m++) {
      const double f = FOLD && i + m != j ? 2.0 : 1.0; // folded blocks stand for (i,j) and (j,i)
#pragma unroll
      for (int n = 0; n < 4; n++) repack(C[m][n]);
#pragma unroll
      for (int n = 0; n < 4; n++)
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (to[m][n][e] >= TILE * TILE) atomicAdd(V + to[m][n][e], f * C[m][n][e]);
    }
    i = i2;
  }
}
// The same for two neighbouring cell rows at once: both are multiplied, then written once. The MACs are those of a PairIndex, whose columns
// point to phi of either row, so each row keeps its own best order for the density. Each row is gated on its own.
struct PairD { const int *ptr, *col, *phi[2], *sh_ptr, *off, *ent[2], *mac; const double* n[2]; int nrow; };
__global__ __launch_bounds__(256, 2) void vxc_pair_kernel(CellD M, PairD U, RowShells S, const int* task, AoBlock A, const double* wv, long ld, const int* slot, int nt, double eps, double* V) {
  auto Ws = (double(*)[CELL_K][CELL_G])sram;
  auto W = [&](int h, int g, int n) -> double& { return Ws[h][n][g ^ ((n & 3) << 2)]; };
  __shared__ double red[8];
  __shared__ int ja[CELL_K];
  __shared__ ColShell cs[2][CELL_K];
  const int t = threadIdx.x, lane = t % 32, wid = t / 32, team = wid / 4, warp = wid % 4;
  const int pair = task[2 * blockIdx.x], j = task[2 * blockIdx.x + 1], row = 2 * pair, m0 = U.ptr[pair], m1 = U.ptr[pair + 1];
  const int ra = M.row_ptr[row], rb = M.row_ptr[row + 1]; // MACs of phi in the two rows
  if (t < CELL_K) ja[t] = U.col[j * CELL_K + t];
  if (t < 2 * CELL_K) {
    const int h = t / CELL_K, q = U.mac[j] + lane, c0 = (j - m0) * CELL_K;
    ColShell c;
    c.l = -1;
    if (q < U.sh_ptr[pair + 1] && U.off[q] < c0 + CELL_K) {
      const int e = h ? U.ent[1][q] : U.ent[0][q];
      c.l = -2;
      if (e >= 0) c = col_shell(S, A, h ? rb : ra, ShellRef{S.off[e], S.sh[e], S.rad[e]}, 0, 1 << 30);
      c.col = U.off[q] - c0;
    }
    cs[h][lane] = c;
  }
  __syncthreads();
  double wmax = 0;
  const int h = t / CELL_G, g = t % CELL_G; // this thread: point g of row + h
#pragma unroll
  for (int n = 0; n < CELL_K; n++) W(h, g, n) = 0; // padding, and AOs of the other row only
  if (row + h < U.nrow) {
    const long p = long(row + h) * CELL_G + g;
    const double x = S.xyz[p], y = S.xyz[S.npt + p], z = S.xyz[2 * S.npt + p], u[4] = {wv[p], wv[ld + p], wv[2 * ld + p], wv[3 * ld + p]};
    each_shell<4>(cs[h], g, [&](const ColShell& c, double R, double dR) {
      by_l(c.l, [&](auto L) {
        double v[2 * L + 1];
        mul_shell<L>(x - c.x, y - c.y, z - c.z, R, dR, u, v);
#pragma unroll
        for (int m = 0; m < 2 * L + 1; m++)
          if (unsigned(c.col + m) < CELL_K) { W(h, g, c.col + m) = v[m]; wmax = max(wmax, fabs(v[m])); }
      });
    });
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) wmax = max(wmax, __shfl_xor_sync(~0u, wmax, d));
  if (lane == 0) red[wid] = wmax;
  __syncthreads();
  const double w0 = max(max(red[0], red[1]), max(red[2], red[3])) * CELL_K, w1 = max(max(red[4], red[5]), max(red[6], red[7])) * CELL_K;
  int todo = 0; // which rows take part in the step: bit h
  auto next = [&](int i) {
    for (; i < m1; i += 2) if ((todo = (U.n[0][i] * w0 >= eps ? 1 : 0) | (U.n[1][i] * w1 >= eps ? 2 : 0))) break;
    return i;
  };
  int ca = 0, cb = 0; // this thread's column of phi in either row, for the step that is fetched
  auto columns = [&](int i) { const int q = i * CELL_K + warp * 8 + lane / 4; ca = U.phi[0][q]; cb = U.phi[1][q]; };
  double un[4];
  auto fetch = [&](int h, int c, int k) {
    const double* pa = A.v + long((h ? rb : ra) - A.mac0) * CELL_SIZE + long(c) * CELL_G + lane % 4 + k;
#pragma unroll
    for (int e = 0; e < 4; e++) un[e] = c < 0 ? 0.0 : pa[4 * e];
  };
  auto first = [&] { if (todo & 1) fetch(0, ca, 0); else fetch(1, cb, 0); };
  int i = next(m0 + team);
  if (i < m1) { columns(i); first(); }
  while (i < m1) {
    const int now = todo, a = ca, b = cb, i2 = next(i + 2), ai = U.col[i * CELL_K + warp * 8 + lane / 4];
    if (i2 < m1) columns(i2);
    int to[4][2];
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int aj = ja[n * 8 + 4 * e + lane % 4];
        to[n][e] = slot[(ai >> 5) * nt + (aj >> 5)] * (TILE * TILE) + (ai & 31) * TILE + (aj & 31);
      }
    double C[4][2] = {};
    for (int h = now & 1 ? 0 : 1; h < (now & 2 ? 2 : 1); h++)
      for (int k = 0; k < CELL_G; k += 16) {
        const double u[4] = {un[0], un[1], un[2], un[3]};
        if (k + 16 < CELL_G) fetch(h, h ? b : a, k + 16);
        else if (h == 0 && (now & 2)) fetch(1, b, 0);
        else if (i2 < m1) first();
#pragma unroll
        for (int e = 0; e < 4; e++)
#pragma unroll
          for (int n = 0; n < 4; n++) mma884(C[n], u[e], W(h, k + 4 * e + lane % 4, n * 8 + lane / 4));
      }
#pragma unroll
    for (int n = 0; n < 4; n++) repack(C[n]);
#pragma unroll
    for (int n = 0; n < 4; n++)
#pragma unroll
      for (int e = 0; e < 2; e++)
        if (to[n][e] >= TILE * TILE) atomicAdd(V + to[n][e], C[n][e]);
    i = i2;
  }
}
// Two cell rows and two MAC columns j (64 AOs) at once: phi_i serves twice as many multiplications per load, and still one write per pair of rows.
// The block fills an SM: 4 teams of 4 warps. The MACs i that pass the gate are listed first, so that the teams can share them evenly; the last one or
// two are split over the teams by row and by points.
__global__ __launch_bounds__(512, 1) void vxc_quad_kernel(CellD M, PairD U, RowShells S, const int* task, AoBlock A, const double* wv, long ld, const int* slot, int nt, double eps, double* V) {
  auto Ws = (double(*)[2 * CELL_K][CELL_G])sram;
  auto W = [&](int h, int g, int n) -> double& { return Ws[h][n][g ^ ((n & 3) << 2)]; };
  __shared__ double red[16];
  __shared__ int ja[2 * CELL_K], act[QUAD_MAX], count;
  __shared__ ColShell cs[4][CELL_K]; // [2 * MAC + row]
  const int t = threadIdx.x, lane = t % 32, wid = t / 32, team = wid / 4, warp = wid % 4;
  const int pair = task[2 * blockIdx.x], j = task[2 * blockIdx.x + 1], row = 2 * pair, m0 = U.ptr[pair], m1 = U.ptr[pair + 1];
  const int ra = M.row_ptr[row], rb = M.row_ptr[row + 1];
  const bool two = j + 1 < m1;
  if (t < 2 * CELL_K) ja[t] = t < CELL_K || two ? U.col[j * CELL_K + t] : 0;
  if (t < 4 * CELL_K) {
    const int h = (t / CELL_K) & 1, c = t / (2 * CELL_K);
    ColShell x;
    x.l = -1;
    if (c == 0 || two) {
      const int q = U.mac[j + c] + lane, c0 = (j + c - m0) * CELL_K;
      if (q < U.sh_ptr[pair + 1] && U.off[q] < c0 + CELL_K) {
        const int e = h ? U.ent[1][q] : U.ent[0][q];
        x.l = -2;
        if (e >= 0) x = col_shell(S, A, h ? rb : ra, ShellRef{S.off[e], S.sh[e], S.rad[e]}, 0, 1 << 30);
        x.col = U.off[q] - c0;
      }
    }
    cs[2 * c + h][lane] = x;
  }
  __syncthreads();
  double wmax = 0;
  {
    const int f = t / CELL_G, h = f & 1, c = (f >> 1) * CELL_K, g = t % CELL_G; // this thread: point g of row + h, columns c ...
#pragma unroll
    for (int n = 0; n < CELL_K; n++) W(h, g, c + n) = 0;
    if (row + h < U.nrow) {
      const long p = long(row + h) * CELL_G + g;
      const double x = S.xyz[p], y = S.xyz[S.npt + p], z = S.xyz[2 * S.npt + p], u[4] = {wv[p], wv[ld + p], wv[2 * ld + p], wv[3 * ld + p]};
      each_shell<4>(cs[f], g, [&](const ColShell& s, double R, double dR) {
        by_l(s.l, [&](auto L) {
          double v[2 * L + 1];
          mul_shell<L>(x - s.x, y - s.y, z - s.z, R, dR, u, v);
#pragma unroll
          for (int m = 0; m < 2 * L + 1; m++)
            if (unsigned(s.col + m) < CELL_K) { W(h, g, c + s.col + m) = v[m]; wmax = max(wmax, fabs(v[m])); }
        });
      });
    }
  }
#pragma unroll
  for (int d = 16; d; d >>= 1) wmax = max(wmax, __shfl_xor_sync(~0u, wmax, d));
  if (lane == 0) red[wid] = wmax;
  __syncthreads();
  if (t < m1 - m0) { // bit 2 h + c: row h with MAC j + c passes
    int b = 0;
#pragma unroll
    for (int f = 0; f < 4; f++) {
      const double w = max(max(red[4 * f], red[4 * f + 1]), max(red[4 * f + 2], red[4 * f + 3])) * CELL_K;
      if (((f & 1) ? U.n[1] : U.n[0])[m0 + t] * w >= eps) b |= 1 << (2 * (f & 1) + (f >> 1));
    }
    act[t] = t << 4 | b;
  }
  __syncthreads();
  if (t == 0) { int n = 0; for (int e = 0; e < m1 - m0; e++) { const int a = act[e]; if (a & 15) act[n++] = a; } count = n; }
  __syncthreads();
  struct Item { int i, rows, k0, k1; };
  const int n = count, full = n & ~3;
  auto item = [&](int s) { // s-th step of this team; i < 0: none
    const int k = 4 * s + team, r = n - full;
    int a = 0, keep = 15;
    Item w{-1, 0, 0, CELL_G};
    if (k < full) a = act[k];
    else if (4 * s == full) {
      if (r == 3) a = team < 3 ? act[full + team] : 0;
      else if (r) {
        a = act[full + (r == 2 ? team >> 1 : 0)];
        keep = 3 << (2 * (team & 1));
        if (r == 1) { w.k0 = (team >> 1) * (CELL_G / 2); w.k1 = w.k0 + CELL_G / 2; }
      }
    }
    w.rows = a & keep;
    if (w.rows) w.i = m0 + (a >> 4);
    return w;
  };
  int ca = 0, cb = 0;
  auto columns = [&](int i) { const int q = i * CELL_K + warp * 8 + lane / 4; ca = U.phi[0][q]; cb = U.phi[1][q]; };
  double un[4];
  auto fetch = [&](int h, int c, int k) {
    const double* pa = A.v + long((h ? rb : ra) - A.mac0) * CELL_SIZE + long(c) * CELL_G + lane % 4 + k;
#pragma unroll
    for (int e = 0; e < 4; e++) un[e] = c < 0 ? 0.0 : pa[4 * e];
  };
  Item w = item(0);
  if (w.i >= 0) { columns(w.i); if (w.rows & 3) fetch(0, ca, w.k0); else fetch(1, cb, w.k0); }
  for (int s = 1; w.i >= 0; s++) {
    const Item x = item(s);
    const int a = ca, b = cb, ai = U.col[w.i * CELL_K + warp * 8 + lane / 4];
    if (x.i >= 0) columns(x.i);
    double C[8][2];
    int to[8][2];
    const int nw = w.rows & 10 ? 8 : 4; // 8-wide columns written
#pragma unroll
    for (int c = 0; c < 8; c++) {
      C[c][0] = C[c][1] = 0;
      if (c < nw)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int aj = ja[c * 8 + 4 * e + lane % 4];
          to[c][e] = slot[(ai >> 5) * nt + (aj >> 5)] * (TILE * TILE) + (ai & 31) * TILE + (aj & 31);
        }
    }
    for (int h = w.rows & 3 ? 0 : 1; h < (w.rows & 12 ? 2 : 1); h++) {
      auto multiply = [&](auto nf) {
        for (int k = w.k0; k < w.k1; k += 16) {
          const double u[4] = {un[0], un[1], un[2], un[3]};
          if (k + 16 < w.k1) fetch(h, h ? b : a, k + 16);
          else if (h == 0 && (w.rows & 12)) fetch(1, b, w.k0);
          else if (x.i >= 0) { if (x.rows & 3) fetch(0, ca, x.k0); else fetch(1, cb, x.k0); }
#pragma unroll
          for (int e = 0; e < 4; e++)
#pragma unroll
            for (int c = 0; c < nf; c++) mma884(C[c], u[e], W(h, k + 4 * e + lane % 4, c * 8 + lane / 4));
        }
      };
      if (w.rows >> (2 * h) & 2) multiply(Int<8>());
      else multiply(Int<4>());
    }
#pragma unroll
    for (int c = 0; c < 8; c++)
      if (c < nw) {
        repack(C[c]);
#pragma unroll
        for (int e = 0; e < 2; e++)
          if (to[c][e] >= TILE * TILE) atomicAdd(V + to[c][e], C[c][e]);
      }
    w = x;
  }
}
void compute_vxc(const ActivatedWorkload& w, const Basis& B, const GridCells& G, const Batch& b, AoBlock A, const double* wv, long ld, int nt,
                 double eps, int mode, int comp, int width, double* Vt) {
  const int n = b.vxc1 - b.vxc0;
  const int* task = w.d_vxc_task.get() + 2L * b.vxc0;
  const bool two = width >= 2;
  if (two && mode == 1 && A.q) {
    constexpr int bytes = 2 * CELL_SIZE * int(sizeof(double));
    const PairIndex& P = w.two;
    const PairD U{P.d_ptr.get(), P.d_col.get(), {P.d_phi[0].get(), P.d_phi[1].get()}, P.d_sh_ptr.get(), P.d_sh_off.get(), {P.d_ent[0].get(), P.d_ent[1].get()}, P.d_mac_sh.get(),
                  {P.d_norm[0].get(), P.d_norm[1].get()}, G.nrow};
    if (width == 3 && P.most <= QUAD_MAX) {
      CU(cudaFuncSetAttribute(vxc_quad_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * bytes));
      vxc_quad_kernel<<<b.quad1 - b.quad0, 512, 2 * bytes>>>(view(w.ao), U, shells(w.ao, B, G), w.d_quad_task.get() + 2L * b.quad0, A, wv, ld, w.pair.d_slot.get(), nt, eps, Vt);
      CU(cudaGetLastError());
      return;
    }
    CU(cudaFuncSetAttribute(vxc_pair_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    vxc_pair_kernel<<<b.pair1 - b.pair0, 256, bytes>>>(view(w.ao), U, shells(w.ao, B, G), w.d_pair_task.get() + 2L * b.pair0, A, wv, ld, w.pair.d_slot.get(), nt, eps, Vt);
    CU(cudaGetLastError());
    return;
  }
  auto k = mode != 1 ? (two ? vxc_kernel<1, true, 2, false> : vxc_kernel<1, true, 1, false>)
           : A.q     ? vxc_kernel<4, false, 1, true>
                     : (two ? vxc_kernel<4, false, 2, false> : vxc_kernel<4, false, 1, false>);
  k<<<n, 128>>>(view(w.ao), shells(w.ao, B, G), task, A, comp, wv, ld, w.pair.d_slot.get(), nt, eps, Vt);
  CU(cudaGetLastError());
}

// ---- pointwise functional --------------------------------------------------------------------
__global__ void func_kernel(FuncMix f, int nvar, const double* rho, double* v, long ld, const double* w, long p0, long n, double* acc) {
  double e = 0, q = 0;
  for (long i = blockIdx.x * 256L + threadIdx.x; i < n; i += gridDim.x * 256L) {
    const long p = p0 + i;
    const double r = rho[p];
    double gx = 0, gy = 0, gz = 0;
    if (nvar > 1) { gx = rho[ld + p]; gy = rho[2 * ld + p]; gz = rho[3 * ld + p]; }
    Dual d = {0, 0, 0};
    if (r > 1e-14) d = functional(f, r, max(gx * gx + gy * gy + gz * gz, 1e-40));
    e += w[p] * d.v; q += w[p] * r;
    v[p] = 0.5 * w[p] * d.r;
    if (nvar > 1) { const double s = 2 * w[p] * d.s; v[ld + p] = s * gx; v[2 * ld + p] = s * gy; v[3 * ld + p] = s * gz; }
  }
  __shared__ double S[2][256];
  S[0][threadIdx.x] = e; S[1][threadIdx.x] = q;
  __syncthreads();
  for (int h = 128; h; h >>= 1) {
    if (threadIdx.x < h) { S[0][threadIdx.x] += S[0][threadIdx.x + h]; S[1][threadIdx.x] += S[1][threadIdx.x + h]; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { atomicAdd(acc, S[0][0]); atomicAdd(acc + 1, S[1][0]); }
}
void eval_functional(const FuncMix& f, const GridCells& g, const Batch& b, int nvar, const double* rho, double* v, long ld, double* acc) {
  const long p0 = long(b.row0) * CELL_G, n = long(b.row1 - b.row0) * CELL_G;
  func_kernel<<<int(std::min(4096L, (n + 255) / 256)), 256>>>(f, nvar, rho, v, ld, g.d_w.get(), p0, n, acc);
  CU(cudaGetLastError());
}

// ---- density / potential MACs <-> host matrices -------------------------------------------------
__global__ void gather_kernel(const double* D, const int* perm, int nao, const int* slot, bool dense, int nt, double* T) {
  const int ti = blockIdx.y, tj = blockIdx.x, s = slot[ti * nt + tj];
  if (!s && !dense) return;
  for (int q = threadIdx.x; q < TILE * TILE; q += 256) {
    const int a = ti * TILE + q / TILE, b = tj * TILE + q % TILE;
    double v = 0;
    if (s && a < nao && b < nao) { const long i = perm[a], j = perm[b]; v = 0.5 * (D[i * nao + j] + D[j * nao + i]); }
    T[dense ? long(a) * (nt * TILE) + b : long(s) * TILE * TILE + q] = v;
  }
}
__global__ void scatter_kernel(const double* T, const int* perm, int nao, const int* slot, int nt, double* V) {
  const int ti = blockIdx.y, tj = blockIdx.x, s = slot[ti * nt + tj], r = slot[tj * nt + ti];
  if (!s) return;
  for (int q = threadIdx.x; q < TILE * TILE; q += 256) {
    const int x = q / TILE, y = q % TILE, a = ti * TILE + x, b = tj * TILE + y;
    if (a < nao && b < nao) V[long(perm[a]) * nao + perm[b]] = T[long(s) * TILE * TILE + q] + T[long(r) * TILE * TILE + y * TILE + x];
  }
}
void gather_density(const double* D, const Basis& B, const TileMatrixIndex& P, double* Dt) {
  if (!P.dense) CU(cudaMemset(Dt, 0, TILE * TILE * sizeof(double)));
  gather_kernel<<<dim3(B.ntile, B.ntile), 256>>>(D, B.d_perm.get(), B.nao, P.d_slot.get(), P.dense, B.ntile, Dt);
  CU(cudaGetLastError());
}
void scatter_potential(const double* Vt, const Basis& B, const TileMatrixIndex& P, double* V) {
  CU(cudaMemset(V, 0, size_t(B.nao) * B.nao * sizeof(double)));
  scatter_kernel<<<dim3(B.ntile, B.ntile), 256>>>(Vt, B.d_perm.get(), B.nao, P.d_slot.get(), B.ntile, V);
  CU(cudaGetLastError());
}
__global__ void absmax_kernel(const double* x, size_t n, double* out) {
  double m = 0;
  for (size_t i = blockIdx.x * 256UL + threadIdx.x; i < n; i += gridDim.x * 256UL) m = max(m, fabs(x[i]));
  for (int d = 16; d; d >>= 1) m = max(m, __shfl_xor_sync(~0u, m, d));
  if (threadIdx.x % 32 == 0) atomicMax((unsigned long long*)out, (unsigned long long)__double_as_longlong(m)); // m >= 0
}
double abs_max(const double* x, size_t n) {
  DArray<double> o(1); o.zero();
  absmax_kernel<<<1024, 256>>>(x, n, o.get());
  CU(cudaGetLastError());
  return o.download()[0];
}
} // namespace makoxc
