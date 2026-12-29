#include "mac_build.hpp"
#include "kfp.hpp"
#include "functional.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
using namespace makoxc;
static thread_local std::string g_err;

struct makoxc_engine {
  makoxc_options opt; makoxc_stats st{};
  Basis basis; GridCells grid; ActivatedWorkload work;
  int family = -1; FuncMix mix{}; makoxc_functional_cb cb = nullptr; makoxc_grid_functional_cb gcb = nullptr; void* user = nullptr;
  int rho_w = 0, vxc_w = 0;
  bool activated = false, ao_ready = false, profile = false;
  DArray<double> ao, rho, v, exc, Dt, Vt, Dt2, Vt2, acc, Dbuf, Vbuf, rho_host, v_host;
  int nvar() const { return family == 0 ? 1 : family == 1 ? 4 : 5; }
  bool radial() const { return family == 1; } // GGA: gradients are rebuilt from radial parts, not stored
  int ncomp() const { return family == 0 || radial() ? 1 : 4; } // stored components of phi; tau multiplies its gradient
};
template<class F> static int guard(F f) {
  try { f(); return 0; } catch (const std::exception& e) { g_err = e.what(); return 1; }
}
static bool on_device(const void* p) {
  cudaPointerAttributes a;
  if (cudaPointerGetAttributes(&a, p) != cudaSuccess) { cudaGetLastError(); return false; }
  return a.type == cudaMemoryTypeDevice || a.type == cudaMemoryTypeManaged;
}
// External functional: d f / d (rho variables) -> weights of the potential kernel
__global__ void weigh_kernel(int nvar, long ld, const double* w, const double* exc, const double* rho, int nspin, double* v, long p0, long n, double* acc) {
  double e = 0, q[2] = {0, 0};
  for (long i = blockIdx.x * 256L + threadIdx.x; i < n; i += gridDim.x * 256L) {
    const long p = p0 + i;
    double r = 0;
    for (int s = 0; s < nspin; s++) {
      r += rho[s * nvar * ld + p]; q[s] += w[p] * rho[s * nvar * ld + p];
      double* u = v + s * nvar * ld + p;
      u[0] *= 0.5 * w[p];
      for (int c = 1; c < min(nvar, 4); c++) u[c * ld] *= w[p];
      if (nvar == 5) u[4 * ld] *= 0.25 * w[p]; // tau = 1/2 |grad psi|^2, and V + V^T follows
    }
    e += w[p] * r * exc[p];
  }
  atomicAdd(acc, e); atomicAdd(acc + 1, q[0]); atomicAdd(acc + 2, q[1]);
}
// rho[4] accumulates |grad psi|^2; tau is half of it
__global__ void half_kernel(double* x, long n) {
  for (long i = blockIdx.x * 256L + threadIdx.x; i < n; i += gridDim.x * 256L) x[i] *= 0.5;
}

// Non-local functional: exchange rho and dE/drho with the host's grid order
__global__ void to_host_kernel(const int* host, long npt, int nvec, const double* rho, double* out, long nh) {
  for (long p = blockIdx.x * 256L + threadIdx.x; p < npt; p += gridDim.x * 256L)
    if (host[p] >= 0) for (int k = 0; k < nvec; k++) out[k * nh + host[p]] = rho[k * npt + p];
}
__global__ void from_host_kernel(const int* host, long npt, int nspin, int nvar, const double* in, long nh, const double* rho, const double* w, double* v, double* acc) {
  double q[2] = {0, 0};
  for (long p = blockIdx.x * 256L + threadIdx.x; p < npt; p += gridDim.x * 256L)
    for (int s = 0; s < nspin; s++) {
      q[s] += w[p] * rho[s * nvar * npt + p];
      for (int c = 0; c < nvar; c++) { // same factors as weigh_kernel, without the weight
        const double f = c == 0 ? 0.5 : c == 4 ? 0.25 : 1.0;
        v[(s * nvar + c) * npt + p] = host[p] < 0 ? 0.0 : f * in[(s * nvar + c) * nh + host[p]];
      }
    }
  atomicAdd(acc + 1, q[0]); atomicAdd(acc + 2, q[1]);
}

extern "C" {
const char* makoxc_last_error(void) { return g_err.c_str(); }
void makoxc_default_options(makoxc_options* o) { *o = {1e-10, 1e-10, 1e-10, 8.0, 1, 1, 0, 0, 0, 0, 1, 0}; }

makoxc_engine* makoxc_create(const makoxc_system* s, const makoxc_options* o) {
  makoxc_engine* e = nullptr;
  if (guard([&] {
        e = new makoxc_engine;
        if (o) e->opt = *o; else makoxc_default_options(&e->opt);
        if (e->opt.nspin < 1 || e->opt.nspin > 2 || e->opt.nranks < 1 || e->opt.rank < 0 || e->opt.rank >= e->opt.nranks) throw std::runtime_error("bad options");
        if (e->opt.rho_width < 0 || e->opt.rho_width > 2) throw std::runtime_error("rho_width must be 0, 1 or 2");
        if (e->opt.vxc_width < 0 || e->opt.vxc_width > 3) throw std::runtime_error("vxc_width must be 0, 1, 2 or 3");
        CU(cudaSetDevice(e->opt.device));
        const double t = now();
        build_basis(*s, e->basis);
        build_cells(*s, e->opt.rank, e->opt.nranks, e->opt.keep_all_points != 0, e->grid);
        e->st.t_mac = now() - t;
        e->st.n_cell_rows = e->grid.nrow; e->st.n_grid_used = e->grid.nused;
      })) { delete e; return nullptr; }
  return e;
}
void makoxc_destroy(makoxc_engine* e) { if (e) { cudaSetDevice(e->opt.device); delete e; } }
void makoxc_set_profiling(makoxc_engine* e, int on) { e->profile = on; }
int makoxc_get_stats(const makoxc_engine* e, makoxc_stats* s) { *s = e->st; return 0; }

int makoxc_set_functional(makoxc_engine* e, const char* name) {
  return guard([&] {
    //                 slater b88   pbex  vwn5 vwnrpa lyp  pbec
    static const std::map<std::string, std::pair<int, FuncMix>> T = {
        {"lda", {0, {1, 0, 0, 0, 0, 0, 0}}}, {"svwn", {0, {1, 0, 0, 1, 0, 0, 0}}}, {"blyp", {1, {0, 1, 0, 0, 0, 1, 0}}},
        {"b3lyp", {1, {0.08, 0.72, 0, 0, 0.19, 0.81, 0}}}, {"pbe", {1, {0, 0, 1, 0, 0, 0, 1}}}, {"pbe0", {1, {0, 0, 0.75, 0, 0, 0, 1}}}};
    auto it = T.find(name);
    if (it == T.end()) throw std::runtime_error(std::string("functional not built in: ") + name);
    if (e->opt.nspin != 1) throw std::runtime_error("built-in functionals are closed shell; use the callback for nspin = 2");
    if (e->family != it->second.first) e->activated = false;
    e->family = it->second.first; e->mix = it->second.second; e->cb = nullptr; e->gcb = nullptr;
  });
}
int makoxc_set_functional_callback(makoxc_engine* e, int family, makoxc_functional_cb cb, void* user) {
  return guard([&] {
    if (family < 0 || family > 2 || !cb) throw std::runtime_error("bad functional callback");
    if (e->family != family || !e->cb) e->activated = false; // buffers differ
    e->family = family; e->cb = cb; e->gcb = nullptr; e->user = user;
  });
}
int makoxc_set_grid_functional_callback(makoxc_engine* e, int family, makoxc_grid_functional_cb cb, void* user) {
  return guard([&] {
    if (family < 0 || family > 2 || !cb) throw std::runtime_error("bad functional callback");
    if (!e->opt.keep_all_points || e->opt.nranks != 1) throw std::runtime_error("a grid functional needs keep_all_points = 1 and nranks = 1");
    if (e->family != family || !e->gcb) e->activated = false;
    e->family = family; e->gcb = cb; e->cb = nullptr; e->user = user;
  });
}

int makoxc_before_scf(makoxc_engine* e, long npair, const int* pairs) {
  return guard([&] {
    if (e->family < 0) throw std::runtime_error("set a functional before makoxc_before_scf");
    CU(cudaSetDevice(e->opt.device));
    const double t = now();
    SgaOptions o{e->opt.eps_ao, e->opt.eps_pair, e->opt.sort_by_norm != 0, e->family > 0, e->opt.buffer_gb * 1e9, e->ncomp(), e->radial(), e->opt.vxc_width};
    value_based_filtering(e->basis, e->grid, o, e->work);
    correspondence_activation(e->basis, o, npair, pairs, e->work);
    plan_batches(e->grid, o, e->work);
    const MacIndex& M = e->work.ao;
    const long nmac = M.row_ptr.back();
    e->ao.alloc(e->work.ao_size);
    const size_t nv = size_t(e->opt.nspin) * e->nvar() * e->grid.npt;
    e->rho.alloc(nv); e->v.alloc(nv); e->acc.alloc(3);
    if (e->cb) e->exc.alloc(e->grid.npt);
    if (e->gcb) { const size_t nh = size_t(e->opt.nspin) * e->nvar() * e->grid.nhost; e->rho_host.alloc(nh); e->v_host.alloc(nh); }
    e->Dt.alloc(e->work.pair.density_size()); e->Vt.alloc(size_t(e->work.pair.nslot) * TILE * TILE);
    if (e->opt.nspin > 1) { e->Dt2.alloc(e->Dt.size()); e->Vt2.alloc(e->Vt.size()); }
    e->ao_ready = false; e->activated = true;
    e->rho_w = e->st.rho_width = e->opt.rho_width; e->vxc_w = e->st.vxc_width = e->opt.vxc_width;
    CU(cudaDeviceSynchronize());
    auto& s = e->st;
    s.t_sga = now() - t; s.n_macs = nmac; s.n_batches = e->work.batch.size(); s.ao_cached = e->work.cached;
    s.n_dense_macs = 0; for (auto d : M.is_dense) s.n_dense_macs += d;
    s.n_pair_tiles = e->work.pair.nactive; s.n_pair_tiles_total = long(e->basis.ntile - 1) * (e->basis.ntile - 1);
    double sum = 0, sq = 0; for (int n : M.nao) { sum += n; sq += double(n) * n; }
    s.nao_per_row = sum / e->grid.nrow; s.gemm_flops = 4.0 * CELL_G * sq * (e->family == 0 ? 0.5 : e->family == 1 ? 1.0 : 2.5) * e->opt.nspin;
  });
}

int makoxc_build_xc(makoxc_engine* e, const double* D, double* exc, double* nelec, double* V) {
  return guard([&] {
    if (!e->activated) throw std::runtime_error("call makoxc_before_scf first");
    CU(cudaSetDevice(e->opt.device));
    const Basis& B = e->basis; const GridCells& g = e->grid; const ActivatedWorkload& w = e->work;
    const size_t n2 = size_t(B.nao) * B.nao;
    const int ns = e->opt.nspin, nv = e->nvar(), nc = e->ncomp();
    const long ld = g.npt;
    const double* Dd = D; double* Vd = V;
    if (!on_device(D)) { e->Dbuf.alloc(ns * n2); CU(cudaMemcpy(e->Dbuf.get(), D, ns * n2 * sizeof(double), cudaMemcpyHostToDevice)); Dd = e->Dbuf.get(); }
    if (!on_device(V)) { e->Vbuf.alloc(ns * n2); Vd = e->Vbuf.get(); }
    auto& s = e->st; s.t_ao = s.t_rho = s.t_func = s.t_vxc = 0;
    double t0 = 0;
    auto tick = [&](double* acc) { if (!e->profile) return; CU(cudaDeviceSynchronize()); double t = now(); if (acc) *acc += t - t0; t0 = t; };
    e->rho.zero(); e->acc.zero();
    auto block = [&](const Batch& b) {
      const long n = w.cached ? w.ao.row_ptr.back() : b.mac1 - b.mac0; // the radial parts follow phi
      AoBlock A{e->ao.get(), n * CELL_SIZE, w.cached ? 0 : b.mac0, e->radial() ? e->ao.get() + n * CELL_SIZE : nullptr,
                w.cached ? 0 : w.ao.rad[w.ao.sh_ptr[b.row0]]};
      if (!w.cached || !e->ao_ready) eval_ao(B, g, w, b, nc == 4, A);
      return A;
    };
    // With two spins (or a callback on the full grid) the potential needs both densities first,
    // so each batch runs density for all spins -> functional -> potential for all spins.
    std::vector<double> dmax(ns);
    auto DT = [&](int i) { return i ? e->Dt2.get() : e->Dt.get(); };
    auto VT = [&](int i) { return i ? e->Vt2.get() : e->Vt.get(); };
    for (int i = 0; i < ns; i++) {
      gather_density(Dd + i * n2, B, w.pair, DT(i));
      dmax[i] = abs_max(DT(i), e->Dt.size());
      CU(cudaMemset(VT(i), 0, e->Vt.size() * sizeof(double)));
    }
    tick(nullptr);
    int rw = e->rho_w, vw = e->vxc_w;
    const bool tune = !rw || !vw;
    auto pick = [&](int most, auto run) { // adaptive cell width: time the shapes on the first batch
      if (most == 1) return 1;
      double t[4] = {0, 1e300, 1e300, 1e300};
      for (int rep = 0; rep < 2; rep++)
        for (int k = 1; k <= most; k++) { CU(cudaDeviceSynchronize()); const double a = now(); run(k); CU(cudaDeviceSynchronize()); t[k] = std::min(t[k], now() - a); }
      return int(std::min_element(t + 1, t + 4) - t);
    };
    auto density = [&](const Batch& b, AoBlock A) {
      const long p0 = long(b.row0) * CELL_G, np = long(b.row1 - b.row0) * CELL_G;
      if (!rw) {
        rw = pick(2, [&](int k) { compute_rho(w, B, g, b, A, DT(0), B.ntile, dmax[0], e->opt.eps_gate, e->family > 0, 0, k, e->rho.get(), ld); });
        e->rho.zero();
      }
      for (int i = 0; i < ns; i++) {
        double* r = e->rho.get() + i * nv * ld;
        compute_rho(w, B, g, b, A, DT(i), B.ntile, dmax[i], e->opt.eps_gate, e->family > 0, 0, rw, r, ld);
        if (nv == 5) {
          for (int c = 1; c < 4; c++) compute_rho(w, B, g, b, A, DT(i), B.ntile, dmax[i], e->opt.eps_gate, 2, c, rw, r + 4 * ld, ld);
          half_kernel<<<1024, 256>>>(r + 4 * ld + p0, np);
        }
      }
      tick(&s.t_rho);
    };
    auto functional = [&](const Batch& b) {
      const long p0 = long(b.row0) * CELL_G, np = long(b.row1 - b.row0) * CELL_G;
      if (!e->cb) eval_functional(e->mix, g, b, nv, e->rho.get(), e->v.get(), ld, e->acc.get());
      else {
        // contiguous [spin][var][np] views for the callback
        DArray<double> r(ns * nv * np), u(ns * nv * np);
        for (int i = 0; i < ns * nv; i++) CU(cudaMemcpyAsync(r.get() + i * np, e->rho.get() + i * ld + p0, np * sizeof(double), cudaMemcpyDeviceToDevice, 0));
        CU(cudaDeviceSynchronize());
        if (e->cb(e->user, ns, nv, np, r.get(), e->exc.get() + p0, u.get())) throw std::runtime_error("functional callback failed");
        for (int i = 0; i < ns * nv; i++) CU(cudaMemcpyAsync(e->v.get() + i * ld + p0, u.get() + i * np, np * sizeof(double), cudaMemcpyDeviceToDevice, 0));
        weigh_kernel<<<1024, 256>>>(nv, ld, g.d_w.get(), e->exc.get(), e->rho.get(), ns, e->v.get(), p0, np, e->acc.get());
        CU(cudaDeviceSynchronize());
      }
      tick(&s.t_func);
    };
    auto potential = [&](const Batch& b, AoBlock A) {
      if (!vw) {
        vw = pick(!e->radial() ? 2 : w.paired ? 3 : 1, [&](int k) { compute_vxc(w, B, g, b, A, e->v.get(), ld, B.ntile, e->opt.eps_gate, e->family > 0, 0, k, VT(0)); });
        CU(cudaMemset(VT(0), 0, e->Vt.size() * sizeof(double)));
      }
      for (int i = 0; i < ns; i++) {
        const double* u = e->v.get() + i * nv * ld;
        compute_vxc(w, B, g, b, A, u, ld, B.ntile, e->opt.eps_gate, e->family > 0, 0, vw, VT(i));
        if (nv == 5) for (int c = 1; c < 4; c++) compute_vxc(w, B, g, b, A, u + 4 * ld, ld, B.ntile, e->opt.eps_gate, 2, c, vw, VT(i));
      }
      tick(&s.t_vxc);
    };
    auto grid_functional = [&] {
      double x = 0;
      to_host_kernel<<<4096, 256>>>(g.d_host.get(), ld, ns * nv, e->rho.get(), e->rho_host.get(), g.nhost);
      CU(cudaDeviceSynchronize());
      if (e->gcb(e->user, ns, nv, g.nhost, e->rho_host.get(), &x, e->v_host.get())) throw std::runtime_error("functional callback failed");
      from_host_kernel<<<4096, 256>>>(g.d_host.get(), ld, ns, nv, e->v_host.get(), g.nhost, e->rho.get(), g.d_w.get(), e->v.get(), e->acc.get());
      CU(cudaMemcpy(e->acc.get(), &x, sizeof x, cudaMemcpyHostToDevice));
      tick(&s.t_func);
    };
    if (!e->gcb)
      for (const Batch& b : w.batch) { const AoBlock A = block(b); tick(&s.t_ao); density(b, A); functional(b); potential(b, A); }
    else { // the functional couples the points: finish the density on the whole grid first
      const bool one = w.cached || w.batch.size() == 1; // the AO values of the first sweep are still there
      std::vector<AoBlock> kept;
      for (const Batch& b : w.batch) { const AoBlock A = block(b); tick(&s.t_ao); density(b, A); if (one) kept.push_back(A); }
      grid_functional();
      for (size_t i = 0; i < w.batch.size(); i++) { const AoBlock A = one ? kept[i] : block(w.batch[i]); tick(&s.t_ao); potential(w.batch[i], A); }
    }
    if (tune) { e->rho_w = s.rho_width = rw; e->vxc_w = s.vxc_width = vw; }
    if (w.cached) e->ao_ready = true;
    for (int i = 0; i < ns; i++) scatter_potential(VT(i), B, w.pair, Vd + i * n2);
    const auto h = e->acc.download();
    if (exc) *exc = h[0];
    if (nelec) for (int i = 0; i < ns; i++) nelec[i] = h[1 + i];
    if (Vd != V) CU(cudaMemcpy(V, Vd, ns * n2 * sizeof(double), cudaMemcpyDeviceToHost));
    CU(cudaDeviceSynchronize());
  });
}
} // extern "C"
