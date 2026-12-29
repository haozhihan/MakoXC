#pragma once
#include "mac.hpp"
namespace makoxc {
template<int L> struct Ang;
#include "angular.inc"
// Radial part of a contracted shell and its derivative over r.
template<bool GRAD>
__device__ __forceinline__ void eval_radial(const ShellD& s, const double* ex, const double* cf, double r2, double& R, double& dR) {
  R = dR = 0;
  for (int p = s.prim; p < s.prim + s.nprim; p++) {
    const double a = ex[p], e = cf[p] * exp(-a * r2);
    R += e;
    if constexpr (GRAD) dR -= 2 * a * e;
  }
}
// Values (and gradients) of one contracted shell at one point: out[m][0..3].
template<int L, bool GRAD>
__device__ __forceinline__ void eval_shell(const ShellD& s, const double* ex, const double* cf, double x, double y,
                                           double z, double (*out)[4]) {
  double R, dR;
  eval_radial<GRAD>(s, ex, cf, x * x + y * y + z * z, R, dR);
  double P[2 * L + 1][4];
  Ang<L>::template eval<GRAD>(x, y, z, P);
#pragma unroll
  for (int m = 0; m < 2 * L + 1; m++) {
    out[m][0] = R * P[m][0];
    if constexpr (GRAD) {
      const double q = dR * P[m][0];
      out[m][1] = q * x + R * P[m][1];
      out[m][2] = q * y + R * P[m][2];
      out[m][3] = q * z + R * P[m][3];
    }
  }
}
// r[0..3] += (phi, grad phi) . X of one shell without forming either: S = Y.X follows from G = grad Y.X, as Y has degree L.
template<int L>
__device__ __forceinline__ void dot_shell(double x, double y, double z, double R, double dR, const double* X, double (&r)[4]) {
  if constexpr (L == 0) {
    const double t = dR * X[0];
    r[0] += R * X[0]; r[1] += t * x; r[2] += t * y; r[3] += t * z;
  } else {
    double G[3];
    Ang<L>::dot(x, y, z, X, G);
    const double S = (x * G[0] + y * G[1] + z * G[2]) * (1.0 / L), t = dR * S;
    r[0] += R * S; r[1] += t * x + R * G[0]; r[2] += t * y + R * G[1]; r[3] += t * z + R * G[2];
  }
}
// B = w[0] phi + w[1..3] . grad phi of one shell
template<int L>
__device__ __forceinline__ void mul_shell(double x, double y, double z, double R, double dR, const double (&w)[4], double* B) {
  const double c = w[0] * R + dR * (w[1] * x + w[2] * y + w[3] * z);
  if constexpr (L == 0) B[0] = c;
  else {
    const double k = c * (1.0 / L), p[3] = {k * x + R * w[1], k * y + R * w[2], k * z + R * w[3]};
    Ang<L>::mul(x, y, z, p, B);
  }
}
}
