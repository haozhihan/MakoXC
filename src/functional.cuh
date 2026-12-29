#pragma once
// Closed-shell semilocal functionals; derivatives by forward-mode differentiation.
#include <cmath>
namespace makoxc {
struct Dual { double v, r, s; }; // value, d/d rho, d/d sigma
#define FN __device__ __forceinline__
FN Dual cst(double a) { return {a, 0, 0}; }
FN Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.r + b.r, a.s + b.s}; }
FN Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.r - b.r, a.s - b.s}; }
FN Dual operator*(Dual a, Dual b) { return {a.v * b.v, a.r * b.v + a.v * b.r, a.s * b.v + a.v * b.s}; }
FN Dual chain(Dual a, double f, double df) { return {f, df * a.r, df * a.s}; }
FN Dual inv(Dual a) { double i = 1 / a.v; return chain(a, i, -i * i); }
FN Dual operator/(Dual a, Dual b) { return a * inv(b); }
FN Dual operator+(Dual a, double b) { a.v += b; return a; }
FN Dual operator+(double b, Dual a) { a.v += b; return a; }
FN Dual operator-(Dual a, double b) { a.v -= b; return a; }
FN Dual operator-(double b, Dual a) { return {b - a.v, -a.r, -a.s}; }
FN Dual operator*(double b, Dual a) { return {a.v * b, a.r * b, a.s * b}; }
FN Dual dlog(Dual a) { return chain(a, log(a.v), 1 / a.v); }
FN Dual dexp(Dual a) { double e = exp(a.v); return chain(a, e, e); }
FN Dual dsqrt(Dual a) { double e = sqrt(a.v); return chain(a, e, 0.5 / e); }
FN Dual datan(Dual a) { return chain(a, atan(a.v), 1 / (1 + a.v * a.v)); }
FN Dual dcbrt(Dual a) { double c = cbrt(a.v); return chain(a, c, c / (3 * a.v)); }

struct FuncMix { double slater, b88, pbex, vwn5, vwnrpa, lyp, pbec; };

FN Dual f_slater(Dual n, Dual n13) { return -0.7385587663820224 * (n * n13); }
FN Dual f_b88(Dual n13, Dual n, Dual s) {
  // per spin channel: rho/2, sigma/4
  const double B = 0.0042;
  const Dual rs43 = 0.3968502629920499 * (n * n13);            // (rho/2)^(4/3)
  const Dual x = 0.5 * dsqrt(s + 1e-40) / rs43;
  const double a = asinh(x.v);
  const Dual as = chain(x, a, 1 / sqrt(1 + x.v * x.v));
  return -2.0 * (rs43 * (0.9305257363491002 + B * (x * x) / (1.0 + 6 * B * (x * as))));
}
FN Dual f_pbex(Dual n, Dual n13, Dual s) {
  const double k = 0.804, mu = 0.2195149727645171, c = 0.026121172985233605; // 1/(4 (3 pi^2)^(2/3))
  const Dual s2 = c * (s / (n * n * n13 * n13));
  return f_slater(n, n13) * (1.0 + k - (k * k) * inv(k + mu * s2) );
}
FN Dual f_vwn(Dual n, Dual n13, double x0, double b, double c) {
  const double A = 0.0310907, Q = sqrt(4 * c - b * b), X0 = x0 * x0 + b * x0 + c;
  const Dual rs = 0.6203504908994 * inv(n13), x = dsqrt(rs), X = rs + b * x + c;
  const Dual at = datan(Q * inv(2.0 * x + b));
  const Dual l1 = dlog(rs / X), xm = x - x0, l2 = dlog(xm * xm / X);
  const Dual e = A * (l1 + (2 * b / Q) * at - (b * x0 / X0) * (l2 + (2 * (b + 2 * x0) / Q) * at));
  return n * e;
}
FN Dual f_lyp(Dual n, Dual n13, Dual s) {
  const double a = 0.04918, b = 0.132, c = 0.2533, d = 0.349, CF = 2.871234000188191;
  const Dual i13 = inv(n13), den = inv(1.0 + d * i13), del = c * i13 + d * (i13 * den);
  const Dual n2 = n * n, n83 = n2 * n13 * n13;
  const Dual om = dexp(-c * i13) * den * inv(n2 * n * n13 * n13); // rho^(-11/3)
  // rho_a = rho_b = rho/2, grad_a = grad_b = grad/2
  const Dual t1 = 0.25 * (n2 * ((12.699208415745595 * CF * 0.31498026247371824) * n83
                 + ((47.0 / 18) * s - (7.0 / 18) * (del * s)) - 0.5 * ((2.5 * s) - (1.0 / 18) * (del * s))
                 - (0.25 / 9) * ((del - 11.0) * s)));
  const Dual t2 = n2 * s * cst(-2.0 / 3 + 0.5 * (2.0 / 3 - 0.25));
  return -a * (n * den) - (a * b) * (om * (t1 + t2));
}
FN Dual f_pbec(Dual n, Dual n13, Dual s) {
  const double g = 0.031090690869654895, be = 0.06672455060314922;
  const Dual rs = 0.6203504908994 * inv(n13), q = dsqrt(rs);
  const double A = 0.0310907; // PW92 "mod" parameters as in libxc
  const Dual Q = 2 * A * (q * (7.5957 + q * (3.5876 + q * (1.6382 + 0.49294 * q))));
  const Dual ec = (-2 * A) * ((1.0 + 0.21370 * rs) * dlog(1.0 + inv(Q)));
  // t^2 = sigma / (4 ks^2 rho^2), ks^2 = 4 kF / pi
  const Dual t2 = 0.06346820609770369 * (s / (n * n * n13));
  const Dual ex = dexp((-1 / g) * ec);
  const Dual AA = (be / g) * inv(ex - 1.0), At = AA * t2;
  const Dual H = g * dlog(1.0 + (be / g) * (t2 * (1.0 + At) / (1.0 + At + At * At)));
  return n * (ec + H);
}
FN Dual functional(const FuncMix& f, double rho, double sigma) {
  const Dual n{rho, 1, 0}, s{sigma, 0, 1}, n13 = dcbrt(n);
  Dual e = cst(0);
  if (f.slater != 0) e = e + f.slater * f_slater(n, n13);
  if (f.b88 != 0) e = e + f.b88 * f_b88(n13, n, s);
  if (f.pbex != 0) e = e + f.pbex * f_pbex(n, n13, s);
  if (f.vwn5 != 0) e = e + f.vwn5 * f_vwn(n, n13, -0.10498, 3.72744, 12.9352);
  if (f.vwnrpa != 0) e = e + f.vwnrpa * f_vwn(n, n13, -0.409286, 13.0720, 42.7198);
  if (f.lyp != 0) e = e + f.lyp * f_lyp(n, n13, s);
  if (f.pbec != 0) e = e + f.pbec * f_pbec(n, n13, s);
  return e;
}
#undef FN
}
