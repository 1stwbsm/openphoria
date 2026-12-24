// Deterministic double-precision math. math.js is a line-for-line port: every
// function here uses only + - * / sqrt floor, which IEEE-754 rounds identically
// in C++ and JavaScript. Keep operation order in sync, and build with
// -ffp-contract=off and without -ffast-math.
#pragma once
#include <cmath>

namespace op {

constexpr double PI = 3.141592653589793;

struct V3 { double x = 0, y = 0, z = 0; };
struct Q4 { double x = 0, y = 0, z = 0, w = 1; };

inline double clamp(double v, double lo, double hi) { return v < lo ? lo : v > hi ? hi : v; }

inline V3 add(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 sub(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 mul(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 mad(V3 a, V3 b, double s) { return {a.x + b.x * s, a.y + b.y * s, a.z + b.z * s}; }
inline double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline double len(V3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }
inline V3 lerp(V3 a, V3 b, double t) { return {a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}; }
inline V3 norm(V3 a) { double l = len(a); return l > 1e-12 ? mul(a, 1 / l) : V3{0, 0, 0}; }

inline Q4 qmul(Q4 a, Q4 b) {
  return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
          a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline Q4 qconj(Q4 q) { return {-q.x, -q.y, -q.z, q.w}; }
inline Q4 qnorm(Q4 q) {
  double l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  if (l < 1e-12) return {0, 0, 0, 1};
  double s = 1 / l;
  return {q.x * s, q.y * s, q.z * s, q.w * s};
}
inline V3 qrot(Q4 q, V3 v) {
  double tx = 2 * (q.y * v.z - q.z * v.y), ty = 2 * (q.z * v.x - q.x * v.z), tz = 2 * (q.x * v.y - q.y * v.x);
  return {v.x + q.w * tx + (q.y * tz - q.z * ty),
          v.y + q.w * ty + (q.z * tx - q.x * tz),
          v.z + q.w * tz + (q.x * ty - q.y * tx)};
}
inline V3 qrotInv(Q4 q, V3 v) { return qrot(qconj(q), v); }

// sin and cos by quadrant reduction and Taylor series (error < 1e-13)
inline void sincos(double a, double& s, double& c) {
  double k = std::floor(a * 0.6366197723675814 + 0.5);
  double r = a - k * 1.5707963267948966, r2 = r * r;
  double sn = r * (1 + r2 * (-1.0 / 6 + r2 * (1.0 / 120 + r2 * (-1.0 / 5040 + r2 * (1.0 / 362880 + r2 * (-1.0 / 39916800 + r2 * (1.0 / 6227020800.0)))))));
  double cs = 1 + r2 * (-0.5 + r2 * (1.0 / 24 + r2 * (-1.0 / 720 + r2 * (1.0 / 40320 + r2 * (-1.0 / 3628800 + r2 * (1.0 / 479001600.0 + r2 * (-1.0 / 87178291200.0)))))));
  double m = k - 4 * std::floor(k / 4);
  if (m == 0) { s = sn; c = cs; }
  else if (m == 1) { s = cs; c = -sn; }
  else if (m == 2) { s = -sn; c = -cs; }
  else { s = -cs; c = sn; }
}

inline double atan01(double t) {  // t in [0, 1]
  double base = 0;
  if (t > 0.4142135623730951) { base = 0.7853981633974483; t = (t - 1) / (t + 1); }
  double z = t * t, sum = 0;
  for (int i = 14; i >= 0; i--) sum = 1.0 / (2 * i + 1) - z * sum;
  return base + t * sum;
}
inline double atan2d(double y, double x) {
  double ax = x < 0 ? -x : x, ay = y < 0 ? -y : y;
  if (ax + ay < 1e-300) return 0;
  double a = ax >= ay ? atan01(ay / ax) : 1.5707963267948966 - atan01(ax / ay);
  if (x < 0) a = PI - a;
  return y < 0 ? -a : a;
}
inline double acosd(double c) {
  c = clamp(c, -1, 1);
  return atan2d(std::sqrt((1 - c) * (1 + c)), c);
}

inline V3 qlog(Q4 q) {  // rotation vector, magnitude <= pi
  if (q.w < 0) q = {-q.x, -q.y, -q.z, -q.w};
  double s = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  double k = s < 1e-9 ? 2 : 2 * atan2d(s, q.w) / s;
  return {q.x * k, q.y * k, q.z * k};
}
inline Q4 qexp(V3 r) {
  double a = len(r), s, c;
  if (a < 1e-9) return qnorm({r.x * 0.5, r.y * 0.5, r.z * 0.5, 1});
  sincos(a * 0.5, s, c);
  double k = s / a;
  return {r.x * k, r.y * k, r.z * k, c};
}
inline Q4 qarc(V3 a, V3 b) {  // shortest arc taking unit a to unit b
  double d = dot(a, b);
  if (d < -0.999999) {
    V3 p = (a.x < 0.6 && a.x > -0.6) ? cross(a, {1, 0, 0}) : cross(a, {0, 1, 0});
    p = norm(p);
    return {p.x, p.y, p.z, 0};
  }
  V3 c = cross(a, b);
  return qnorm({c.x, c.y, c.z, 1 + d});
}
inline Q4 qyaw(Q4 q) {  // the twist of q about +Y
  double l = std::sqrt(q.y * q.y + q.w * q.w);
  if (l < 1e-6) return {0, 0, 0, 1};
  return {0, q.y / l, 0, q.w / l};
}
inline Q4 qbasis(V3 x, V3 y, V3 z) {  // rotation whose columns are x, y, z
  double t = x.x + y.y + z.z;
  Q4 q;
  if (t > 0) q = {y.z - z.y, z.x - x.z, x.y - y.x, 1 + t};
  else if (x.x > y.y && x.x > z.z) q = {1 + x.x - y.y - z.z, x.y + y.x, z.x + x.z, y.z - z.y};
  else if (y.y > z.z) q = {x.y + y.x, 1 + y.y - x.x - z.z, y.z + z.y, z.x - x.z};
  else q = {z.x + x.z, y.z + z.y, 1 + z.z - x.x - y.y, x.y - y.x};
  return qnorm(q);
}

// Column-major 4x4 matrices, as in glTF.
struct M4 { double m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}; };
inline M4 mmul(const M4& a, const M4& b) {
  M4 r;
  for (int c = 0; c < 4; c++)
    for (int i = 0; i < 4; i++)
      r.m[c * 4 + i] = a.m[i] * b.m[c * 4] + a.m[4 + i] * b.m[c * 4 + 1] + a.m[8 + i] * b.m[c * 4 + 2] + a.m[12 + i] * b.m[c * 4 + 3];
  return r;
}
inline M4 mrigid(Q4 q, V3 t) {
  V3 x = qrot(q, {1, 0, 0}), y = qrot(q, {0, 1, 0}), z = qrot(q, {0, 0, 1});
  M4 r;
  double v[16] = {x.x, x.y, x.z, 0, y.x, y.y, y.z, 0, z.x, z.y, z.z, 0, t.x, t.y, t.z, 1};
  for (int i = 0; i < 16; i++) r.m[i] = v[i];
  return r;
}
inline M4 mtrs(V3 t, Q4 q, V3 s) {
  M4 r = mrigid(q, t);
  for (int i = 0; i < 3; i++) { r.m[i] *= s.x; r.m[4 + i] *= s.y; r.m[8 + i] *= s.z; }
  return r;
}
inline V3 mpoint(const M4& a, V3 p) {
  return {a.m[0] * p.x + a.m[4] * p.y + a.m[8] * p.z + a.m[12],
          a.m[1] * p.x + a.m[5] * p.y + a.m[9] * p.z + a.m[13],
          a.m[2] * p.x + a.m[6] * p.y + a.m[10] * p.z + a.m[14]};
}
inline V3 mpos(const M4& a) { return {a.m[12], a.m[13], a.m[14]}; }
inline Q4 mrot(const M4& a) {  // rotation part, ignoring scale
  return qbasis(norm({a.m[0], a.m[1], a.m[2]}), norm({a.m[4], a.m[5], a.m[6]}), norm({a.m[8], a.m[9], a.m[10]}));
}
inline M4 minv(const M4& a) {  // inverse of an affine matrix
  V3 x{a.m[0], a.m[1], a.m[2]}, y{a.m[4], a.m[5], a.m[6]}, z{a.m[8], a.m[9], a.m[10]}, t = mpos(a);
  V3 r0 = cross(y, z), r1 = cross(z, x), r2 = cross(x, y);
  double det = dot(x, r0), k = (det < 1e-300 && det > -1e-300) ? 0 : 1 / det;
  r0 = mul(r0, k); r1 = mul(r1, k); r2 = mul(r2, k);
  M4 r;
  double v[16] = {r0.x, r1.x, r2.x, 0, r0.y, r1.y, r2.y, 0, r0.z, r1.z, r2.z, 0, -dot(r0, t), -dot(r1, t), -dot(r2, t), 1};
  for (int i = 0; i < 16; i++) r.m[i] = v[i];
  return r;
}

// xorshift-multiply generator on 32-bit state, identical in both languages
struct Rng {
  unsigned s = 1;
  explicit Rng(unsigned seed = 1) : s(seed ? seed : 1) {}
  double uni() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s / 4294967296.0; }
  double range(double a, double b) { return a + (b - a) * uni(); }
};

}  // namespace op
