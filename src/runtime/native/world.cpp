// Keep in step with world.js: same operations in the same order.
#include "world.hpp"
#include <algorithm>

#if defined(__FAST_MATH__)
#error "openphoria must be compiled without -ffast-math: it breaks determinism"
#endif

namespace op {

namespace {

constexpr double MARGIN = 0.02;      // contacts start this far apart
constexpr double SLOP = 0.002;
constexpr double MAX_PUSH = 3;       // m/s, limits how fast overlaps separate
constexpr double MAX_SPEED = 60, MAX_SPIN = 60;
constexpr double CORNER = 0.02;       // the corners of a box are balls of this radius
constexpr double STIR = 0.3;          // m/s, what wakes a sleeping body
constexpr double ABOVE = 0.02;        // m, a sleeping body whose centre is this much higher than one that wakes may rest on it
constexpr double STILL = 0.0064;      // (m/s)^2, slower than this is at rest
constexpr double GRAB_K = 4000, GRAB_D = 300, GRAB_FORCE = 1500;

struct Soft { double rate, mass, impulse; };
Soft soft(double hertz, double zeta, double h) {
  double o = 2 * PI * hertz, a1 = 2 * zeta + h * o, a2 = h * o * a1, a3 = 1 / (1 + a2);
  return {o / a1, a2 * a3, a3};
}

// Symmetric 3x3 matrices are xx, xy, xz, yy, yz, zz.
void invSym(const double* k, double* r) {
  double a = k[3] * k[5] - k[4] * k[4], b = k[2] * k[4] - k[1] * k[5], c = k[1] * k[4] - k[2] * k[3];
  double det = k[0] * a + k[1] * b + k[2] * c, d = det > 1e-300 ? 1 / det : 0;
  r[0] = a * d; r[1] = b * d; r[2] = c * d;
  r[3] = (k[0] * k[5] - k[2] * k[2]) * d;
  r[4] = (k[1] * k[2] - k[0] * k[4]) * d;
  r[5] = (k[0] * k[3] - k[1] * k[1]) * d;
}
V3 symMul(const double* k, V3 a) {
  return {k[0] * a.x + k[1] * a.y + k[2] * a.z, k[1] * a.x + k[3] * a.y + k[4] * a.z, k[2] * a.x + k[4] * a.y + k[5] * a.z};
}

// k += the inverse mass seen by an impulse at r
void addPointK(double* k, double im, const double* I, V3 r) {
  double t[9];
  for (int i = 0; i < 3; i++) {
    t[i] = -r.z * I[3 + i] + r.y * I[6 + i];
    t[3 + i] = r.z * I[i] - r.x * I[6 + i];
    t[6 + i] = -r.y * I[i] + r.x * I[3 + i];
  }
  k[0] += im - t[1] * r.z + t[2] * r.y;
  k[1] += t[0] * r.z - t[2] * r.x;
  k[2] += -t[0] * r.y + t[1] * r.x;
  k[3] += im + t[3] * r.z - t[5] * r.x;
  k[4] += -t[3] * r.y + t[4] * r.x;
  k[5] += im - t[6] * r.y + t[7] * r.x;
}

V3 mat3Mul(const double* I, V3 a) {
  return {I[0] * a.x + I[1] * a.y + I[2] * a.z, I[3] * a.x + I[4] * a.y + I[5] * a.z, I[6] * a.x + I[7] * a.y + I[8] * a.z};
}

// From a ball to a box: false if they are farther apart than `room`, else the normal in the box's frame and the gap.
// `was` is the normal in the last substep, or null: what sank in goes back out the same way.
bool ballOnBox(V3 l, double r, V3 half, double room, const V3* was, V3& n, double& sep) {
  V3 e = {clamp(l.x, -half.x, half.x), clamp(l.y, -half.y, half.y), clamp(l.z, -half.z, half.z)};
  V3 d = sub(l, e);
  double dist = len(d);
  if (dist > r + room) return false;
  if (dist > 1e-6 && (!was || dot(d, *was) > -0.5 * dist)) { n = mul(d, 1 / dist); sep = dist - r; return true; }
  if (was) {  // the centre is inside, or came out on the far side
    double ax = was->x < 0 ? -was->x : was->x, ay = was->y < 0 ? -was->y : was->y, az = was->z < 0 ? -was->z : was->z;
    if (ax > ay && ax > az) { double s = was->x < 0 ? -1.0 : 1.0; n = {s, 0, 0}; sep = s * l.x - half.x - r; }
    else if (ay > az) { double s = was->y < 0 ? -1.0 : 1.0; n = {0, s, 0}; sep = s * l.y - half.y - r; }
    else { double s = was->z < 0 ? -1.0 : 1.0; n = {0, 0, s}; sep = s * l.z - half.z - r; }
    return true;
  }
  // the centre is inside: leave through the nearest face
  double dx = half.x - (l.x < 0 ? -l.x : l.x), dy = half.y - (l.y < 0 ? -l.y : l.y), dz = half.z - (l.z < 0 ? -l.z : l.z);
  if (dx < dy && dx < dz) { n = {l.x < 0 ? -1.0 : 1.0, 0, 0}; sep = -dx - r; }
  else if (dy < dz) { n = {0, l.y < 0 ? -1.0 : 1.0, 0}; sep = -dy - r; }
  else { n = {0, 0, l.z < 0 ? -1.0 : 1.0}; sep = -dz - r; }
  return true;
}

// Where between p - along and p + along, in the box's frame, a box is nearest: -1 .. 1
double nearestToBox(V3 p, V3 along, V3 half) {
  double l = dot(along, along), u = 0;
  for (int round = 0; round < 4; round++) {
    V3 q = {clamp(p.x + along.x * u, -half.x, half.x), clamp(p.y + along.y * u, -half.y, half.y), clamp(p.z + along.z * u, -half.z, half.z)};
    u = clamp(dot(sub(q, p), along) / l, -1, 1);
  }
  return u;
}

// The gap between a ball and the wall of a tube, from inside or outside, and the normal towards the ball. It stays on
// the side where it was in the last substep, however hard it is pushed; `was` is the normal then, or null.
bool ballOnTube(const Tube& t, V3 c, double r, double room, const V3* was, V3& n, double& sep) {
  V3 center, way;
  double middle = t.radius + t.thick * 0.5;
  if (!t.nearest(c, center, way)) {  // beyond an end, whose rim is round
    V3 p = sub(c, t.at.front()), q = sub(c, t.at.back());
    bool first = dot(p, p) < dot(q, q);
    V3 from = first ? p : q, axis = norm(first ? t.along.front() : t.along.back()), out = mad(from, axis, -dot(from, axis));
    double size = len(out);
    if (size < 1e-6) return false;
    V3 d = mad(from, out, -middle / size);
    double far = len(d);
    sep = far - t.thick * 0.5 - r;
    if (!(sep < room && far > 1e-6)) return false;
    n = mul(d, 1 / far);
    return true;
  }
  V3 d = sub(c, center);
  double dist = len(d);
  if (dist < 1e-6) return false;
  double before = was ? dot(*was, d) : 0;
  if (before < -0.5 * dist ? true : before > 0.5 * dist ? false : dist < middle) { sep = t.radius - dist - r; n = mul(d, -1 / dist); }
  else { sep = dist - t.radius - t.thick - r; n = mul(d, 1 / dist); }
  return sep < room;
}

}  // namespace

bool Tube::nearest(V3 p, V3& center, V3& way) const {
  int count = (int)at.size(), best = 0;
  double least = 1e300;
  auto look = [&](int i) { V3 d = sub(p, at[i]); double l = dot(d, d); if (l < least) { least = l; best = i; } };
  for (int i = 0; i < count; i += 4) look(i);
  int from = best - 3 < 0 ? 0 : best - 3, to = best + 3 > count - 1 ? count - 1 : best + 3;
  for (int i = from; i <= to; i++) look(i);
  double u = dot(sub(p, at[best]), along[best]) / dot(along[best], along[best]);
  if ((best == 0 && u < 0) || (best == count - 1 && u >= 0)) return false;
  int i = best;
  if (u < 0) { i--; u += 1; }
  V3 a = at[i], b = at[i + 1], ta = along[i], tb = along[i + 1];
  for (int round = 0; round < 3; round++) {  // Newton's method on the cubic between the two points
    double u2 = u * u, u3 = u2 * u;
    center = add(add(mul(a, 2 * u3 - 3 * u2 + 1), mul(ta, u3 - 2 * u2 + u)), add(mul(b, 3 * u2 - 2 * u3), mul(tb, u3 - u2)));
    way = add(add(mul(a, 6 * u2 - 6 * u), mul(ta, 3 * u2 - 4 * u + 1)), add(mul(b, 6 * u - 6 * u2), mul(tb, 3 * u2 - 2 * u)));
    if (round < 2) u = clamp(u + dot(sub(p, center), way) / dot(way, way), 0, 1);
  }
  way = norm(way);
  return true;
}

int World::addBody(V3 p, double mass, const double inertia[6], V3 capA, V3 capB, double radius, double friction) {
  int b = count++;
  double inv[6];
  invSym(inertia, inv);
  double full[9] = {inv[0], inv[1], inv[2], inv[1], inv[3], inv[4], inv[2], inv[4], inv[5]};
  double pv[3] = {p.x, p.y, p.z}, qv[4] = {0, 0, 0, 1};
  double cv[7] = {capA.x, capA.y, capA.z, capB.x, capB.y, capB.z, radius};
  x.insert(x.end(), pv, pv + 3);
  q.insert(q.end(), qv, qv + 4);
  v.insert(v.end(), 3, 0.0);
  w.insert(w.end(), 3, 0.0);
  im.push_back(1 / mass);
  il.insert(il.end(), full, full + 9);
  iw.insert(iw.end(), full, full + 9);
  impulse.push_back(0);
  touching.push_back(0);
  cap.insert(cap.end(), cv, cv + 7);
  mu.push_back(friction);
  half.insert(half.end(), 3, 0.0);
  rest.push_back(-1);
  awakeIm_.push_back(1 / mass);
  resetContacts();
  return b;
}

int World::addPlane(V3 normal, double d, double friction) {
  Static s{};
  s.box = false; s.n = norm(normal); s.d = d; s.mu = friction;
  statics.push_back(s);
  resetContacts();
  return (int)statics.size() - 1;
}

int World::addBox(V3 center, Q4 rotation, V3 half, double friction) {
  Static s{};
  s.box = true; s.c = center; s.q = qnorm(rotation); s.half = half; s.mu = friction;
  V3 x = qrot(s.q, {half.x, 0, 0}), y = qrot(s.q, {0, half.y, 0}), z = qrot(s.q, {0, 0, half.z});
  V3 e{std::fabs(x.x) + std::fabs(y.x) + std::fabs(z.x) + 1e-6, std::fabs(x.y) + std::fabs(y.y) + std::fabs(z.y) + 1e-6,
       std::fabs(x.z) + std::fabs(y.z) + std::fabs(z.z) + 1e-6};
  s.lo = sub(center, e); s.hi = add(center, e);
  statics.push_back(s);
  resetContacts();
  return (int)statics.size() - 1;
}

int World::addTube(const std::vector<V3>& points, double radius, double thick, double friction) {
  auto tube = std::make_shared<Tube>();
  tube->at = points; tube->radius = radius; tube->thick = thick;
  Static s{};
  s.mu = friction; s.lo = points[0]; s.hi = points[0];
  int last = (int)points.size() - 1;
  for (int i = 0; i <= last; i++) {
    V3 p = points[i], d = i == 0 ? sub(points[1], p) : i == last ? sub(p, points[last - 1]) : mul(sub(points[i + 1], points[i - 1]), 0.5);
    tube->along.push_back(d);
    s.lo = {p.x < s.lo.x ? p.x : s.lo.x, p.y < s.lo.y ? p.y : s.lo.y, p.z < s.lo.z ? p.z : s.lo.z};
    s.hi = {p.x > s.hi.x ? p.x : s.hi.x, p.y > s.hi.y ? p.y : s.hi.y, p.z > s.hi.z ? p.z : s.hi.z};
  }
  double e = radius + thick + 0.1;
  s.lo = sub(s.lo, {e, e, e}); s.hi = add(s.hi, {e, e, e});
  s.tube = tube;
  statics.push_back(s);
  resetContacts();
  return (int)statics.size() - 1;
}

void World::sleep(int b) {
  if (!asleep(b)) awakeIm_[b] = im[b];
  rest[b] = SLEEP;
  im[b] = 0;
  for (int i = 0; i < 9; i++) iw[b * 9 + i] = 0;
  setVel(b, {0, 0, 0}); setAng(b, {0, 0, 0});
}

void World::wake(int b) {
  if (rest[b] < 0) return;
  if (asleep(b)) im[b] = awakeIm_[b];
  rest[b] = 0;
  updateInertia(b);
}

void World::truncate(int bodies, int numProbes, int numPairs) {
  count = bodies;
  x.resize(bodies * 3); q.resize(bodies * 4); v.resize(bodies * 3); w.resize(bodies * 3);
  im.resize(bodies); il.resize(bodies * 9); iw.resize(bodies * 9);
  impulse.resize(bodies); touching.resize(bodies); cap.resize(bodies * 7); mu.resize(bodies);
  half.resize(bodies * 3); rest.resize(bodies); awakeIm_.resize(bodies);
  probes.resize(numProbes); pairs.resize(numPairs);
  resetContacts();
}

void World::resetContacts() {
  // how far the probes of each body reach from its centre
  reach_.assign((size_t)count, 0.0);
  for (const Probe& p : probes) reach_[p.body] = std::max(reach_[p.body], std::max(len(p.p), std::max(len(add(p.p, p.along)), len(sub(p.p, p.along)))) + p.r);
  // and its shape for other bodies
  bound_.assign((size_t)count, 0.0);
  spin_.assign((size_t)count, 0.0);
  for (int b = 0; b < count; b++) {
    const double *c = &cap[b * 7], *s = &half[b * 3];
    bound_[b] = s[0] > 0 ? len({s[0], s[1], s[2]}) : std::max(len({c[0], c[1], c[2]}), len({c[3], c[4], c[5]})) + c[6];
  }
  roomy_.resize((size_t)count);
  roomyTick_.assign((size_t)count, -1);
  contacts.clear();
  previous_.clear();
}

void World::resetJoints() {
  for (Joint& j : joints)
    for (int i = 0; i < 3; i++) { j.jp[i] = 0; j.jm[i] = 0; j.jl[i] = 0; j.side[i] = 0; }
  resetGrab();
}

void World::updateInertia(int b) {
  double qx = q[b * 4], qy = q[b * 4 + 1], qz = q[b * 4 + 2], qw = q[b * 4 + 3];
  double r[9] = {1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
                 2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
                 2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)};
  const double* I = &il[b * 9];
  double t[9];
  for (int i = 0; i < 3; i++)
    for (int k = 0; k < 3; k++)
      t[i * 3 + k] = r[i * 3] * I[k] + r[i * 3 + 1] * I[3 + k] + r[i * 3 + 2] * I[6 + k];
  for (int i = 0; i < 3; i++)
    for (int k = 0; k < 3; k++)
      iw[b * 9 + i * 3 + k] = t[i * 3] * r[k * 3] + t[i * 3 + 1] * r[k * 3 + 1] + t[i * 3 + 2] * r[k * 3 + 2];
}

void World::push(int b, V3 r, V3 j, double s) {
  double m = im[b] * s;
  v[b * 3] += j.x * m; v[b * 3 + 1] += j.y * m; v[b * 3 + 2] += j.z * m;
  V3 d = mat3Mul(&iw[b * 9], cross(r, j));
  w[b * 3] += d.x * s; w[b * 3 + 1] += d.y * s; w[b * 3 + 2] += d.z * s;
}

V3 World::pointVel(int b, V3 r) const {
  double wx = w[b * 3], wy = w[b * 3 + 1], wz = w[b * 3 + 2];
  return {v[b * 3] + (wy * r.z - wz * r.y), v[b * 3 + 1] + (wz * r.x - wx * r.z), v[b * 3 + 2] + (wx * r.y - wy * r.x)};
}

void World::applyImpulse(int b, V3 point, V3 j) {
  wake(b);
  updateInertia(b);
  push(b, sub(point, pos(b)), j, 1);
}

Ground World::groundAt(V3 from) const {
  Ground g{0, {0, 1, 0}, false};
  for (const Static& s : statics) {
    double y;
    V3 n;
    if (s.tube) {
      // where a vertical line meets the wall, as if the tube went on straight
      V3 center, way;
      if (from.x < s.lo.x || from.x > s.hi.x || from.z < s.lo.z || from.z > s.hi.z || !s.tube->nearest(from, center, way)) continue;
      V3 r = sub(from, center), fall = mad({0, -1, 0}, way, way.y);
      double a = dot(fall, fall), b = dot(r, fall), rr = dot(r, r), inner = s.tube->radius + s.tube->thick * 0.5;
      bool inside = rr < inner * inner;
      double size = inside ? s.tube->radius : s.tube->radius + s.tube->thick, disc = b * b - a * (rr - size * size);
      if (a < 1e-6 || disc < 0 || (!inside && rr > (size + 1) * (size + 1))) continue;
      double t = inside ? (std::sqrt(disc) - b) / a : (-b - std::sqrt(disc)) / a;
      if (t < 0 && !inside) continue;
      y = from.y - t;
      n = mul(mad(r, fall, t), (inside ? -1 : 1) / size);
    } else if (!s.box) {
      if (s.n.y < 0.3) continue;
      y = (s.d - s.n.x * from.x - s.n.z * from.z) / s.n.y;
      n = s.n;
    } else {
      if (from.x < s.lo.x || from.x > s.hi.x || from.z < s.lo.z || from.z > s.hi.z) continue;
      V3 o = qrotInv(s.q, sub(from, s.c)), dir = qrotInv(s.q, {0, -1, 0});
      double od[3] = {o.x, o.y, o.z}, dd[3] = {dir.x, dir.y, dir.z}, hd[3] = {s.half.x, s.half.y, s.half.z};
      double t0 = -1e9, t1 = 1e9;
      int axis = 0;
      bool miss = false;
      for (int i = 0; i < 3; i++) {
        if (dd[i] < 1e-9 && dd[i] > -1e-9) { if (od[i] < -hd[i] || od[i] > hd[i]) miss = true; continue; }
        double inv = 1 / dd[i], a = (-hd[i] - od[i]) * inv, b = (hd[i] - od[i]) * inv;
        if (a > b) { double t = a; a = b; b = t; }
        if (a > t0) { t0 = a; axis = i; }
        if (b < t1) t1 = b;
      }
      if (miss || t0 > t1 || t0 < 0) continue;
      y = from.y - t0;
      double sg = dd[axis] > 0 ? -1.0 : 1.0;
      n = qrot(s.q, {axis == 0 ? sg : 0, axis == 1 ? sg : 0, axis == 2 ? sg : 0});
    }
    if (!g.hit || y > g.y) g = {y, n, true};
  }
  return g;
}

void World::addContact(int a, int b, int slot, V3 n, V3 point, double sep, double friction) {
  Contact c;
  c.a = a; c.b = b; c.slot = slot; c.n = n; c.sep = sep; c.mu = friction;
  c.t = norm(n.x < 0.6 && n.x > -0.6 ? V3{0, n.z, -n.y} : V3{-n.z, 0, n.x});
  c.u = cross(n, c.t);
  double k[6] = {0, 0, 0, 0, 0, 0};
  c.ra = sub(point, pos(a));
  addPointK(k, im[a], &iw[a * 9], c.ra);
  if (b >= 0) { c.rb = sub(point, pos(b)); addPointK(k, im[b], &iw[b * 9], c.rb); }
  c.kn = 1 / dot(c.n, symMul(k, c.n));
  c.kt = 1 / dot(c.t, symMul(k, c.t));
  c.ku = 1 / dot(c.u, symMul(k, c.u));
  // go on from its impulses in the last substep
  if (const Contact* p = before(slot)) { c.jn = p->jn; c.jt = p->jt; c.ju = p->ju; }
  else { c.jn = 0; c.jt = 0; c.ju = 0; }
  contacts.push_back(c);
}

// The same contact in the last substep, or null. Ask in the order of the slots.
const Contact* World::before(int slot) {
  while (cursor_ < previous_.size() && previous_[cursor_].slot < slot) cursor_++;
  return cursor_ < previous_.size() && previous_[cursor_].slot == slot ? &previous_[cursor_] : nullptr;
}

// How far apart two bodies may be and still meet in this substep
double World::room(int a, int b) const {
  double way = (len(sub(vel(a), vel(b))) + spin_[a] + spin_[b]) * h_;
  return way > MARGIN ? way : MARGIN;
}

// The static geometry that a body could touch, in order
void World::findNear(int b) {
  V3 p = pos(b);
  auto far = [&](const Static& s, double reach) {
    return !s.plane() && (p.x + reach < s.lo.x || p.x - reach > s.hi.x || p.z + reach < s.lo.z || p.z - reach > s.hi.z ||
                          p.y + reach < s.lo.y || p.y - reach > s.hi.y);
  };
  double way = (len(vel(b)) + len(ang(b)) * reach_[b]) * h_, reach = reach_[b] + (way > MARGIN ? way : MARGIN) + 1e-6;
  std::vector<int>& roomy = roomy_[b];
  if (roomyTick_[b] != tick_) {  // once per tick, with room for the farthest it moves in one
    roomyTick_[b] = tick_;
    roomy.clear();
    for (int k = 0; k < (int)statics.size(); k++)
      if (!far(statics[k], reach + 1.5)) roomy.push_back(k);
  }
  near_.clear();
  for (int k : roomy)
    if (!far(statics[k], reach)) near_.push_back(k);
}

void World::collide() {
  for (int b = 0; b < count; b++) spin_[b] = len(ang(b)) * bound_[b];
  rouse();
  contacts.swap(previous_);
  contacts.clear();
  cursor_ = 0;
  int ns = (int)statics.size(), last = -1;
  for (int i = 0; i < (int)probes.size(); i++) {
    const Probe& p = probes[i];
    if (asleep(p.body)) continue;
    if (p.body != last) { findNear(p.body); last = p.body; }
    V3 arm = qrot(rot(p.body), p.p), middle = add(pos(p.body), arm), along;
    double way = len(add(vel(p.body), cross(ang(p.body), arm))) * h_, room = way > MARGIN ? way : MARGIN;  // as far as it moves in this substep
    bool wide = dot(p.along, p.along) > 0;
    if (wide) along = qrot(rot(p.body), p.along);
    for (int k : near_) {
      const Static& s = statics[k];
      const int slot = i * ns + k;
      V3 c = middle;
      if (s.tube) {
        V3 n;
        double sep;
        const Contact* was = before(slot);
        if (!ballOnTube(*s.tube, c, p.r, room, was ? &was->n : nullptr, n, sep)) continue;
        addContact(p.body, -1, slot, n, mad(c, n, -p.r), sep, mu[p.body] * s.mu);
        touching[p.body] |= sep < SLOP + 0.003;
        continue;
      }
      if (!s.box) {
        double sep = dot(s.n, c) - s.d - p.r;
        if (sep < room) { addContact(p.body, -1, slot, s.n, mad(c, s.n, -p.r), sep, mu[p.body] * s.mu); touching[p.body] |= sep < SLOP + 0.003; }
        continue;
      }
      V3 n;
      double sep;
      V3 l = qrotInv(s.q, sub(c, s.c));
      if (wide) {
        V3 turned = qrotInv(s.q, along);
        double u = nearestToBox(l, turned, s.half);
        c = mad(c, along, u);
        l = mad(l, turned, u);
      }
      const Contact* was = before(slot);
      V3 old = was ? qrotInv(s.q, was->n) : V3{};
      if (!ballOnBox(l, p.r, s.half, room, was ? &old : nullptr, n, sep)) continue;
      n = qrot(s.q, n);
      addContact(p.body, -1, slot, n, mad(c, n, -p.r), sep, mu[p.body] * s.mu);
      touching[p.body] |= sep < SLOP + 0.003;
    }
  }
  collidePairs();
}

// Whether the shapes of two bodies may be as close as `room`
bool World::within(int a, int b, double room) const {
  V3 d = sub(pos(a), pos(b));
  double r = bound_[a] + bound_[b] + room + 1e-6;
  return dot(d, d) <= r * r;
}

// Contacts of two bodies of which at least one is a box: the corners of boxes, and three balls for a capsule.
// Returns the smallest gap. With `dry`, makes no contacts.
double World::collideBox(int a, int b, int slot, double room, bool dry) {
  double least = 1e9;
  auto size = [&](int body) { return V3{half[body * 3], half[body * 3 + 1], half[body * 3 + 2]}; };
  auto ball = [&](int from, int onto, V3 c, double r, int k) {
    Q4 turn = rot(onto);
    V3 n;
    double sep;
    const Contact* was = dry ? nullptr : before(slot + k);
    V3 old = was ? qrotInv(turn, was->n) : V3{};
    if (!ballOnBox(qrotInv(turn, sub(c, pos(onto))), r, size(onto), room, was ? &old : nullptr, n, sep)) return;
    if (sep < least) least = sep;
    if (dry) return;
    n = qrot(turn, n);
    addContact(from, onto, slot + k, n, mad(c, n, -r), sep, mu[from] * mu[onto]);
  };
  auto corners = [&](int from, int onto, int first) {
    V3 s = size(from);
    for (int k = 0; k < 8; k++) {
      V3 p{k & 1 ? s.x - CORNER : CORNER - s.x, k & 2 ? s.y - CORNER : CORNER - s.y, k & 4 ? s.z - CORNER : CORNER - s.z};
      ball(from, onto, add(pos(from), qrot(rot(from), p)), CORNER, first + k);
    }
  };
  bool boxA = half[a * 3] > 0, boxB = half[b * 3] > 0;
  if (boxA && boxB) { corners(a, b, 0); corners(b, a, 8); return least; }
  int from = boxA ? b : a, onto = boxA ? a : b;
  const double* c = &cap[from * 7];
  V3 p0 = add(pos(from), qrot(rot(from), {c[0], c[1], c[2]})), p1 = add(pos(from), qrot(rot(from), {c[3], c[4], c[5]})), d = sub(p1, p0);
  double dd = dot(d, d);
  ball(from, onto, p0, c[6], 0);
  if (dd < 1e-10) return least;
  ball(from, onto, p1, c[6], 1);
  // the middle one is where the box is nearest
  double t = 0.5 + 0.5 * nearestToBox(qrotInv(rot(onto), sub(mad(p0, d, 0.5), pos(onto))), qrotInv(rot(onto), mul(d, 0.5)), size(onto));
  if (t > 0.1 && t < 0.9) ball(from, onto, mad(p0, d, t), c[6], 2);
  return least;
}

// Wakes the sleeping bodies that something moving touches, and all that lies against them
void World::findPairs(double dt) {
  double room = 2 * MAX_SPEED * dt + MARGIN + 1e-6;
  close_.clear();
  for (int i = 0; i < (int)pairs.size(); i++) {
    const Pair& p = pairs[i];
    V3 d = sub(pos(p.a), pos(p.b));
    double r = bound_[p.a] + bound_[p.b] + room;
    if (dot(d, d) <= r * r && p.on) close_.push_back(i);
  }
}

void World::rouse() {
  bool any = false;
  for (int b = 0; b < count && !any; b++) any = asleep(b);
  if (!any) return;
  bool more = false;
  woken_.assign((size_t)count, 0);
  for (int i : close_) {
    const Pair& p = pairs[i];
    if (asleep(p.a) == asleep(p.b)) continue;
    double near = room(p.a, p.b);
    if (!within(p.a, p.b, near)) continue;
    int sleeper = asleep(p.a) ? p.a : p.b, mover = asleep(p.a) ? p.b : p.a;
    V3 speed = vel(mover);
    if (dot(speed, speed) < STIR * STIR) continue;
    if ((half[p.a * 3] > 0 || half[p.b * 3] > 0) && collideBox(p.a, p.b, 0, near, true) > near) continue;
    wake(sleeper);
    woken_[sleeper] = 1;
    more = true;
  }
  while (more) {
    more = false;
    for (int i : close_) {
      const Pair& p = pairs[i];
      if (asleep(p.a) == asleep(p.b)) continue;
      int sleeper = asleep(p.a) ? p.a : p.b, other = asleep(p.a) ? p.b : p.a;
      if (!woken_[other] || x[sleeper * 3 + 1] <= x[other * 3 + 1] + ABOVE || !within(p.a, p.b, MARGIN)) continue;
      wake(sleeper);
      woken_[sleeper] = 1;
      more = true;
    }
  }
}

// With `resting`, makes no contacts but gives every pair the slack to stay as it is.
void World::collidePairs(bool resting) {
  int base = (int)probes.size() * (int)statics.size();
  for (int k = 0, end = (int)(resting ? pairs.size() : close_.size()); k < end; k++) {
    int i = resting ? k : close_[k];
    if (!pairs[i].on) continue;
    int a = pairs[i].a, b = pairs[i].b, slot = base + i * 16;
    double near = MARGIN;
    if (!resting) {
      if (asleep(a) && asleep(b)) continue;
      near = room(a, b);
      if (!within(a, b, near)) continue;
      if (half[a * 3] > 0 || half[b * 3] > 0) { collideBox(a, b, slot, near, false); continue; }
    }
    const double *ca = &cap[a * 7], *cb = &cap[b * 7];
    V3 pa = pos(a), pb = pos(b);
    Q4 qa = rot(a), qb = rot(b);
    V3 a0 = add(pa, qrot(qa, {ca[0], ca[1], ca[2]})), a1 = add(pa, qrot(qa, {ca[3], ca[4], ca[5]}));
    V3 b0 = add(pb, qrot(qb, {cb[0], cb[1], cb[2]})), b1 = add(pb, qrot(qb, {cb[3], cb[4], cb[5]}));
    // closest points of two segments
    V3 da = sub(a1, a0), db = sub(b1, b0), r = sub(a0, b0);
    double aa = dot(da, da), ee = dot(db, db), f = dot(db, r), s, t;
    if (aa < 1e-10 && ee < 1e-10) { s = 0; t = 0; }
    else if (aa < 1e-10) { s = 0; t = clamp(f / ee, 0, 1); }
    else {
      double c = dot(da, r);
      if (ee < 1e-10) { t = 0; s = clamp(-c / aa, 0, 1); }
      else {
        double bb = dot(da, db), den = aa * ee - bb * bb;
        s = den > 1e-10 ? clamp((bb * f - c * ee) / den, 0, 1) : 0.5;
        t = (bb * s + f) / ee;
        if (t < 0) { t = 0; s = clamp(-c / aa, 0, 1); }
        else if (t > 1) { t = 1; s = clamp((bb - c) / aa, 0, 1); }
      }
    }
    V3 qa1 = mad(a0, da, s), qb1 = mad(b0, db, t), d = sub(qa1, qb1);
    double dist = len(d), sep = dist - ca[6] - cb[6];
    if (resting) { pairs[i].slack = sep < MARGIN ? MARGIN - sep : 0; continue; }
    if (dist < 1e-6) continue;
    double g = 1 / dist;
    // two axes that crossed since the last substep go back the way they came
    if (sep < 0 && s > 0 && s < 1 && t > 0 && t < 1) {
      const Contact* was = before(slot);
      if (was && dot(was->n, d) < 0) { g = -g; sep = -dist - ca[6] - cb[6]; }
    }
    sep += pairs[i].slack;
    if (sep > near) continue;
    V3 n = mul(d, g);
    addContact(a, b, slot, n, mad(qb1, n, cb[6] + sep * 0.5), sep, pairs[i].own ? 0 : mu[a] * mu[b]);
  }
}

void World::prepareJoint(Joint& j, double h) {
  Q4 qa = rot(j.a), qb = rot(j.b);
  j.ra = qrot(qa, j.la);
  j.rb = qrot(qb, j.lb);
  j.err = sub(add(pos(j.b), j.rb), add(pos(j.a), j.ra));
  double k[6] = {0, 0, 0, 0, 0, 0};
  const double *ia = &iw[j.a * 9], *ib = &iw[j.b * 9];
  addPointK(k, im[j.a], ia, j.ra);
  addPointK(k, im[j.b], ib, j.rb);
  invSym(k, j.kinv);

  double g = h * (j.kd + h * j.kp);
  j.gamma = g > 0 ? 1 / g : 0;
  j.beta = h * j.kp * j.gamma;
  Q4 goal = qmul(qa, j.targetQ);
  j.merr = qlog(qmul(qb, qconj(goal)));
  double s[6] = {ia[0] + ib[0], ia[1] + ib[1], ia[2] + ib[2], ia[4] + ib[4], ia[5] + ib[5], ia[8] + ib[8]};
  double m[6] = {s[0] + j.gamma, s[1], s[2], s[3] + j.gamma, s[4], s[5] + j.gamma};
  invSym(m, j.minv);

  V3 r = qlog(qmul(qconj(qa), qb));
  Q4 mid = qmul(qmul(qa, qexp(mul(r, 0.5))), j.frame);
  V3 rj = qrotInv(j.frame, r);
  double rv[3] = {rj.x, rj.y, rj.z};
  for (int i = 0; i < 3; i++) {
    V3 ax = qrot(mid, {i == 0 ? 1.0 : 0.0, i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0});
    double lo = j.lo[i], hi = j.hi[i], sg;
    int side;
    if (hi - lo < 1e-6) { side = 2; sg = 1; j.ac[i] = rv[i] - lo; }
    else if (rv[i] - lo < hi - rv[i]) { side = 1; sg = 1; j.ac[i] = rv[i] - lo; }
    else { side = -1; sg = -1; j.ac[i] = hi - rv[i]; }
    if (side != 2 && j.ac[i] > 0.5) side = 0;
    if (side != j.side[i]) { j.side[i] = side; j.jl[i] = 0; }
    ax = mul(ax, sg);
    j.ax[i * 3] = ax.x; j.ax[i * 3 + 1] = ax.y; j.ax[i * 3 + 2] = ax.z;
    j.ak[i] = 1 / dot(ax, symMul(s, ax));
  }
}

void World::warmStart() {
  for (Joint& j : joints) {
    V3 p{j.jp[0], j.jp[1], j.jp[2]};
    push(j.a, j.ra, p, -1);
    push(j.b, j.rb, p, 1);
    V3 t{j.jm[0], j.jm[1], j.jm[2]};
    for (int i = 0; i < 3; i++) t = mad(t, {j.ax[i * 3], j.ax[i * 3 + 1], j.ax[i * 3 + 2]}, j.jl[i]);
    V3 da = mat3Mul(&iw[j.a * 9], t), db = mat3Mul(&iw[j.b * 9], t);
    w[j.a * 3] -= da.x; w[j.a * 3 + 1] -= da.y; w[j.a * 3 + 2] -= da.z;
    w[j.b * 3] += db.x; w[j.b * 3 + 1] += db.y; w[j.b * 3 + 2] += db.z;
  }
  if (grabBody >= 0) push(grabBody, grabR_, {grabJ_[0], grabJ_[1], grabJ_[2]}, 1);
  for (Contact& c : contacts) {
    V3 p = mad(mad(mul(c.n, c.jn), c.t, c.jt), c.u, c.ju);
    push(c.a, c.ra, p, 1);
    if (c.b >= 0) push(c.b, c.rb, p, -1);
  }
}

void World::solveJoint(Joint& j, double h, bool bias) {
  static const Soft jointSoft = soft(120, 2, 1.0 / 240);
  double* wa = &w[j.a * 3];
  double* wb = &w[j.b * 3];
  const double *ia = &iw[j.a * 9], *ib = &iw[j.b * 9];

  // motor
  if (j.gamma > 0) {
    V3 r{-(wb[0] - wa[0] + j.beta * j.merr.x + j.gamma * j.jm[0]),
         -(wb[1] - wa[1] + j.beta * j.merr.y + j.gamma * j.jm[1]),
         -(wb[2] - wa[2] + j.beta * j.merr.z + j.gamma * j.jm[2])};
    V3 d = symMul(j.minv, r);
    double nx = j.jm[0] + d.x, ny = j.jm[1] + d.y, nz = j.jm[2] + d.z;
    double l = std::sqrt(nx * nx + ny * ny + nz * nz), cap = j.maxTorque * h;
    if (l > cap) { double s = cap / l; nx *= s; ny *= s; nz *= s; }
    V3 t{nx - j.jm[0], ny - j.jm[1], nz - j.jm[2]};
    j.jm[0] = nx; j.jm[1] = ny; j.jm[2] = nz;
    V3 da = mat3Mul(ia, t), db = mat3Mul(ib, t);
    wa[0] -= da.x; wa[1] -= da.y; wa[2] -= da.z;
    wb[0] += db.x; wb[1] += db.y; wb[2] += db.z;
  }

  // limits
  for (int i = 0; i < 3; i++) {
    if (j.side[i] == 0) continue;
    V3 ax{j.ax[i * 3], j.ax[i * 3 + 1], j.ax[i * 3 + 2]};
    double cd = ax.x * (wb[0] - wa[0]) + ax.y * (wb[1] - wa[1]) + ax.z * (wb[2] - wa[2]);
    double b = 0, ms = 1, is = 0;
    if (j.side[i] != 2 && j.ac[i] > 0) b = j.ac[i] / h;
    else if (bias) { b = clamp(jointSoft.rate * j.ac[i], -8, 8); ms = jointSoft.mass; is = jointSoft.impulse; }
    double d = -j.ak[i] * ms * (cd + b) - is * j.jl[i], n = j.jl[i] + d;
    if (j.side[i] != 2 && n < 0) n = 0;
    d = n - j.jl[i];
    j.jl[i] = n;
    V3 t = mul(ax, d), da = mat3Mul(ia, t), db = mat3Mul(ib, t);
    wa[0] -= da.x; wa[1] -= da.y; wa[2] -= da.z;
    wb[0] += db.x; wb[1] += db.y; wb[2] += db.z;
  }

  // anchor
  V3 va = pointVel(j.a, j.ra), vb = pointVel(j.b, j.rb), dv = sub(vb, va);
  double ms = 1, is = 0;
  if (bias) { dv = mad(dv, j.err, jointSoft.rate); ms = jointSoft.mass; is = jointSoft.impulse; }
  V3 p = symMul(j.kinv, dv);
  p = {-p.x * ms - is * j.jp[0], -p.y * ms - is * j.jp[1], -p.z * ms - is * j.jp[2]};
  j.jp[0] += p.x; j.jp[1] += p.y; j.jp[2] += p.z;
  push(j.a, j.ra, p, -1);
  push(j.b, j.rb, p, 1);
}

void World::solveContact(Contact& c, double h, bool bias) {
  static const Soft contactSoft = soft(60, 5, 1.0 / 240);
  V3 dv = pointVel(c.a, c.ra);
  if (c.b >= 0) dv = sub(dv, pointVel(c.b, c.rb));
  // friction, limited by the last known normal impulse
  double nt = c.jt - c.kt * dot(dv, c.t), nu = c.ju - c.ku * dot(dv, c.u);
  double l = std::sqrt(nt * nt + nu * nu), cap = c.mu * c.jn;
  if (l > cap) { double s = cap / l; nt *= s; nu *= s; }
  V3 p = mad(mul(c.t, nt - c.jt), c.u, nu - c.ju);
  c.jt = nt; c.ju = nu;
  push(c.a, c.ra, p, 1);
  if (c.b >= 0) push(c.b, c.rb, p, -1);

  dv = pointVel(c.a, c.ra);
  if (c.b >= 0) dv = sub(dv, pointVel(c.b, c.rb));
  double b = 0, ms = 1, is = 0;
  if (c.sep > 0) b = c.sep / h;
  else if (bias) {
    b = contactSoft.rate * (c.sep + SLOP < 0 ? c.sep + SLOP : 0);
    if (b < -MAX_PUSH) b = -MAX_PUSH;
    ms = contactSoft.mass; is = contactSoft.impulse;
  }
  double n = c.jn - c.kn * ms * (dot(dv, c.n) + b) - is * c.jn;
  if (n < 0) n = 0;
  p = mul(c.n, n - c.jn);
  c.jn = n;
  push(c.a, c.ra, p, 1);
  if (c.b >= 0) push(c.b, c.rb, p, -1);
}

void World::solveGrab(double h) {
  if (grabBody < 0) return;
  double g = 1 / (h * (GRAB_D + h * GRAB_K)), beta = h * GRAB_K * g;
  V3 dv = pointVel(grabBody, grabR_);
  V3 r{-(dv.x + beta * grabE_.x + g * grabJ_[0]), -(dv.y + beta * grabE_.y + g * grabJ_[1]), -(dv.z + beta * grabE_.z + g * grabJ_[2])};
  V3 d = symMul(grabK_, r);
  double nx = grabJ_[0] + d.x, ny = grabJ_[1] + d.y, nz = grabJ_[2] + d.z;
  double l = std::sqrt(nx * nx + ny * ny + nz * nz), cap = GRAB_FORCE * h;
  if (l > cap) { double s = cap / l; nx *= s; ny *= s; nz *= s; }
  V3 p{nx - grabJ_[0], ny - grabJ_[1], nz - grabJ_[2]};
  grabJ_[0] = nx; grabJ_[1] = ny; grabJ_[2] = nz;
  push(grabBody, grabR_, p, 1);
}

void World::substep(double h) {
  h_ = h;
  for (int b = 0; b < count; b++) {
    if (asleep(b)) continue;
    v[b * 3 + 1] -= gravity * h;
    double dl = 1 - 0.05 * h, da = 1 - 0.2 * h;
    for (int i = 0; i < 3; i++) { v[b * 3 + i] *= dl; w[b * 3 + i] *= da; }
    updateInertia(b);
  }
  collide();
  for (Joint& j : joints) prepareJoint(j, h);
  if (grabBody >= 0) {
    grabR_ = qrot(rot(grabBody), grabLocal);
    grabE_ = sub(add(pos(grabBody), grabR_), grabTarget);
    double g = 1 / (h * (GRAB_D + h * GRAB_K)), k[6] = {g, 0, 0, g, 0, g};
    addPointK(k, im[grabBody], &iw[grabBody * 9], grabR_);
    invSym(k, grabK_);
  }
  warmStart();
  for (int it = 0; it < 2; it++) {
    for (Joint& j : joints) solveJoint(j, h, true);
    solveGrab(h);
    for (Contact& c : contacts) solveContact(c, h, true);
  }

  for (int b = 0; b < count; b++) {
    if (asleep(b)) continue;
    double *vv = &v[b * 3], *ww = &w[b * 3], *xx = &x[b * 3], *qq = &q[b * 4];
    double s = std::sqrt(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]);
    if (s > MAX_SPEED) { s = MAX_SPEED / s; vv[0] *= s; vv[1] *= s; vv[2] *= s; }
    s = std::sqrt(ww[0] * ww[0] + ww[1] * ww[1] + ww[2] * ww[2]);
    if (s > MAX_SPIN) { s = MAX_SPIN / s; ww[0] *= s; ww[1] *= s; ww[2] *= s; }
    xx[0] += vv[0] * h; xx[1] += vv[1] * h; xx[2] += vv[2] * h;
    double k = 0.5 * h;
    Q4 d = qmul({ww[0] * k, ww[1] * k, ww[2] * k, 0}, {qq[0], qq[1], qq[2], qq[3]});
    setRot(b, qnorm({qq[0] + d.x, qq[1] + d.y, qq[2] + d.z, qq[3] + d.w}));
  }

  for (Joint& j : joints) solveJoint(j, h, false);
  solveGrab(h);
  for (Contact& c : contacts) solveContact(c, h, false);

  for (Contact& c : contacts) {
    impulse[c.a] += c.jn;
    if (c.b >= 0) impulse[c.b] += c.jn;
  }
}

void World::tick(double dt) {
  for (int b = 0; b < count; b++) { impulse[b] = 0; touching[b] = 0; }
  tick_++;
  if (grabBody >= 0) wake(grabBody);
  findPairs(dt);
  for (Joint& j : joints) j.targetQ = qexp(qrot(j.frame, j.target));
  double h = dt / SUBSTEPS;
  for (int i = 0; i < SUBSTEPS; i++) substep(h);
  for (int b = 0; b < count; b++) {
    if (rest[b] < 0 || asleep(b)) continue;
    double motion = dot(vel(b), vel(b)) + 0.04 * dot(ang(b), ang(b));
    rest[b] = motion < STILL && b != grabBody ? rest[b] + dt : 0;
    if (asleep(b)) { rest[b] = 0; sleep(b); }
  }
}

}  // namespace op
