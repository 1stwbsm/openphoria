// Rigid bodies, joints with torque-limited motors, and contacts. The solver is
// sequential impulses with soft constraints and substeps ("TGS soft"): each
// substep solves once with position feedback, integrates, then solves again
// without it so that the feedback adds no energy.
#pragma once
#include <memory>
#include <vector>
#include "../../gp/math.hpp"

namespace op {

struct Joint {
  int a = 0, b = 0;      // parent and child body
  V3 la, lb;             // anchors relative to each centre of mass, body space
  Q4 frame;              // joint frame in body space
  double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  V3 target;             // rotation vector, joint frame
  double kp = 0, kd = 0, maxTorque = 0;
  // solver state
  double jp[3] = {0, 0, 0}, jm[3] = {0, 0, 0}, jl[3] = {0, 0, 0};
  int side[3] = {0, 0, 0};
  Q4 targetQ;
  V3 ra, rb, err, merr;
  double kinv[6], minv[6], gamma = 0, beta = 0;
  double ax[9], ak[3], ac[3];
};

struct Contact {
  int a, b, slot;        // b is -1 for static geometry; the normal points towards a
  V3 n, t, u, ra, rb;
  double sep, mu, kn, kt, ku, jn, jt, ju;
};

// A smooth round tube along a curve, hollow and open at both ends
struct Tube {
  std::vector<V3> at, along;  // points on the axis and the curve's derivative there, per step from point to point
  double radius, thick;
  // The nearest point of the axis and its direction; false beyond the ends
  bool nearest(V3 p, V3& center, V3& way) const;
};

struct Static {
  bool box;              // else a tube if it has one, else a plane
  V3 n; double d;        // plane: dot(n, p) = d
  V3 c; Q4 q; V3 half;   // box
  double mu;
  V3 lo, hi;             // around a box or tube, for rejecting it quickly
  std::shared_ptr<const Tube> tube;
  bool plane() const { return !box && !tube; }
};

// A sphere tested against static geometry. With `along`, against a box it is wherever between p - along and p + along
// the box is nearest, so that no edge fits in between the spheres of a limb.
struct Probe { int body; V3 p; double r; V3 along{0, 0, 0}; };
// Two capsules that may sink into each other by `slack`. Parts of one body are smooth and slide along each other.
struct Pair { int a, b; bool own = false, on = true; double slack = 0; };

struct Ground { double y; V3 n; bool hit; };

class World {
 public:
  static constexpr int SUBSTEPS = 4;
  static constexpr double SLEEP = 0.5;
  double gravity = 9.81;

  // bodies, structure of arrays
  int count = 0;
  std::vector<double> x, q, v, w;   // position (3), rotation (4), velocities (3)
  std::vector<double> im, il, iw;   // inverse mass; inverse inertia (9), body and world space
  std::vector<double> impulse;      // normal contact impulse in the last tick, N s
  std::vector<int> touching;        // contact with static geometry in the last tick
  std::vector<double> cap;          // collision capsule: two end points and a radius (7)
  std::vector<double> mu;
  std::vector<double> half;         // half sizes (3) of a body that is a box for other bodies; 0 for a capsule
  std::vector<double> rest;         // seconds without motion, or -1 for a body that never sleeps

  std::vector<Joint> joints;
  std::vector<Static> statics;
  std::vector<Probe> probes;
  std::vector<Pair> pairs;
  std::vector<Contact> contacts;

  int grabBody = -1;
  V3 grabLocal, grabTarget;

  int addBody(V3 pos, double mass, const double inertia[6], V3 capA, V3 capB, double radius, double friction);
  int addPlane(V3 normal, double d, double friction);
  int addBox(V3 center, Q4 rot, V3 half, double friction);
  int addTube(const std::vector<V3>& points, double radius, double thick, double friction);  // evenly spaced points
  void setBox(int b, V3 size) { half[b * 3] = size.x; half[b * 3 + 1] = size.y; half[b * 3 + 2] = size.z; resetContacts(); }

  // A sleeping body stays where it is, like static geometry, until something that moves touches it.
  // Whatever rests on it then wakes too, so that a pile does not hang in the air.
  bool asleep(int b) const { return rest[b] >= SLEEP; }
  void sleep(int b);                // now, and from here on whenever it comes to rest
  void wake(int b);
  double mass(int b) const { return 1 / (asleep(b) ? awakeIm_[b] : im[b]); }
  void truncate(int bodies, int numProbes, int numPairs);  // removes everything added after a mark
  void clearStatics() { statics.clear(); resetContacts(); }

  V3 pos(int b) const { return {x[b * 3], x[b * 3 + 1], x[b * 3 + 2]}; }
  Q4 rot(int b) const { return {q[b * 4], q[b * 4 + 1], q[b * 4 + 2], q[b * 4 + 3]}; }
  V3 vel(int b) const { return {v[b * 3], v[b * 3 + 1], v[b * 3 + 2]}; }
  V3 ang(int b) const { return {w[b * 3], w[b * 3 + 1], w[b * 3 + 2]}; }
  void setPos(int b, V3 p) { x[b * 3] = p.x; x[b * 3 + 1] = p.y; x[b * 3 + 2] = p.z; }
  void setRot(int b, Q4 r) { q[b * 4] = r.x; q[b * 4 + 1] = r.y; q[b * 4 + 2] = r.z; q[b * 4 + 3] = r.w; }
  void setVel(int b, V3 p) { v[b * 3] = p.x; v[b * 3 + 1] = p.y; v[b * 3 + 2] = p.z; }
  void setAng(int b, V3 p) { w[b * 3] = p.x; w[b * 3 + 1] = p.y; w[b * 3 + 2] = p.z; }

  void applyImpulse(int b, V3 point, V3 j);
  Ground groundAt(V3 from) const;   // highest static surface straight below a point
  void resetContacts();
  void resetJoints();
  void resetGrab() { for (double& j : grabJ_) j = 0; }
  void tick(double dt);
  void collidePairs(bool resting = false);  // resting: let every pair stay as close as it is now

 private:
  std::vector<Contact> previous_;   // of the substep before, both in the order of their slots
  size_t cursor_ = 0;
  std::vector<double> reach_, bound_, awakeIm_, spin_;  // spin: how fast the farthest point of each body turns, m/s
  double h_ = 0;
  std::vector<int> near_;           // what a body could touch now, and what each could touch during this tick
  std::vector<std::vector<int>> roomy_;
  std::vector<long> roomyTick_;
  std::vector<char> woken_;
  std::vector<int> close_;          // the pairs that could touch during this tick
  long tick_ = 0;
  double grabJ_[3] = {0, 0, 0}, grabK_[6] = {0, 0, 0, 0, 0, 0};
  V3 grabR_, grabE_;

  void updateInertia(int b);
  void collide();
  void findNear(int b);
  void findPairs(double dt);
  const Contact* before(int slot);
  double room(int a, int b) const;
  bool within(int a, int b, double room) const;
  double collideBox(int a, int b, int slot, double room, bool dry);
  void rouse();
  void addContact(int a, int b, int slot, V3 n, V3 point, double sep, double friction);
  void prepareJoint(Joint& j, double h);
  void warmStart();
  void solveJoint(Joint& j, double h, bool bias);
  void solveContact(Contact& c, double h, bool bias);
  void solveGrab(double h);
  void push(int b, V3 r, V3 j, double s);
  V3 pointVel(int b, V3 r) const;
  void substep(double h);
};

}  // namespace op
