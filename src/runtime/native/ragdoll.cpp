// Keep in step with ragdoll.js: same operations in the same order.
#include "ragdoll.hpp"

namespace op {

const int DOF_BONE[NUM_DOFS] = {ABDOMEN, ABDOMEN, ABDOMEN, CHEST, CHEST, CHEST, HEAD, HEAD, HEAD,
                                UPPER_ARM_L, UPPER_ARM_L, UPPER_ARM_L, FOREARM_L, UPPER_ARM_R, UPPER_ARM_R, UPPER_ARM_R, FOREARM_R,
                                THIGH_L, THIGH_L, THIGH_L, SHIN_L, FOOT_L, FOOT_L, THIGH_R, THIGH_R, THIGH_R, SHIN_R, FOOT_R, FOOT_R};
const int DOF_AXIS[NUM_DOFS] = {0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 0, 1, 2, 0, 0, 1, 2, 0, 0, 2, 0, 1, 2, 0, 0, 2};

namespace {

double& axis(V3& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }
double axis(const V3& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : v.z; }
bool isArm(int b) { return b >= UPPER_ARM_L && b <= HAND_R; }
int group(int b) { return b <= HEAD ? 0 : b <= HAND_R ? 1 : 2; }

// The capsules that meet other bodies are this much thicker than the bones, for clothes and armour.
double cover(int b) {
  switch (b) {
    case PELVIS: return 1.25;
    case ABDOMEN: return 1.0;
    case CHEST: return 1.08;
    case HEAD: case HAND_L: case HAND_R: return 1.1;
    case FOOT_L: case FOOT_R: return 2.2;
    default: return 1.18;
  }
}

}  // namespace

Ragdoll::Ragdoll(Rig r, std::shared_ptr<const Model> m, Ragdoll* other) : Ragdoll(std::move(r), std::move(m), other ? other->shared_ : std::make_shared<Shared>()) {}

Ragdoll::~Ragdoll() {
  std::vector<Ragdoll*>& crew = shared_->crew;
  for (size_t i = 0; i < crew.size(); i++) if (crew[i] == this) { crew.erase(crew.begin() + (long)i); break; }
}

Ragdoll::Ragdoll(Rig r, std::shared_ptr<const Model> m, std::shared_ptr<Shared> shared)
    : rig(std::move(r)), model(std::move(m)), world(shared->world), shared_(std::move(shared)), first_(world.count), joint0_((int)world.joints.size()) {
  if (world.count != shared_->bodies) throw std::runtime_error("add balls after the last ragdoll");
  const Skeleton& s = rig.skel;
  for (int b = 0; b < NUM_BONES; b++) {
    const BoneDef& d = s.bones[b];
    V3 tip = sub(d.tip, d.pos);
    double length = len(tip), rad = d.radius, m = d.mass * s.mass;
    bool foot = b == FOOT_L || b == FOOT_R;
    com_[b] = mul(tip, foot ? 0.35 : 0.5);
    V3 c = com_[b], ca, cb;
    double wide = 0;
    if (b == PELVIS || b == CHEST) wide = rad * 0.55;
    if (b == ABDOMEN) wide = rad * 0.35;
    if (wide > 0) { ca = {-wide, 0, 0}; cb = {wide, 0, 0}; }
    else if (b == HEAD) { ca = sub(mul(tip, 0.5), c); cb = sub(mul(tip, 1 - rad / length), c); }
    else if (foot) { double y = tip.y + rad * cover(b); ca = sub({0, y, -0.25 * length}, c); cb = sub({tip.x, y, tip.z - rad}, c); }
    else { double e = rad < length * 0.5 ? rad / length : 0.5; ca = sub(mul(tip, e * 0.5), c); cb = sub(mul(tip, 1 - e), c); }

    // a solid cylinder along the bone; the floor on the thin axis keeps the solver well conditioned
    double perp = m * (3 * rad * rad + length * length) / 12, axial = 0.5 * m * rad * rad;
    if (wide > 0) { axial = m * ((rad + wide) * (rad + wide) + rad * rad) / 4; perp = axial * 0.9; }
    if (axial < perp * 0.4) axial = perp * 0.4;
    V3 u = norm(tip);
    double e = axial - perp;
    double inertia[6] = {perp + e * u.x * u.x, e * u.x * u.y, e * u.x * u.z, perp + e * u.y * u.y, e * u.y * u.z, perp + e * u.z * u.z};
    world.addBody(add(d.pos, c), m, inertia, ca, cb, rad * cover(b), b == HAND_L || b == HAND_R || foot ? 1.0 : 0.7);
    mass_ += m;

    if (foot) {
      double sr = 0.02, z0 = -0.3 * length, z1 = tip.z - sr, y = -d.pos.y + sr, hw = 0.24 * length;
      world.probes.push_back({first_ + b, sub({-hw * 0.7, y, z0}, c), sr});
      world.probes.push_back({first_ + b, sub({hw * 0.7, y, z0}, c), sr});
      world.probes.push_back({first_ + b, sub({tip.x - hw, y, z1}, c), sr});
      world.probes.push_back({first_ + b, sub({tip.x + hw, y, z1}, c), sr});
      world.probes.push_back({first_ + b, sub(V3{0, 0, 0}, c), d.pos.y * 0.5});
    } else {
      int n = wide > 0 || b == HEAD || b == HAND_L || b == HAND_R ? 2 : 3;
      for (int i = 0; i < n; i++) world.probes.push_back({first_ + b, lerp(ca, cb, i / (n - 1.0)), rad, n == 3 && i == 1 ? mul(sub(cb, ca), 0.5) : V3{0, 0, 0}});
    }
  }
  for (int b = 1; b < NUM_BONES; b++) {
    const BoneDef& d = s.bones[b];
    Joint j;
    j.a = first_ + d.parent; j.b = first_ + b;
    j.la = sub(sub(d.pos, s.bones[d.parent].pos), com_[d.parent]);
    j.lb = mul(com_[b], -1);
    if (isArm(b)) {
      // rotate the frame about Z by the reference angle of the arm, so that the bone lies on -Y
      double sg = b <= HAND_L ? 1 : -1, k = 0.3826834323650898, c = 0.9238795325112867;
      j.frame = {0, 0, sg * k, c};
    }
    for (int i = 0; i < 3; i++) { j.lo[i] = axis(d.min, i); j.hi[i] = axis(d.max, i); }
    world.joints.push_back(j);
  }
  // no part passes through another, except where two are joined
  pair0_ = (int)world.pairs.size();
  for (int a = 0; a < NUM_BONES; a++) for (int b = a + 1; b < NUM_BONES; b++) if (s.bones[b].parent != a) world.pairs.push_back({first_ + a, first_ + b, true});
  pair1_ = (int)world.pairs.size();
  for (int o = 0; o < first_; o++) for (int b = 0; b < NUM_BONES; b++) world.pairs.push_back({first_ + b, o});
  shared_->bodies = world.count;
  shared_->probes = (int)world.probes.size();
  shared_->pairs = (int)world.pairs.size();
  shared_->crew.push_back(this);
  world.resetContacts();

  V3 pv[NUM_BONES];
  Q4 rt[NUM_BONES];
  restPose(pv, rt);
  stand_ = pv[PELVIS].y;
  headStand_ = add(pv[HEAD], qrot(rt[HEAD], sub(s.bones[HEAD].tip, s.bones[HEAD].pos))).y;
  leg_ = stand_;
  vscale_ = std::sqrt(9.81 * leg_);
  tscale_ = std::sqrt(leg_ / 9.81);
  auto dist = [&](int a, int b) { return len(sub(s.bones[a].pos, s.bones[b].pos)); };
  shape_[0] = (stand_ / headStand_ - 0.55) * 10;
  shape_[1] = ((dist(UPPER_ARM_L, FOREARM_L) + dist(FOREARM_L, HAND_L)) / headStand_ - 0.31) * 10;
  shape_[2] = (dist(UPPER_ARM_L, UPPER_ARM_R) / headStand_ - 0.21) * 10;
  shape_[3] = (len(sub(s.bones[FOOT_L].tip, s.bones[FOOT_L].pos)) / headStand_ - 0.1) * 10;
  reset({0, 0, 0}, 0);
  // its own parts may stay as close as they are now; it may overlap with others here, who it has yet to be moved away from
  std::vector<Pair> others = world.pairs;
  world.collidePairs(true);
  for (int i = 0; i < (int)others.size(); i++) if (i < pair0_ || i >= pair1_) world.pairs[i].slack = others[i].slack;
}

void Ragdoll::restPose(V3* pv, Q4* rt) const {
  const Skeleton& s = rig.skel;
  pv[0] = s.bones[0].pos;
  rt[0] = {0, 0, 0, 1};
  for (int b = 1; b < NUM_BONES; b++) {
    int p = s.bones[b].parent;
    pv[b] = add(pv[p], qrot(rt[p], sub(s.bones[b].pos, s.bones[p].pos)));
    rt[b] = qnorm(qmul(rt[p], qexp(qrot(world.joints[joint0_ + b - 1].frame, s.bones[b].rest))));
  }
  // the bent knees lower the pelvis: put the lower ankle back at its height
  double drop = pv[FOOT_L].y - s.bones[FOOT_L].pos.y, other = pv[FOOT_R].y - s.bones[FOOT_R].pos.y;
  if (other < drop) drop = other;
  for (int b = 0; b < NUM_BONES; b++) pv[b].y -= drop;
}

void Ragdoll::reset(V3 feet, double yaw) {
  V3 pv[NUM_BONES];
  Q4 rt[NUM_BONES];
  restPose(pv, rt);
  double s, c;
  sincos(yaw * 0.5, s, c);
  Q4 turn{0, s, 0, c};
  for (int b = 0; b < NUM_BONES; b++) { pv[b] = add(qrot(turn, pv[b]), feet); rt[b] = qmul(turn, rt[b]); }
  setPose(pv, rt, nullptr, nullptr);
}

void Ragdoll::setPose(const V3* pv, const Q4* rt, const V3* vel, const V3* ang) {
  const Skeleton& s = rig.skel;
  V3 p[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) {
    // rebuild positions from the pelvis outwards so that the joints start closed
    int a = s.bones[b].parent;
    p[b] = b == 0 ? pv[0] : add(p[a], qrot(rt[a], sub(s.bones[b].pos, s.bones[a].pos)));
    V3 c = qrot(rt[b], com_[b]), w = ang ? ang[b] : V3{0, 0, 0};
    world.setPos(first_ + b, add(p[b], c));
    world.setRot(first_ + b, qnorm(rt[b]));
    world.setAng(first_ + b, w);
    world.setVel(first_ + b, vel ? add(vel[b], cross(w, c)) : V3{0, 0, 0});
    goal_[b] = s.bones[b].rest;
    target_[b] = s.bones[b].rest;
  }
  for (int i = 0; i < NUM_ACTIONS; i++) action_[i] = 0;
  tangle(false);
  world.resetContacts();
  world.resetJoints();
  for (int b = 0; b < world.count; b++) { world.touching[b] = 0; world.impulse[b] = 0; }
  world.grabBody = -1;
  mode = Mode::Balance;
  if (shared_->crew.size() == 1) { shared_->time = 0; shared_->ticks = 0; }
  tone_ = 1; calm_ = 0; wait_ = 0;
  hitDir_ = {0, 0, 0};
  guardBone_ = -1; guardTime_ = 0; guardWeight_ = 0;
  updateMode();
  remember();
}

void Ragdoll::setPoseFromNodes(const M4* now, const M4* before, double dt) {
  V3 pv[NUM_BONES], p0[NUM_BONES], vel[NUM_BONES], ang[NUM_BONES];
  Q4 rt[NUM_BONES], r0[NUM_BONES];
  rig.fromNodes(now, pv, rt);
  if (!before || dt <= 0) { setPose(pv, rt, nullptr, nullptr); return; }
  rig.fromNodes(before, p0, r0);
  double k = 1 / dt;
  for (int b = 0; b < NUM_BONES; b++) {
    vel[b] = mul(sub(pv[b], p0[b]), k);
    ang[b] = mul(qlog(qmul(rt[b], qconj(r0[b]))), k);
  }
  setPose(pv, rt, vel, ang);
}

void Ragdoll::remember() {
  prevX_ = world.x;
  prevQ_ = world.q;
}

V3 Ragdoll::centerOfMass() const {
  V3 c;
  for (int b = 0; b < NUM_BONES; b++) c = mad(c, world.pos(first_ + b), 1 / world.im[first_ + b]);
  return mul(c, 1 / mass_);
}

V3 Ragdoll::comVelocity() const {
  V3 c;
  for (int b = 0; b < NUM_BONES; b++) c = mad(c, world.vel(first_ + b), 1 / world.im[first_ + b]);
  return mul(c, 1 / mass_);
}

double Ragdoll::pelvisHeight() const {
  V3 p = pivot(PELVIS);
  return p.y - world.groundAt(p).y;
}

V3 Ragdoll::jointAngles(int b) const {
  const Joint& j = world.joints[joint0_ + b - 1];
  return qrotInv(j.frame, qlog(qmul(qconj(world.rot(j.a)), world.rot(j.b))));
}

void Ragdoll::observe(double* o) const {
  int n = 0;
  auto put = [&](double v) { o[n++] = v; };
  auto put3 = [&](V3 v) { o[n++] = v.x; o[n++] = v.y; o[n++] = v.z; };
  Q4 qp = world.rot(first_ + PELVIS), head = qyaw(qp);
  auto local = [&](V3 v) { return qrotInv(head, v); };
  double il = 1 / leg_, iv = 1 / vscale_;
  V3 pp = pivot(PELVIS), com = centerOfMass(), cv = comVelocity();
  Ground g = world.groundAt(pp);
  V3 gn = local(g.n), tipHead = add(pivot(HEAD), qrot(world.rot(first_ + HEAD), sub(rig.skel.bones[HEAD].tip, rig.skel.bones[HEAD].pos)));

  put3(qrotInv(qp, {0, 1, 0}));
  put((pp.y - g.y) / stand_);
  put((tipHead.y - g.y) / headStand_);
  put(gn.x); put(gn.z);
  put3(mul(local(cv), iv));
  put3(mul(local(world.ang(first_ + PELVIS)), tscale_));
  put3(local(qrot(world.rot(first_ + CHEST), {0, 1, 0})));
  for (int f : {FOOT_L, FOOT_R}) {
    put3(mul(local(sub(world.pos(first_ + f), com)), il));
    put3(mul(local(world.vel(first_ + f)), iv));
    put(world.touching[first_ + f] ? 1 : 0);
  }
  for (int h : {HAND_L, HAND_R}) {
    put3(mul(local(sub(world.pos(first_ + h), com)), il));
    put(world.touching[first_ + h] ? 1 : 0);
  }
  V3 ang[NUM_BONES], rate[NUM_BONES];
  for (int b = 1; b < NUM_BONES; b++) {
    const Joint& j = world.joints[joint0_ + b - 1];
    ang[b] = sub(jointAngles(b), rig.skel.bones[b].rest);
    rate[b] = qrotInv(j.frame, qrotInv(world.rot(j.a), sub(world.ang(j.b), world.ang(j.a))));
  }
  for (int i = 0; i < NUM_DOFS; i++) put(axis(ang[DOF_BONE[i]], DOF_AXIS[i]));
  for (int i = 0; i < NUM_DOFS; i++) put(axis(rate[DOF_BONE[i]], DOF_AXIS[i]) * tscale_);
  for (int i = 0; i < NUM_ACTIONS; i++) put(action_[i]);
  put(strength);
  put3(local(hitDir_));
  put(guardArm_ == 0 ? guardWeight_ : 0);
  put(guardArm_ == 1 ? guardWeight_ : 0);
  for (int i = 0; i < 4; i++) put(shape_[i]);
}

void Ragdoll::act(const double* a) {
  for (int i = 0; i < NUM_ACTIONS; i++) action_[i] = a[i];
  for (int b = 1; b < NUM_BONES; b++) goal_[b] = rig.skel.bones[b].rest;
  for (int i = 0; i < NUM_DOFS; i++) {
    const BoneDef& d = rig.skel.bones[DOF_BONE[i]];
    double& g = axis(goal_[DOF_BONE[i]], DOF_AXIS[i]);
    g = clamp(g + a[i], axis(d.min, DOF_AXIS[i]), axis(d.max, DOF_AXIS[i]));
  }
}

void Ragdoll::control() {
  if (!model || mode == Mode::Down) return;  // once down: relax from the last pose
  const Net* net = model->find(mode == Mode::Balance ? "balance" : mode == Mode::Rise ? "rise" : "fall");
  if (!net) return;
  double o[NUM_OBS], a[NUM_ACTIONS];
  observe(o);
  net->forward(o, a);
  act(a);
}

void Ragdoll::reach(int up, V3 goal, V3& turn, V3& fold) const {
  int fore = up + 1, hand = up + 2;
  const Skeleton& s = rig.skel;
  V3 d = qrotInv(world.joints[joint0_ + up - 1].frame, qrotInv(world.rot(first_ + CHEST), sub(goal, pivot(up))));
  double l1 = len(sub(s.bones[fore].pos, s.bones[up].pos));
  double l2 = len(sub(s.bones[hand].pos, s.bones[fore].pos)) + len(sub(s.bones[hand].tip, s.bones[hand].pos)) * 0.6;
  double r = clamp(len(d), 0.35 * (l1 + l2), 0.98 * (l1 + l2));
  double flex = PI - acosd((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2)), sn, cs;
  sincos(flex, sn, cs);
  V3 wrist{0, -l1 - l2 * cs, l2 * sn};
  turn = qlog(qarc(norm(wrist), norm(d)));
  const BoneDef &bu = s.bones[up], &bf = s.bones[fore];
  turn = {clamp(turn.x, bu.min.x, bu.max.x), clamp(turn.y, bu.min.y, bu.max.y), clamp(turn.z, bu.min.z, bu.max.z)};
  fold = {clamp(-flex, bf.min.x, bf.max.x), 0, 0};
}

void Ragdoll::guard(V3* target) {
  bool want = guardTime_ > 0 && mode == Mode::Balance;
  guardTime_ -= DT;
  guardWeight_ = clamp(guardWeight_ + (want ? DT / 0.12 : -DT / 0.35), 0, 1);
  if (guardWeight_ <= 0 || guardBone_ < 0) return;
  int up = guardArm_ == 0 ? UPPER_ARM_L : UPPER_ARM_R;
  V3 turn, fold;
  reach(up, add(world.pos(first_ + guardBone_), qrot(world.rot(first_ + guardBone_), guardPoint_)), turn, fold);
  target[up] = lerp(target[up], turn, guardWeight_);
  target[up + 1] = lerp(target[up + 1], fold, guardWeight_);
}

void Ragdoll::updateMode() {
  double h = pelvisHeight() / stand_;
  double up = qrot(world.rot(first_ + CHEST), {0, 1, 0}).y, hip = qrot(world.rot(first_ + PELVIS), {0, 1, 0}).y;
  double speed = len(comVelocity()) / vscale_;
  if (mode == Mode::Balance) {
    // or dropping from high up, however upright
    if (h < 0.65 || up < 0.45 || hip < 0.45 || comVelocity().y < -5 * vscale_) { mode = Mode::Fall; calm_ = 0; }
  } else if (h > 0.88 && up > 0.85 && hip > 0.85 && speed < 4) {
    mode = Mode::Balance;
    tangle(false);
  } else if (mode == Mode::Fall) {
    calm_ = speed < 0.08 && h < 0.5 ? calm_ + DT : 0;
    if (calm_ > 0.6) { mode = Mode::Down; wait_ = 0; }
  } else if (speed > (mode == Mode::Down ? 0.35 : 0.9)) {
    mode = Mode::Fall; calm_ = 0;
  } else {
    // after a moment on the ground try to get up; give up for a while when it takes too long
    wait_ += DT;
    if (mode == Mode::Down) { if (wait_ > 0.7 && strength > 0.3 && model && model->find("rise")) { mode = Mode::Rise; wait_ = 0; } }
    else if (wait_ > 8 || strength <= 0.3) { if (wait_ > 8) tangle(true); mode = Mode::Down; wait_ = 0; }
  }
  // once down the body relaxes instead of holding a pose
  double want = mode == Mode::Down ? 0.03 : mode == Mode::Fall ? 0.4 : 1, rate = mode == Mode::Down ? 0.8 * DT : 4 * DT;
  tone_ = clamp(want, tone_ - rate, tone_ + rate);
}

// Limbs that are caught under each other after a failed attempt to get up may slip through until it stands.
void Ragdoll::tangle(bool caught) {
  for (int i = pair0_; i < pair1_; i++) world.pairs[i].on = !caught;
}

void Ragdoll::tick() {
  drive();
  world.tick(DT);
  shared_->ticks++;
  settle();
}

void Ragdoll::drive() {
  V3 target[NUM_BONES];
  for (int b = 1; b < NUM_BONES; b++) {
    V3 g = goal_[b];
    // a falling body tucks its legs, one more than the other
    double tuck = mode != Mode::Fall ? 0 : b == THIGH_L ? -0.54 : b == SHIN_L ? 0.84 : b == THIGH_R ? -0.3 : b == SHIN_R ? 0.54 : 0;
    if (tuck != 0) g.x = clamp(g.x + tuck, rig.skel.bones[b].min.x, rig.skel.bones[b].max.x);
    target_[b] = lerp(target_[b], g, 0.6);
    target[b] = target_[b];
  }
  guard(target);
  for (int b = 1; b < NUM_BONES; b++) {
    const BoneDef& d = rig.skel.bones[b];
    Joint& j = world.joints[joint0_ + b - 1];
    double s = strength * tone_, gain = clamp(1 + action_[NUM_DOFS + group(b)], 0.2, 1.6);
    j.target = target[b];
    j.kp = d.stiffness * s * gain;
    // less damping lets limbs whip and swing
    double swing = mode == Mode::Fall ? 0.25 : mode != Mode::Balance || group(b) == 2 ? 1 : group(b) == 1 ? 0.3 : 0.6;
    j.kd = d.stiffness * (0.012 + 0.08 * s * gain) * swing;
    j.maxTorque = d.torque * (0.05 + 0.95 * s);
  }
}

void Ragdoll::settle() {
  hitDir_ = mul(hitDir_, 0.92);
  updateMode();
}

void Ragdoll::step(double dt) {
  double& time = shared_->time;
  const std::vector<Ragdoll*>& crew = shared_->crew;
  if (dt > 0) time += dt < 0.25 ? dt : 0.25;  // ignores NaN
  while (time >= DT) {
    time -= DT;
    for (Ragdoll* r : crew) r->remember();
    if (shared_->ticks % 2 == 0) for (Ragdoll* r : crew) r->control();
    for (Ragdoll* r : crew) r->drive();
    world.tick(DT);
    shared_->ticks++;
    for (Ragdoll* r : crew) r->settle();
  }
  for (Ragdoll* r : crew)
    for (Ball& b : r->balls) {
      int i = b.body * 3;
      b.pos = lerp({r->prevX_[i], r->prevX_[i + 1], r->prevX_[i + 2]}, world.pos(b.body), time / DT);
    }
}

void Ragdoll::hit(int bone, V3 point, V3 j) {
  world.applyImpulse(first_ + bone, point, j);
  double k = 1 / (mass_ * vscale_);
  hitDir_ = mad(hitDir_, j, k);
  if (len(j) * k < 0.08 || mode != Mode::Balance) return;
  // guard the torso, head, hips and thighs, with the nearer arm
  if (isArm(bone) || bone == SHIN_L || bone == SHIN_R || bone == FOOT_L || bone == FOOT_R) return;
  guardBone_ = bone;
  guardPoint_ = qrotInv(world.rot(first_ + bone), sub(point, world.pos(first_ + bone)));
  if (guardWeight_ <= 0) guardArm_ = len(sub(point, pivot(UPPER_ARM_L))) <= len(sub(point, pivot(UPPER_ARM_R))) ? 0 : 1;
  guardTime_ = 0.9;
}

RayHit Ragdoll::raycast(V3 origin, V3 dir) const {
  dir = norm(dir);
  RayHit best;
  for (int b = 0; b < NUM_BONES; b++) {
    const double* c = &world.cap[(first_ + b) * 7];
    V3 a = add(world.pos(first_ + b), qrot(world.rot(first_ + b), {c[0], c[1], c[2]})), e = add(world.pos(first_ + b), qrot(world.rot(first_ + b), {c[3], c[4], c[5]}));
    V3 ab = sub(e, a);
    double t = 0, l2 = dot(ab, ab);
    for (int i = 0; i < 64; i++) {  // sphere tracing
      V3 p = sub(mad(origin, dir, t), a);
      double u = l2 > 1e-12 ? clamp(dot(p, ab) / l2, 0, 1) : 0, d = len(mad(p, ab, -u)) - c[6];
      if (d < 1e-3) {
        if (best.bone < 0 || t < best.distance) best = {b, mad(origin, dir, t), t};
        break;
      }
      t += d;
      if (t > 1000) break;
    }
  }
  return best;
}

void Ragdoll::grab(int bone, V3 point) {
  world.resetGrab();
  world.grabBody = first_ + bone;
  world.grabLocal = qrotInv(world.rot(first_ + bone), sub(point, world.pos(first_ + bone)));
  world.grabTarget = point;
}

int Ragdoll::addBall(V3 p, V3 vel, double radius, double mass) {
  double i = 0.4 * mass * radius * radius, inertia[6] = {i, 0, 0, i, 0, i};
  int id = world.addBody(p, mass, inertia, {0, 0, 0}, {0, 0, 0}, radius, 0.6);
  world.setVel(id, vel);
  world.probes.push_back({id, {0, 0, 0}, radius});
  for (int b = 0; b < id; b++) world.pairs.push_back({id, b});
  world.resetContacts();
  balls.push_back({p, radius, id});
  prevX_.resize((size_t)id * 3);
  prevQ_.resize((size_t)id * 4);
  for (int k = 0; k < 3; k++) prevX_.push_back(world.x[id * 3 + k]);
  for (int k = 0; k < 4; k++) prevQ_.push_back(world.q[id * 4 + k]);
  return id;
}

void Ragdoll::removeBalls() {
  for (Ragdoll* r : shared_->crew) r->balls.clear();
  world.truncate(shared_->bodies, shared_->probes, shared_->pairs);
  prevX_.resize((size_t)world.count * 3);
  prevQ_.resize((size_t)world.count * 4);
}

void Ragdoll::nodes(M4* out) const {
  V3 pv[NUM_BONES];
  Q4 rt[NUM_BONES];
  double t = shared_->time / DT;
  for (int b = 0; b < NUM_BONES; b++) {
    const double *pq = &prevQ_[(first_ + b) * 4], *px = &prevX_[(first_ + b) * 3];
    Q4 q0{pq[0], pq[1], pq[2], pq[3]}, q1 = world.rot(first_ + b);
    double s = q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w < 0 ? -t : t, k = 1 - t;
    rt[b] = qnorm({q0.x * k + q1.x * s, q0.y * k + q1.y * s, q0.z * k + q1.z * s, q0.w * k + q1.w * s});
    V3 x = lerp({px[0], px[1], px[2]}, world.pos(first_ + b), t);
    pv[b] = sub(x, qrot(rt[b], com_[b]));
  }
  rig.toNodes(pv, rt, out);
}

}  // namespace op
