// Training environments: the shipped runtime plus random bodies, pushes and rewards.
#pragma once
#include "../runtime/native/ragdoll.hpp"
#include "ppo.hpp"

namespace op {

// What the networks' [-1, 1] outputs mean, in radians from rest (and relative tone).
enum class Stage { Balance, Fall, Rise };

inline std::vector<float> actionScale(Stage stage) {
  bool fall = stage != Stage::Balance, rise = stage == Stage::Rise;  // rising takes the whole range of the legs
  std::vector<float> s(NUM_ACTIONS);
  for (int i = 0; i < NUM_DOFS; i++) {
    int b = DOF_BONE[i], ax = DOF_AXIS[i];
    if (b == ABDOMEN || b == CHEST) s[i] = rise ? 0.6f : 0.4f;
    else if (b == HEAD) s[i] = 0.5f;
    else if (b == UPPER_ARM_L || b == UPPER_ARM_R) s[i] = fall ? (ax == 1 ? 0.8f : 2.0f) : (ax == 1 ? 0.4f : 1.3f);
    else if (b == FOREARM_L || b == FOREARM_R) s[i] = fall ? 1.8f : 1.2f;
    else if (b == FOOT_L || b == FOOT_R) s[i] = ax == 0 ? (rise ? 0.8f : 0.6f) : 0.3f;
    else if (b == SHIN_L || b == SHIN_R) s[i] = rise ? 2.2f : 1.4f;
    else s[i] = ax == 0 ? (rise ? 2.0f : 1.4f) : rise ? 0.8f : 0.6f;
  }
  for (int i = NUM_DOFS; i < NUM_ACTIONS; i++) s[i] = 0.5f;
  if (stage == Stage::Balance) { s[NUM_DOFS] = 0.65f; s[NUM_DOFS + 1] = 0.8f; }  // the torso may go loose, and the arms limp
  return s;
}

// Reflection across the character's X axis, matching Ragdoll::observe and act.
inline Mirror actionMirror() {
  Mirror m;
  for (int i = 0; i < NUM_ACTIONS; i++) {
    int j = i;
    if (i < NUM_DOFS) {
      auto other = [](int b) { return b >= UPPER_ARM_L && b <= HAND_L ? b + 3 : b >= UPPER_ARM_R && b <= HAND_R ? b - 3 : b >= THIGH_L && b <= FOOT_L ? b + 3 : b >= THIGH_R ? b - 3 : b; };
      for (int k = 0; k < NUM_DOFS; k++) if (DOF_BONE[k] == other(DOF_BONE[i]) && DOF_AXIS[k] == DOF_AXIS[i]) j = k;
    }
    m.index.push_back(j);
    m.sign.push_back(i < NUM_DOFS && DOF_AXIS[i] != 0 ? -1.f : 1.f);
  }
  return m;
}
inline Mirror observationMirror() {
  Mirror m;
  auto same = [&](std::initializer_list<int> signs) { for (int s : signs) { m.index.push_back((int)m.index.size()); m.sign.push_back((float)s); } };
  auto swapped = [&](std::initializer_list<int> signs) {  // left block then right block
    int n = (int)signs.size(), base = (int)m.index.size();
    for (int side = 0; side < 2; side++) { int k = 0; for (int s : signs) { m.index.push_back(base + (1 - side) * n + k++); m.sign.push_back((float)s); } }
  };
  const std::initializer_list<int> vec = {-1, 1, 1}, axial = {1, -1, -1};
  same(vec); same({1, 1}); same({-1, 1}); same(vec); same(axial); same(vec);
  swapped({-1, 1, 1, -1, 1, 1, 1});
  swapped({-1, 1, 1, 1});
  Mirror a = actionMirror();
  for (int n : {NUM_DOFS, NUM_DOFS, NUM_ACTIONS}) {
    int base = (int)m.index.size();
    for (int i = 0; i < n; i++) { m.index.push_back(base + a.index[i]); m.sign.push_back(a.sign[i]); }
  }
  same({1}); same(vec); swapped({1}); same({1, 1, 1, 1});
  return m;
}

// A random but plausible body: every length, width and mass varies.
inline Skeleton randomBody(const Skeleton& base, Rng& r, double amount) {
  Skeleton s = base;
  double legs = 1 + amount * r.range(-.2, .2), arms = 1 + amount * r.range(-.2, .2), trunk = 1 + amount * r.range(-.15, .15);
  double width = 1 + amount * r.range(-.2, .25), feet = 1 + amount * r.range(-.15, .2), girth = 1 + amount * r.range(-.2, .3);
  double head = 1 + amount * r.range(-.1, .3), size = 1 + amount * r.range(-.2, .2);
  auto scaleOf = [&](int b) -> V3 {  // of the offset from the parent
    if (b == PELVIS) return {1, 1, 1};
    if (b <= HEAD) return {1, trunk, 1};
    if (b == UPPER_ARM_L || b == UPPER_ARM_R) return {width, trunk, 1};
    if (b <= HAND_R) return {arms, arms, arms};
    if (b == THIGH_L || b == THIGH_R) return {width, 1, 1};
    return {legs, legs, legs};
  };
  for (int b = 0; b < NUM_BONES; b++) {
    const BoneDef& o = base.bones[b];
    BoneDef& d = s.bones[b];
    V3 tip = sub(o.tip, o.pos), k = b <= CHEST ? V3{1, trunk, 1} : b == HEAD ? V3{head, head, head} : b <= HAND_R ? V3{arms, arms, arms}
                                    : (b == FOOT_L || b == FOOT_R) ? V3{feet, 1, feet} : V3{legs, legs, legs};
    if (b > 0) { V3 off = sub(o.pos, base.bones[o.parent].pos), f = scaleOf(b); d.pos = add(s.bones[o.parent].pos, {off.x * f.x, off.y * f.y, off.z * f.z}); }
    d.tip = add(d.pos, {tip.x * k.x, tip.y * k.y, tip.z * k.z});
    if (b != FOOT_L && b != FOOT_R) d.radius = o.radius * (b == HEAD ? head : girth);
    d.mass = o.mass * (1 + amount * r.range(-.2, .2));
  }
  double drop = s.bones[FOOT_L].pos.y - base.bones[FOOT_L].pos.y;
  for (BoneDef& d : s.bones) { d.pos.y -= drop; d.tip.y -= drop; }
  // whole-body size; strength grows with weight and leverage
  double total = 0;
  for (BoneDef& d : s.bones) { d.pos = mul(d.pos, size); d.tip = mul(d.tip, size); d.radius *= size; total += d.mass; }
  s.height = s.bones[HEAD].tip.y;
  double k = s.height / base.height, mass = base.mass * k * k * k * (1 + amount * r.range(-.2, .3));
  for (int b = 0; b < NUM_BONES; b++) {
    s.bones[b].mass /= total;
    double f = mass / base.mass * k * (1 + amount * r.range(-.12, .12));
    s.bones[b].stiffness *= f;
    s.bones[b].torque *= f;
  }
  s.mass = mass;
  return s;
}

struct EnvOptions {
  Stage stage = Stage::Balance;
  double push = 1;         // scale of the disturbances, raised during training
  double variety = 1;      // of body shapes
  std::shared_ptr<const Model> balance;  // what drives the body until it falls
};

class RagdollEnv : public Env {
 public:
  RagdollEnv(const RigMap& map, std::shared_ptr<const EnvOptions> opt, unsigned seed) : map_(map), opt_(std::move(opt)), rng_(seed * 2654435761u + 77) {
    scale_ = actionScale(opt_->stage);
  }

  void reset() override {
    if (rise()) lieDown();
    else do begin(); while (fall() && !runUntilFall());
    // a random first length keeps the environments from all ending together
    steps_ = first_ ? (int)rng_.range(0, fall() ? 70 : rise() ? 200 : 340) : 0;
    first_ = false;
    std::fill(prev_, prev_ + NUM_ACTIONS, 0.0);
    headY_ = headHeight();
  }

  void observe(float* o) override {
    double d[NUM_OBS];
    rd_->observe(d);
    for (int i = 0; i < NUM_OBS; i++) o[i] = (float)d[i];
  }

  Step step(const float* a) override {
    double act[NUM_ACTIONS];
    for (int i = 0; i < NUM_ACTIONS; i++) act[i] = (double)a[i] * scale_[i];
    rd_->act(act);
    float r = fall() ? fallStep(a) : rise() ? riseStep(a) : balanceStep(a);
    for (int i = 0; i < NUM_ACTIONS; i++) prev_[i] = a[i];
    steps_++;
    if (fall()) return {r, false, steps_ >= 75};
    if (rise()) return {r, risen_, !risen_ && steps_ >= 225};
    bool down = rd_->mode != Mode::Balance;
    return {down ? r - 5 : r, down, !down && steps_ >= 360};
  }

  Ragdoll& ragdoll() { return *rd_; }

 private:
  RigMap map_;
  std::shared_ptr<const EnvOptions> opt_;
  Rng rng_;
  std::vector<float> scale_;
  std::unique_ptr<Ragdoll> rd_;
  double prev_[NUM_ACTIONS] = {};
  bool first_ = true;
  int steps_ = 0, nextPush_ = 0, pushTicks_ = 0, pushBone_ = 0;
  V3 pushStep_, pushLocal_, anchor_;
  double headY_ = 0;
  bool risen_ = false;

  bool fall() const { return opt_->stage == Stage::Fall; }
  bool rise() const { return opt_->stage == Stage::Rise; }

  double headHeight() const {
    V3 p = rd_->world.pos(HEAD);
    return p.y - rd_->world.groundAt(p).y;
  }

  void begin() {
    RigMap m = map_;
    if (rng_.uni() < 0.85) m.skel = randomBody(map_.skel, rng_, opt_->variety);
    rd_ = std::make_unique<Ragdoll>(Rig::fromMap(m), nullptr);
    double yaw = rng_.range(-PI, PI), tilt = rng_.uni() < 0.4 ? rng_.range(0, 0.14) : 0, dir = rng_.range(-PI, PI), s, c, st, ct;
    sincos(dir, s, c);
    sincos(tilt, st, ct);
    rd_->world.addPlane({s * st, ct, c * st}, 0, rng_.range(0.6, 1.1));
    if (rng_.uni() < 0.25) {  // uneven ground
      for (int i = 0; i < 5; i++) {
        double h = rng_.range(0.01, 0.07);
        rd_->world.addBox({rng_.range(-1.5, 1.5), h * 0.5 - 0.1, rng_.range(-1.5, 1.5)}, qexp({0, rng_.range(-PI, PI), 0}), {rng_.range(.2, .6), h * 0.5 + 0.1, rng_.range(.2, .6)}, 0.9);
      }
    }
    rd_->strength = rng_.uni() < 0.6 ? 1 : rng_.range(0.6, 1);
    // stand on whatever is under the feet, in a disturbed pose
    double g = -1e9;
    for (int i = 0; i < 9; i++) { V3 p{(i % 3 - 1) * 0.15, 3, (i / 3 - 1) * 0.15}; double y = rd_->world.groundAt(p).y; if (y > g) g = y; }
    rd_->reset({0, g + 0.005, 0}, yaw);
    double noise = rng_.uni() < 0.3 ? 0 : rng_.range(0, 1);
    V3 pv[NUM_BONES], vel[NUM_BONES], ang[NUM_BONES];
    Q4 rt[NUM_BONES];
    V3 v{rng_.range(-1, 1) * noise * opt_->push, 0, rng_.range(-1, 1) * noise * opt_->push};
    pv[0] = rd_->pivot(PELVIS);
    rt[0] = rd_->world.rot(PELVIS);
    for (int b = 0; b < NUM_BONES; b++) {
      const BoneDef& d = rd_->skel().bones[b];
      if (b > 0) {
        double k = b >= THIGH_L ? 0.12 : b >= UPPER_ARM_L ? 0.5 : 0.08;
        V3 r{clamp(d.rest.x + rng_.range(-k, k) * noise, d.min.x, d.max.x), clamp(d.rest.y + rng_.range(-k, k) * noise, d.min.y, d.max.y), clamp(d.rest.z + rng_.range(-k, k) * noise, d.min.z, d.max.z)};
        rt[b] = qnorm(qmul(rt[d.parent], qexp(qrot(rd_->world.joints[b - 1].frame, r))));
      }
      vel[b] = v;
      ang[b] = {0, 0, 0};
    }
    rd_->setPose(pv, rt, vel, ang);
    nextPush_ = (int)rng_.range(10, 60);
    pushTicks_ = 0;
  }

  void startPush(double lo, double hi) {
    static const int bones[] = {CHEST, CHEST, CHEST, ABDOMEN, PELVIS, PELVIS, HEAD, UPPER_ARM_L, UPPER_ARM_R, THIGH_L, THIGH_R, SHIN_L, SHIN_R};
    pushBone_ = bones[(int)rng_.range(0, 12.999)];
    double size = rng_.range(lo, hi) * rd_->totalMass() / 75, a = rng_.range(-PI, PI), s, c;
    if (pushBone_ == HEAD || pushBone_ >= UPPER_ARM_L) size *= 0.4;
    sincos(a, s, c);
    pushTicks_ = (int)rng_.range(1, 12.999);  // from a punch to a shove
    pushStep_ = mul(V3{s, rng_.range(-0.3, 0.3), c}, size / pushTicks_);
    pushLocal_ = {rng_.range(-.08, .08), rng_.range(-.08, .08), rng_.range(-.08, .08)};
  }

  void push() {
    if (pushTicks_ <= 0) return;
    pushTicks_--;
    rd_->hit(pushBone_, add(rd_->world.pos(pushBone_), pushLocal_), pushStep_);
  }

  bool runUntilFall() {  // starts fall episodes where the balance network gives up
    double act[NUM_ACTIONS], obs[NUM_OBS];
    const Net* net = opt_->balance ? opt_->balance->find("balance") : nullptr;
    int wait = (int)rng_.range(0, 20);
    startPush(100, 420);
    if (rng_.uni() < 0.3) rd_->strength = rng_.range(0.5, 1);
    for (int i = 0; i < 120; i++) {
      if (net) { rd_->observe(obs); net->forward(obs, act); rd_->act(act); }
      for (int k = 0; k < 2; k++) { if (i >= wait) push(); rd_->tick(); }
      if (rd_->mode != Mode::Balance) return true;
    }
    return false;
  }

  // Starts from wherever a limp body comes to rest, or from a squat in some stage of collapse.
  void lieDown() {
    begin();
    risen_ = false;
    double keep = rng_.uni() < 0.7 ? 1 : rng_.range(0.7, 1);
    bool crouch = rng_.uni() < 0.45;
    V3 pv[NUM_BONES];
    Q4 rt[NUM_BONES];
    double low = 1e9, bend = rng_.range(0.2, 1.1);
    pv[0] = {0, 0, 0};
    rt[0] = crouch ? qmul(qexp({0, rng_.range(-PI, PI), 0}), qexp({rng_.range(-.5, .8), 0, rng_.range(-.4, .4)}))
                   : qnorm({rng_.range(-1, 1), rng_.range(-1, 1), rng_.range(-1, 1), rng_.range(-1, 1)});
    for (int b = 0; b < NUM_BONES; b++) {
      const BoneDef& d = rd_->skel().bones[b];
      if (b > 0) {
        double u[3] = {rng_.uni() * 0.8 + 0.1, rng_.uni() * 0.8 + 0.1, rng_.uni() * 0.8 + 0.1};
        V3 r{d.min.x + (d.max.x - d.min.x) * u[0], d.min.y + (d.max.y - d.min.y) * u[1], d.min.z + (d.max.z - d.min.z) * u[2]};
        if (crouch && (b >= THIGH_L || b <= HEAD)) {  // squatting, more or less
          double k = b == THIGH_L || b == THIGH_R ? -1.7 : b == SHIN_L || b == SHIN_R ? 2.0 : b == FOOT_L || b == FOOT_R ? -0.4 : 0.1;
          r = {clamp(d.rest.x + k * bend + rng_.range(-.2, .2), d.min.x, d.max.x), d.rest.y, d.rest.z};
        }
        pv[b] = add(pv[d.parent], qrot(rt[d.parent], sub(d.pos, rd_->skel().bones[d.parent].pos)));
        rt[b] = qnorm(qmul(rt[d.parent], qexp(qrot(rd_->world.joints[b - 1].frame, r))));
      }
      V3 tip = add(pv[b], qrot(rt[b], sub(d.tip, d.pos)));
      low = std::fmin(low, std::fmin(pv[b].y, tip.y) - d.radius);
    }
    double ground = -1e9;
    for (int b = 0; b < NUM_BONES; b++) { V3 p = pv[b]; p.y = 3; ground = std::fmax(ground, rd_->world.groundAt(p).y); }
    for (int b = 0; b < NUM_BONES; b++) pv[b].y += ground - low + 0.02;
    rd_->setPose(pv, rt, nullptr, nullptr);
    rd_->strength = 0;
    for (int i = 0, n = (int)(crouch ? rng_.range(0, 45) : rng_.range(35, 80)); i < n; i++) rd_->tick();
    rd_->strength = keep;
    rd_->mode = Mode::Rise;
  }

  float riseStep(const float* a) {
    const World& w = rd_->world;
    double torque = 0, impact = 0, shake = 0;
    for (int k = 0; k < 2 && !risen_; k++) {
      V3 before[NUM_BONES];
      for (int b = 0; b < NUM_BONES; b++) before[b] = w.ang(b);
      rd_->tick();
      for (int b = 0; b < NUM_BONES; b++) { V3 d = sub(w.ang(b), before[b]); shake += dot(d, d) / NUM_BONES; }
      if (rd_->mode == Mode::Balance) risen_ = true;
      else rd_->mode = Mode::Rise;
      impact += 3 * std::fmin(w.impulse[HEAD] / (rd_->totalMass() * rd_->standHeight()), 2);
      for (const Joint& j : w.joints) {
        double m = rd_->skel().bones[j.b].torque * Ragdoll::DT / World::SUBSTEPS;
        torque += (j.jm[0] * j.jm[0] + j.jm[1] * j.jm[1] + j.jm[2] * j.jm[2]) / (m * m);
      }
    }
    if (risen_) {  // worth as much as standing for good, if the balance network can take over
      double obs[NUM_OBS], act[NUM_ACTIONS];
      const Net* net = opt_->balance->find("balance");
      for (int i = 0; i < 60; i++) {
        if (i % 2 == 0) { rd_->observe(obs); net->forward(obs, act); rd_->act(act); }
        rd_->tick();
        if (rd_->mode != Mode::Balance) return 4;
      }
      return 12;
    }
    V3 com = rd_->centerOfMass(), mid = mul(add(w.pos(FOOT_L), w.pos(FOOT_R)), 0.5);
    double size = 1 / rd_->standHeight(), dx = (com.x - mid.x) * size, dz = (com.z - mid.z) * size;
    double head = clamp(headHeight() * size * 0.6, 0, 1), hips = clamp(rd_->pelvisHeight() * size, 0, 1);
    double up = clamp(qrot(w.rot(CHEST), {0, 1, 0}).y, 0, 1), hip = clamp(qrot(w.rot(PELVIS), {0, 1, 0}).y, 0, 1);
    double under = std::exp(-6 * (dx * dx + dz * dz)), feet = (w.touching[FOOT_L] + w.touching[FOOT_R]) * 0.5, spin = 0;
    for (int b = 0; b < NUM_BONES; b++) { V3 v = w.ang(b); spin += dot(v, v) / NUM_BONES; }
    double r = 0.25 * head + 0.1 * up + 0.1 * hip + 0.2 * under * feet + 0.45 * hips * (0.3 + 0.7 * under * feet);
    r -= 0.006 * actionCost(a) + 0.004 * torque + 0.004 * std::fmin(spin, 40) + 0.015 * std::fmin(shake, 10) + impact;
    return (float)(r * 0.1);
  }

  double actionCost(const float* a) const {
    double c = 0;
    for (int i = 0; i < NUM_ACTIONS; i++) { double d = a[i] - prev_[i]; c += d * d; }
    return c;
  }

  // how much a bone's shaking matters while standing: arms may swing
  static double loose(int b) { return b >= UPPER_ARM_L && b <= HAND_R ? 0.15 : 1; }

  float balanceStep(const float* a) {
    const World& w = rd_->world;
    if (--nextPush_ <= 0) { startPush(20, 60 + 200 * opt_->push); nextPush_ = (int)(rng_.uni() < 0.5 ? rng_.range(45, 150) : rng_.range(150, 300)); }
    double slip = 0, torque = 0, impact = 0, shake = 0;
    for (int k = 0; k < 2; k++) {
      V3 before[NUM_BONES];
      for (int b = 0; b < NUM_BONES; b++) before[b] = w.ang(b);
      push();
      rd_->tick();
      for (int b = 0; b < NUM_BONES; b++) { V3 d = sub(w.ang(b), before[b]); shake += loose(b) * dot(d, d) / NUM_BONES; }
      for (int f : {FOOT_L, FOOT_R}) {
        if (w.touching[f]) { V3 v = w.vel(f); slip += v.x * v.x + v.z * v.z; }
        double over = w.impulse[f] / (rd_->totalMass() * 9.81 * Ragdoll::DT) - 2.2;
        if (over > 0) impact += over;
      }
      for (const Joint& j : w.joints) {
        double t2 = j.jm[0] * j.jm[0] + j.jm[1] * j.jm[1] + j.jm[2] * j.jm[2], m = rd_->skel().bones[j.b].torque * Ragdoll::DT / World::SUBSTEPS;
        torque += t2 / (m * m);
      }
    }
    V3 com = rd_->centerOfMass(), cv = rd_->comVelocity(), fl = w.pos(FOOT_L), fr = w.pos(FOOT_R);
    V3 mid = mul(add(fl, fr), 0.5);
    double up = qrot(w.rot(CHEST), {0, 1, 0}).y, hip = qrot(w.rot(PELVIS), {0, 1, 0}).y;
    double h = rd_->pelvisHeight() / rd_->standHeight() - 1;
    // The capture point: where the feet must go to bring the body to a stop.
    double t = std::sqrt(rd_->standHeight() / 9.81), size = 1 / rd_->standHeight();
    double dx = (com.x + cv.x * t - mid.x) * size, dz = (com.z + cv.z * t - mid.z) * size, off = dx * dx + dz * dz, speed = cv.x * cv.x + cv.z * cv.z;
    double calm = std::exp(-20 * off);  // posture counts only when in balance, or it would forbid stepping
    double pose = 0, legs = 0, arms = 0, spin = 0;
    for (int i = 0; i < NUM_DOFS; i++) {
      int b = DOF_BONE[i];
      V3 r = sub(rd_->jointAngles(b), rd_->skel().bones[b].rest);
      double v = DOF_AXIS[i] == 0 ? r.x : DOF_AXIS[i] == 1 ? r.y : r.z;
      (b >= THIGH_L ? legs : b >= UPPER_ARM_L ? arms : pose) += v * v * (b >= THIGH_L || b < UPPER_ARM_L ? 2 : 1);
    }
    for (int b = 0; b < NUM_BONES; b++) { V3 v = w.ang(b); spin += loose(b) * dot(v, v) / NUM_BONES; }
    // stance: feet under the hips, side by side, facing the same way as the pelvis
    Q4 head = qyaw(w.rot(PELVIS));
    V3 gap = qrotInv(head, sub(fl, fr));
    double width = w.joints[THIGH_L - 1].la.x * 2 + 0.06, sx = gap.x - width, stance = sx * sx + 0.6 * gap.z * gap.z;
    double yaw = 0;
    for (int f : {FOOT_L, FOOT_R}) { V3 d = qrotInv(head, qrot(w.rot(f), {0, 0, 1})); yaw += d.x * d.x; }
    double both = w.touching[FOOT_L] && w.touching[FOOT_R] ? 1 : 0;

    double r = 0.4 + 0.5 * std::exp(-8 * ((1 - up) + (1 - hip))) + 0.4 * std::exp(-60 * h * h) + 0.8 * std::exp(-6 * off) + 0.3 * std::exp(-2 * speed);
    double posture = 0.35 * std::exp(-1.2 * pose) + 0.35 * std::exp(-1.5 * legs) + 0.3 * std::exp(-12 * stance - 3 * yaw) + 0.15 * both + 0.25 * std::exp(-0.4 * spin);
    double still = 0.6 * std::exp(-15 * spin) - 0.15 * std::fmin(spin, 4) - 0.5 * std::fmin(shake, 2) - 0.06 * std::fmin(actionCost(a), 8);  // stand quietly
    // arms hang by the sides and come to rest there, and no muscle is tenser than it needs to be
    double swing = 0;
    for (int b = UPPER_ARM_L; b <= HAND_R; b++) { V3 v = sub(w.ang(b), w.ang(CHEST)); swing += dot(v, v) / 6; }
    double tense[3];
    for (int i = 0; i < 3; i++) tense[i] = clamp(1 + a[NUM_DOFS + i] * scale_[NUM_DOFS + i], 0.2, 1.6);
    double relaxed = 0.5 * std::exp(-6 * arms) - 0.25 * std::fmin(arms, 3) - 0.3 * tense[1] - 0.12 * tense[0] - 0.08 * tense[2] + 0.5 * std::exp(-6 * swing) - 0.25 * std::fmin(swing, 4);
    r += calm * (posture + still + relaxed) + (1 - calm) * (0.7 - 0.05 * std::fmin(shake, 4));
    r -= 0.02 * actionCost(a) + 0.05 * slip + 0.012 * torque + 0.05 * impact;
    return (float)(r * 0.3);
  }

  float fallStep(const float* a) {
    const World& w = rd_->world;
    double hurt = 0, hands = 0, torque = 0;
    double p = rd_->totalMass() * rd_->standHeight();  // makes impulses comparable between bodies
    if (steps_ < 30 && rng_.uni() < 0.01) startPush(50, 250);
    for (int k = 0; k < 2; k++) {
      push();
      rd_->tick();
      hurt += 6 * std::fmin(w.impulse[HEAD] / p, 3) + 1.0 * std::fmin(w.impulse[CHEST] / p, 3) + 0.5 * std::fmin((w.impulse[PELVIS] + w.impulse[ABDOMEN]) / p, 3);
      for (int h : {HAND_L, HAND_R, FOREARM_L, FOREARM_R}) if (w.touching[h]) hands += 0.5;
      for (const Joint& j : w.joints) {
        double m = rd_->skel().bones[j.b].torque * Ragdoll::DT / World::SUBSTEPS;
        torque += (j.jm[0] * j.jm[0] + j.jm[1] * j.jm[1] + j.jm[2] * j.jm[2]) / (m * m);
      }
    }
    double spin = 0, pose = 0;
    for (int b = 0; b < NUM_BONES; b++) { V3 v = w.ang(b); spin += dot(v, v) / NUM_BONES; }
    for (int i = 0; i < NUM_DOFS; i++) {
      if (DOF_BONE[i] >= THIGH_L && DOF_AXIS[i] == 0) continue;  // the legs may tuck
      V3 r = sub(rd_->jointAngles(DOF_BONE[i]), rd_->skel().bones[DOF_BONE[i]].rest);
      double v = DOF_AXIS[i] == 0 ? r.x : DOF_AXIS[i] == 1 ? r.y : r.z;
      pose += v * v;
    }
    double y = headHeight(), chest = w.pos(CHEST).y - w.groundAt(w.pos(CHEST)).y;
    double sink = (headY_ - y) / (2 * Ragdoll::DT);     // speed of the head towards the ground
    headY_ = y;
    double near = std::exp(-6 * y), falling = chest > 0.35 ? 1 : 0;
    double feet = 0;  // legs held in the air while lying down
    for (int f : {FOOT_L, FOOT_R}) feet += clamp(w.pos(f).y - w.groundAt(w.pos(f)).y - 0.12, 0, 0.6) * (1 - falling);
    double r = 0.2 + 0.25 * std::fmin(hands, 2) * (falling + 0.3) + 0.4 * std::fmin(y, 0.5) - 0.5 * near * clamp(sink, 0, 4);
    r -= hurt + 0.015 * actionCost(a) + 0.01 * torque + 0.01 * std::fmin(spin, 30) + 0.012 * pose + 0.5 * feet;
    return (float)(r * 0.5);
  }
};

}  // namespace op
