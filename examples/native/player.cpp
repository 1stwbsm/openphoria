#include "player.hpp"
#include <algorithm>
#include <cmath>
#include "../../src/gp/json.hpp"

namespace demo {
namespace {

// See walker.js for what these mean.
constexpr double SLICK = 0.05, UPRIGHT = 20, DAMP = 2.2, OUTSIDE = 0.3, DRIVE = 12, THRUST = 6, LIFT = 60, SOFTEN = 8, CARRY = 7;
constexpr double SWEEP = 0.06, PLACE = 0.1, SIDE = 0.36, WIDTH = 0.05, LANDED = 0.85, HOLD = 0.5, FADE = 0.8, ON_STEPS = 1, AHEAD = 0.4;
constexpr double TURN = 4, BRAKE = 0.9, REACT = 0.6, STUN = 0.7, HIP = 0.945, PUSH_UP = 0.03, MAX_STEP_UP = 0.3, AFLOAT = 0.93;
constexpr double COCK = 0.1, SWING = 0.24, BACK = 0.22, EXTRA = 0.12, HASTE = 3, CALM = 6, PUSH = 30;
constexpr double LEAP = 3, DIP = 0.24, SPRING = 24, SPRING_RUNNING = 60, CROUCH = 0.26, CROUCH_RUNNING = 0.1, ABSORB = 0.5, STRAIN = 3, PLANT = 0.02;

double approach(double value, double goal, double step) { return clamp(goal, value - step, value + step); }
double wrap(double angle) { return angle - 2 * PI * std::floor(angle / (2 * PI) + 0.5); }
V3 facing(double angle) { return {std::sin(angle), 0, std::cos(angle)}; }

V3 vec(const Json& j) { const auto& a = j.array(); return {a.at(0).number(), a.at(1).number(), a.at(2).number()}; }
Color color(const Json& j) {
  const auto& a = j.array();
  return {float(a.at(0).number()), float(a.at(1).number()), float(a.at(2).number()), float(a.at(3).number())};
}

}  // namespace

// ---- the map ----

Map Map::parse(const char* json, size_t size) {
  Json doc = Json::parse(json, size);
  Map map;
  map.paving = vec(doc.at("paving"));
  map.light = vec(doc.at("light"));
  for (const Json& j : doc.at("stairs").array()) {
    auto get = [&](const char* key) { const Json* v = j.find(key); return v ? v->number() : 0; };
    map.stairs.push_back({get("x"), get("z"), get("r"), get("w"), get("d")});
  }
  for (const Json& j : doc.at("places").array()) {
    const auto& gate = j.at("gate").array();
    map.places.push_back({j.at("id").string(), j.at("name").string(), j.at("key").string(), gate.at(0).number(), gate.at(1).number(),
                          vec(j.at("feet")), j.at("yaw").number()});
  }
  const Json& pool = doc.at("pool");
  map.pool = {pool.at("x").number(), pool.at("z").number(), pool.at("w").number(), pool.at("d").number(), pool.at("level").number()};
  map.cannon = vec(doc.at("cannon"));
  for (const Json& j : doc.at("buttons").array())
    map.buttons.push_back({vec(j.at("at")), j.at("label").string(), j.at("act").string(), j.at("place").string(), j.at("group").string()});
  for (const Json& j : doc.at("tubes").array()) {
    Pipe pipe{{}, j.at("radius").number(), j.at("thick").number(), j.at("calm").number(), j.at("jet").number(), int(j.at("jetFrom").number()), {}};
    for (const Json& p : j.at("points").array()) pipe.points.push_back(vec(p));
    for (const Json& c : j.at("colors").array()) pipe.colors.push_back(color(c));
    map.tubes.push_back(pipe);
  }
  for (const Json& j : doc.at("props").array()) {
    map.props.push_back({j.at("kind").string(), vec(j.at("at")), vec(j.at("size")), j.at("mass").number(), color(j.at("color")),
                         j.at("lift").number(), j.at("group").string()});
  }
  for (const Json& j : doc.at("boxes").array()) {
    const auto& q = j.at("turn").array();
    map.boxes.push_back({vec(j.at("center")), vec(j.at("half")), {q.at(0).number(), q.at(1).number(), q.at(2).number(), q.at(3).number()},
                         j.at("solid").boolean, j.at("grip").number()});
  }
  for (const Json& j : doc.at("objects").array()) {
    Object object{j.at("mesh").string(), {}, color(j.at("color"))};
    for (int i = 0; i < 16; i++) object.matrix.m[i] = j.at("matrix").array().at(size_t(i)).number();
    map.objects.push_back(object);
  }
  return map;
}

double Map::clearance(V3 from, V3 way, double most) const {
  double best = way.y < 0 ? std::min(most, (from.y - 0.15) / -way.y) : most;
  for (const Box& box : boxes) {
    double sizes[3] = {box.half.x, box.half.y, box.half.z};
    std::sort(sizes, sizes + 3);
    if (!box.solid || sizes[1] <= 0.45) continue;
    V3 o = qrotInv(box.turn, sub(from, box.center)), d = qrotInv(box.turn, way);
    double oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z}, hh[3] = {box.half.x, box.half.y, box.half.z}, enter = -1e18, leave = 1e18;
    for (int i = 0; i < 3 && enter <= leave; i++) {
      double reach = hh[i] + 0.15;
      if (std::fabs(dd[i]) < 1e-9) { if (std::fabs(oo[i]) > reach) leave = -1e18; continue; }
      double a = (-reach - oo[i]) / dd[i], b = (reach - oo[i]) / dd[i];
      enter = std::max(enter, std::min(a, b));
      leave = std::min(leave, std::max(a, b));
    }
    if (enter <= leave && enter > 0 && enter < best) best = enter;
  }
  // a tube as balls along it, except those that one is in
  for (const Pipe& pipe : tubes) {
    double reach = pipe.radius + pipe.thick + 0.15;
    for (size_t i = 0; i < pipe.points.size(); i += 2) {
      V3 to = sub(pipe.points[i], from);
      double along = dot(to, way), off = dot(to, to) - along * along;
      if (along <= 0 || off >= reach * reach || dot(to, to) < reach * reach) continue;
      best = std::min(best, std::max(along - std::sqrt(reach * reach - off), 0.0));
    }
  }
  return best;
}

bool Map::tubeView(V3 from, V3& eye, double away) const {
  for (const Pipe& pipe : tubes) {
    const std::vector<V3>& points = pipe.points;
    size_t best = 0, last = points.size() - 1;
    double least = 1e18;
    for (size_t i = 0; i <= last; i++) {
      V3 d = sub(points[i], from);
      if (dot(d, d) < least) { least = dot(d, d); best = i; }
    }
    if (least > (pipe.radius + 0.2) * (pipe.radius + 0.2)) continue;
    size_t i = std::min(best, last - 1);
    V3 step = sub(points[i + 1], points[i]);
    double at = double(i) + dot(sub(from, points[i]), step) / dot(step, step), back = at - away / len(step);
    if (at > double(last) || at < 0) continue;
    if (back < 0) eye = mad(points[0], sub(points[0], points[1]), -back);
    else { size_t k = std::min(size_t(back), last - 1); eye = lerp(points[k], points[k + 1], back - double(k)); }
    return true;
  }
  return false;
}

const Button* Map::buttonNear(V3 hips) const {
  const Button* best = nullptr;
  double least = 1.5;
  for (const Button& button : buttons) {
    double d = std::hypot(button.at.x - hips.x, button.at.z - hips.z);
    if (d < least && std::fabs(hips.y - button.at.y - 0.8) < 1.3) { least = d; best = &button; }
  }
  return best;
}

// ---- props ----

Player::Player(Rig r, std::shared_ptr<const Model> m, const Map& map, std::vector<Prop>& props) : Ragdoll(std::move(r), std::move(m)), map_(map), props_(props) {
  mu_.assign(world.mu.begin(), world.mu.begin() + NUM_BONES);
  world.addPlane({0, 1, 0}, 0, 0.9);
  for (const Box& box : map.boxes)
    if (box.solid) world.addBox(box.center, box.turn, box.half, box.grip < 0 ? 0.9 : box.grip);
  for (const Pipe& pipe : map.tubes) world.addTube(pipe.points, pipe.radius, pipe.thick, 0);
  for (Prop& prop : props) prop.body = addProp(prop);
  // so that removeBalls() leaves them
  shared_->bodies = world.count;
  shared_->probes = int(world.probes.size());
  shared_->pairs = int(world.pairs.size());
  world.resetContacts();
}

Player::Player(Player& other) : Ragdoll(other.rig, other.model, &other), map_(other.map_), props_(other.props_) {
  mu_.assign(world.mu.begin() + first_, world.mu.begin() + first_ + NUM_BONES);
}

void Player::leave() {
  std::vector<Ragdoll*>& crew = shared_->crew;
  removeBalls();
  Player* last = this;
  for (Ragdoll* r : crew) if (static_cast<Player*>(r)->first_ > last->first_) last = static_cast<Player*>(r);
  int end = last->first_, probe = 0;
  tangle(false);
  last->tangle(false);
  for (int b = 0; b < NUM_BONES; b++) {
    int from = end + b, to = first_ + b;
    world.setPos(to, world.pos(from));
    world.setRot(to, world.rot(from));
    world.setVel(to, world.vel(from));
    world.setAng(to, world.ang(from));
  }
  world.joints.erase(world.joints.begin() + last->joint0_, world.joints.end());
  while (world.probes[size_t(probe)].body < end) probe++;
  shared_->bodies = end;
  shared_->probes = probe;
  shared_->pairs = last->pair0_;
  last->first_ = first_;
  last->joint0_ = joint0_;
  last->pair0_ = pair0_;
  last->pair1_ = pair1_;
  crew.erase(std::find(crew.begin(), crew.end(), this));
  world.truncate(shared_->bodies, shared_->probes, shared_->pairs);
  world.resetJoints();
  release();
  for (Ragdoll* r : crew) static_cast<Player*>(r)->remember();
}

// Against the ground a prop is a set of small balls at its corners; against other things a box or a capsule.
int Player::addProp(const Prop& p) {
  const double small = 0.02, x = p.size.x, y = p.size.y, z = p.size.z, m = p.mass;
  bool round = p.kind == "ball", box = p.kind == "box";
  V3 i;  // moments of inertia
  if (round) i = V3{0.4 * m * x * x, 0.4 * m * x * x, 0.4 * m * x * x};
  else if (box) i = V3{(y * y + z * z) * m / 3, (x * x + z * z) * m / 3, (x * x + y * y) * m / 3};
  else i = V3{m * (3 * x * x + 4 * y * y) / 12, m * x * x / 2, m * (3 * x * x + 4 * y * y) / 12};
  double end = !round && !box ? std::max(y - x, 0.0) : 0, inertia[6] = {i.x, 0, 0, i.y, 0, i.z};
  int body = world.addBody(p.at, m, inertia, {0, -end, 0}, {0, end, 0}, x, 0.6);
  if (round) world.probes.push_back({body, {0, 0, 0}, x});
  else if (box) {
    for (int k = 0; k < 8; k++)
      world.probes.push_back({body, {k & 1 ? x - small : small - x, k & 2 ? y - small : small - y, k & 4 ? z - small : small - z}, small});
    world.setBox(body, p.size);
  } else {
    for (double h : {small - y, y - small})
      for (int k = 0; k < 8; k++) {
        double a = (k + 0.5) * 2 * PI / 8;
        world.probes.push_back({body, {(x - small) * std::cos(a), h, (x - small) * std::sin(a)}, small});
      }
  }
  for (int b = 0; b < body; b++) world.pairs.push_back({body, b});
  return body;
}

std::vector<Object> Player::propObjects() const {
  std::vector<Object> out;
  double t = shared_->time / DT;
  for (const Prop& p : props_) {
    const double *x = &prevX_[size_t(p.body) * 3], *q = &prevQ_[size_t(p.body) * 4];
    Q4 now = world.rot(p.body);
    double s = q[0] * now.x + q[1] * now.y + q[2] * now.z + q[3] * now.w < 0 ? -t : t, k = 1 - t;
    Q4 turn = qnorm({q[0] * k + now.x * s, q[1] * k + now.y * s, q[2] * k + now.z * s, q[3] * k + now.w * s});
    out.push_back({p.kind == "barrel" ? "cylinder" : p.kind, mtrs(lerp({x[0], x[1], x[2]}, world.pos(p.body), t), turn, p.size), p.color});
  }
  return out;
}

// The distance along a ray at which it enters a box, or -1
static double rayBox(V3 origin, V3 direction, V3 center, Q4 turn, V3 half) {
  V3 o = qrotInv(turn, sub(origin, center)), d = qrotInv(turn, direction);
  double oo[3] = {o.x, o.y, o.z}, dd[3] = {d.x, d.y, d.z}, hh[3] = {half.x, half.y, half.z}, enter = -1e18, leave = 1e18;
  for (int i = 0; i < 3; i++) {
    if (std::fabs(dd[i]) < 1e-9) { if (std::fabs(oo[i]) > hh[i]) return -1; continue; }
    double a = (-hh[i] - oo[i]) / dd[i], b = (hh[i] - oo[i]) / dd[i];
    enter = std::max(enter, std::min(a, b));
    leave = std::min(leave, std::max(a, b));
  }
  return enter <= leave ? enter : -1;
}

// ---- walking ----

void Player::place(V3 feet, double yaw) {
  reset(feet, yaw);
  heading_ = yaw;
  speed_ = pace_ = phase_ = gait_ = help_ = stun_ = react_ = rough_ = veer_ = 0;
  punching_ = false;
  leap_ = Leap::None;
  eager_ = 0;
}

void Player::push(int bone, V3 point, V3 impulse) {
  hit(bone, point, impulse);
  double jolt = len(impulse) / mass_;
  if (jolt > 1.6) { stun_ = STUN; leap_ = Leap::None; }
  if (jolt > 0.3) react_ = REACT;
}

void Player::drive() {
  Ragdoll::drive();
  if (shared_->crew[0] == this) { swim(); blow(); }  // once for everything in the world
  double goX = commandX, goZ = commandZ;
  bool coming = closeIn(goX, goZ);
  // on stairs a falling body is slick, so that it tumbles down instead of sticking to them
  bool slick = mode == Mode::Fall && onStairs();
  for (int b = 0; b < NUM_BONES; b++) world.mu[size_t(first_ + b)] = mu_[size_t(b)] * (slick ? SLICK : 1);
  double wanted = mode == Mode::Balance ? std::hypot(goX, goZ) : 0;
  stun_ = std::max(0.0, stun_ - DT);
  react_ = std::max(0.0, react_ - DT);
  if (mode != Mode::Balance) { speed_ = gait_ = help_ = 0; leap_ = Leap::None; }
  eager_ = std::max(0.0, eager_ - DT);
  if (eager_ > 0 && leap_ == Leap::None && mode == Mode::Balance && react_ == 0 && strength > 0.65 && onFeet() && readyToJump()) {
    if (gait_ == 0) {
      V3 look = qrot(qyaw(world.rot(first_ + PELVIS)), {0, 0, 1});
      heading_ = atan2d(look.x, look.z);
    }
    eager_ = leapTime_ = 0;
    leap_ = Leap::Crouch;
  }
  if (wanted > 0.05 && gait_ == 0 && react_ == 0) {
    V3 look = qrot(qyaw(world.rot(first_ + PELVIS)), {0, 0, 1});
    heading_ = atan2d(look.x, look.z);
    phase_ = 0;
  }
  double ahead = 1;  // slower while turning round
  if (wanted > 0.05) {
    // turn a little against a drift to one side
    double course = atan2d(goX, goZ);
    V3 now = comVelocity();
    double aside = now.x * std::cos(course) - now.z * std::sin(course);
    if (std::fabs(wrap(course - course_)) > 0.3) veer_ = 0;
    course_ = course;
    veer_ = clamp(veer_ - HOLD * aside * DT, -0.5, 0.5);
    double turn = wrap(course + veer_ - heading_);
    // brake before turning right round
    double rate = leap_ != Leap::None || (std::fabs(turn) > 2.2 && pace_ > BRAKE * std::sqrt(leg_)) ? 0 : TURN * DT;
    heading_ = wrap(heading_ + clamp(turn, -rate, rate));
    ahead = std::max(0.15, std::cos(turn));
  }
  rough_ = std::max(rough_ - 2 * DT, wanted > 0.05 && stepsAhead() ? 1.0 : 0.0);
  double pace = rough_ > 0 ? std::min(wanted * ahead, ON_STEPS * std::sqrt(leg_)) : wanted * ahead;
  speed_ = approach(speed_, pace, (rough_ > 0 ? 6 : wanted > 0.05 ? 3 : 4) * DT);
  bool active = react_ == 0 && (wanted > 0.05 || speed_ > 0.25);
  gait_ = approach(gait_, active ? 1 : 0, DT / (active ? 0.2 : 0.3));
  help_ = approach(help_, stun_ > 0 ? 0 : active ? 1 : 0, DT / (stun_ > 0 ? 0.05 : active ? 0.2 : FADE));
  V3 pelvis = pivot(PELVIS);
  double under = world.groundAt(pelvis).y;
  // going down, the hips sink before the foot has to reach the lower step
  double next = world.groundAt(mad(pelvis, facing(heading_), AHEAD * leg_)).y;
  if (rough_ > 0 && under - next < MAX_STEP_UP * leg_) under = std::min(under, next);
  floor_ = help_ > 0 ? floor_ + (under - floor_) * 0.2 : under;  // stairs feel like a ramp to the hips
  if (leap_ != Leap::None) { help_ = 1; floor_ = under; leap(); }
  else if (gait_ > 0) stride();
  if (help_ > 0) steady();
  else balance_ = {0, 0, 0};
  if (punching_ && (punch_.time > 0 || !coming)) strike();
}

// ---- punching ----

void Player::punch(int body, V3 point, double force) {
  if (mode != Mode::Balance || strength < 0.1 || (punching_ && punch_.time < COCK + SWING)) return;
  double turn = turnTo(body < 0 ? point : add(world.pos(body), qrot(world.rot(body), point)));
  int arm = std::fabs(turn) > 0.15 && std::fabs(turn) < 1.5 ? (turn > 0 ? 0 : 1) : fist_;
  fist_ = 1 - arm;  // the other one next
  punch_ = {body, arm, point, force, 0, 0, false};
  punching_ = true;
}

// How far it has to turn to face a point, radians to the left
double Player::turnTo(V3 goal) const {
  V3 look = qrot(qyaw(world.rot(first_ + PELVIS)), {0, 0, 1}), from = pivot(PELVIS);
  return wrap(atan2d(goal.x - from.x, goal.z - from.z) - atan2d(look.x, look.z));
}

// Before it can swing: the way to go; false when it is in place
bool Player::closeIn(double& goX, double& goZ) {
  if (!punching_ || punch_.time > 0 || punch_.wait > HASTE || std::hypot(commandX, commandZ) > 0.05) return false;
  punch_.wait += DT;
  V3 goal = punchGoal(), from = pivot(CHEST);
  double x = goal.x - from.x, z = goal.z - from.z, far = std::hypot(x, z);
  bool facing = std::fabs(turnTo(goal)) < 0.5;
  if (far < 1e-6 || (facing && (punch_.body < 0 || far < 0.76 * leg_))) return false;
  double pace = (facing ? 1 : 0.3) * std::sqrt(leg_) / far;
  goX = x * pace;
  goZ = z * pace;
  return true;
}

// Swings the fist, over whatever else the arm was doing
void Player::strike() {
  if (mode != Mode::Balance || punch_.time > COCK + SWING + BACK) { punching_ = false; return; }
  punch_.time += DT;
  const BoneDef* bones = rig.skel.bones;
  int up = punch_.arm ? UPPER_ARM_R : UPPER_ARM_L;
  V3 shoulder = pivot(up), way = norm(sub(punchGoal(), shoulder)), turn, fold;
  double length = len(sub(bones[up + 1].pos, bones[up].pos)) + len(sub(bones[up + 2].tip, bones[up + 1].pos)), time = punch_.time;
  bool swing = time > COCK;
  double weight = time < COCK ? time / COCK : clamp((COCK + SWING + BACK - time) / BACK, 0, 1);
  reach(up, mad(shoulder, way, swing ? length : 0.3 * length), turn, fold);
  // the shoulder follows
  double twist = (punch_.arm ? 0.3 : -0.3) * (swing ? 1 : -0.5);
  const struct { int bone; V3 target; double firm; } parts[] = {{up, turn, 3}, {up + 1, fold, 3}, {ABDOMEN, {0.05, twist, 0}, 1}, {CHEST, {0.05, twist, 0}, 1}};
  for (const auto& [bone, target, firm] : parts) {
    const BoneDef& d = bones[bone];
    Joint& j = world.joints[size_t(joint0_ + bone - 1)];
    j.target = lerp(j.target, {clamp(target.x, d.min.x, d.max.x), clamp(target.y, d.min.y, d.max.y), clamp(target.z, d.min.z, d.max.z)}, weight);
    if (firm == 1) continue;
    j.kp += (d.stiffness * firm * strength - j.kp) * weight;
    j.kd += (d.stiffness * 0.05 * firm * strength - j.kd) * weight;
    j.maxTorque += (d.torque * firm * strength - j.maxTorque) * weight;
  }
  if (!swing || punch_.done || time > COCK + SWING) return;
  V3 fist = add(pivot(up + 2), qrot(world.rot(first_ + up + 2), sub(bones[up + 2].tip, bones[up + 2].pos)));
  double out = dot(sub(fist, shoulder), way), distance = 0;
  if (out < 0.55 * length) return;
  // the nearest thing on the line from the shoulder through the fist
  RayHit best;
  Player* other = nullptr;
  for (Ragdoll* r : shared_->crew) {
    RayHit hit = r == this ? RayHit{} : r->raycast(shoulder, way);
    if (hit.bone >= 0 && (!other || hit.distance < best.distance)) { best = hit; other = static_cast<Player*>(r); }
  }
  V3 point;
  int thing = pickProp(shoulder, way, point, distance);
  if (thing >= 0 && (!other || distance < best.distance)) { other = nullptr; best.point = point; best.distance = distance; }
  if ((!other && thing < 0) || best.distance > out + EXTRA) return;
  punch_.done = landed = true;
  mark = best.point;
  // a thing is lighter than a character, so the same punch sends it off at the same speed at most
  if (other) other->push(best.bone, best.point, mul(way, punch_.force));
  else world.applyImpulse(thing, best.point, mul(way, std::min(punch_.force, world.mass(thing) * 6)));
}

// The air in the tubes
void Player::blow() {
  size_t i = 0;
  std::vector<const Tube*> tubes;
  for (const Static& s : world.statics) if (s.tube) tubes.push_back(s.tube.get());
  for (Ragdoll* r : shared_->crew) {
    V3 center = r->centerOfMass(), v = r->comVelocity(), axis, way;
    for (i = 0; i < tubes.size(); i++) {
      if (!tubes[i]->nearest(center, axis, way) || len(sub(center, axis)) > tubes[i]->radius) continue;
      const Pipe& pipe = map_.tubes[i];
      size_t near = 0;
      double least = 1e300, along = dot(v, way);
      for (size_t k = 0; k < pipe.points.size(); k++) {
        V3 d = sub(pipe.points[k], center);
        if (dot(d, d) < least) { least = dot(d, d); near = k; }
      }
      bool driven = pipe.jet > 0 && int(near) >= pipe.jetFrom;
      V3 change = mad(mul(mad(v, way, -along), -std::min((driven ? CALM : pipe.calm) * DT, 1.0)), way, driven ? clamp(pipe.jet - along, -PUSH * DT, PUSH * DT) : 0);
      for (int b = 0; b < NUM_BONES; b++) world.setVel(r->body(b), add(world.vel(r->body(b)), change));
    }
  }
}

// Water pushes up and slows down. A falling body floats, one that means to stand sinks to where it can.
void Player::swim() {
  for (Ragdoll* r : shared_->crew) for (int b = 0; b < NUM_BONES; b++) soak(r->body(b), r->mode == Mode::Fall ? AFLOAT : 0.3);
  for (const Prop& prop : props_) soak(prop.body, prop.lift);
  for (int b = shared_->bodies; b < world.count; b++) soak(b, 1.9);  // balls
}

void Player::soak(int b, double lift) {
  const Pool& pool = map_.pool;
  V3 p = world.pos(b), v = world.vel(b);
  double wet = clamp((pool.level - p.y) / 0.3 + 0.5, 0, 1);
  if (wet == 0 || std::fabs(p.x - pool.x) > pool.w || std::fabs(p.z - pool.z) > pool.d || world.asleep(b)) return;
  double slow = 1 / (1 + (0.8 + 0.9 * len(v)) * wet * DT);
  v.y += world.gravity * lift * wet * DT;
  world.setVel(b, mul(v, slow));
  world.setAng(b, mul(world.ang(b), 1 / (1 + 2 * wet * DT)));
}

bool Player::onStairs() const {
  V3 p = pivot(PELVIS);
  for (const Stairs& s : map_.stairs)
    if (s.r > 0 ? std::hypot(p.x - s.x, p.z - s.z) < s.r : std::fabs(p.x - s.x) < s.w && std::fabs(p.z - s.z) < s.d) return true;
  return false;
}

// Whether the ground has an edge to climb or climb down within the next metre
bool Player::stepsAhead() const {
  V3 from = pivot(PELVIS), ahead = facing(heading_);
  double before = 0;
  bool first = true;
  for (double d = -0.4; d < 1; d += 0.08) {
    double y = world.groundAt(mad(from, ahead, d * leg_)).y, edge = first ? 0 : std::fabs(y - before);
    if (edge > 0.045 * leg_ && edge < MAX_STEP_UP * leg_) return true;
    before = y;
    first = false;
  }
  return false;
}

// `effort` is a world torque that the motor gives besides holding the pose
void Player::aim(int bone, V3 goal, double gain, const V3* effort, double weight) {
  const BoneDef& d = rig.skel.bones[bone];
  Joint& j = world.joints[size_t(joint0_ + bone - 1)];
  V3 target{clamp(goal.x, d.min.x, d.max.x), clamp(goal.y, d.min.y, d.max.y), clamp(goal.z, d.min.z, d.max.z)};
  if (effort) target = add(target, mul(qrotInv(world.rot(j.a), *effort), strength / (d.stiffness * gain * std::max(strength, 0.1))));
  j.target = lerp(j.target, target, weight);
  j.kp += (d.stiffness * gain * strength - j.kp) * weight;
  j.kd += (d.stiffness * (0.012 + 0.06 * gain * strength) - j.kd) * weight;
}

void Player::stride() {
  const BoneDef* bones = rig.skel.bones;
  V3 now = comVelocity(), ahead = facing(heading_), left{ahead.z, 0, -ahead.x};
  double leg = leg_, real = dot(now, ahead), sideways = dot(now, left);
  pace_ += (clamp(real, speed_ - 0.3, speed_ + 0.3) - pace_) * 0.15;
  double v = pace_, cadence = (0.72 + 0.65 * v / std::sqrt(leg)) / std::sqrt(leg);  // step cycles per second
  phase_ = std::fmod(phase_ + cadence * DT, 1.0);
  double stance = clamp(0.65 - 0.06 * v, 0.5, 0.6);  // the part of a cycle that a foot is on the ground
  double length = v / cadence * stance, here = floor_;
  double aside = clamp(SIDE * sideways / leg, -0.45, 0.45);  // step to where a push sends the body

  // what the planted legs share: the weight, the height, the speed and the balance of the trunk
  const int thighs[2] = {THIGH_L, THIGH_R}, arms[2] = {UPPER_ARM_L, UPPER_ARM_R};
  double phases[2] = {phase_, std::fmod(phase_ + 0.5, 1.0)}, load[2];
  for (int side = 0; side < 2; side++) {
    double p = phases[side];
    load[side] = world.touching[size_t(first_ + thighs[side] + 2)] && p < stance ? clamp(std::min(p, stance - p) / 0.06 + 0.15, 0, 1) : 0;
  }
  double loads = load[0] + load[1];
  V3 force = mul(ahead, clamp(DRIVE * (speed_ - real), -THRUST, THRUST));
  force.y = world.gravity + clamp(LIFT * (floor_ + 0.97 * stand_ - pivot(PELVIS).y) - SOFTEN * now.y, -5, CARRY);
  V3 up = qrot(world.rot(first_ + PELVIS), {0, 1, 0});
  double pitch = -dot(up, ahead), roll = -dot(up, left);

  for (int side = 0; side < 2; side++) {
    int thigh = thighs[side], shin = thigh + 1, foot = thigh + 2;
    double p = phases[side], l1 = len(sub(bones[shin].pos, bones[thigh].pos)), l2 = len(sub(bones[foot].pos, bones[shin].pos));
    double swing = p > stance ? std::min((p - stance) / (1 - stance) / LANDED, 1.0) : 0, ease = swing * swing * (3 - 2 * swing);
    V3 hip = pivot(thigh), knuckle = pivot(shin), ankle = pivot(foot);
    double actual = dot(sub(ankle, hip), ahead);
    bool planted = load[side] > 0;
    if (swing == 0) from_[side] = ankle;
    // a planted foot stays where it is; the other lands where it can catch the body
    double landing = clamp(length / 2 + PLACE * (real - speed_), -0.6 * leg, 0.6 * leg);
    double start = clamp(dot(sub(from_[side], hip), ahead), -0.6 * leg, 0.6 * leg);
    double reach = swing > 0 ? start + (landing - start) * ease : planted ? actual - SWEEP * speed_ : length * (0.5 - p / stance);
    double toe = len(sub(bones[foot].tip, bones[foot].pos));
    auto floor = [&](double distance) {
      double y = world.groundAt(mad(hip, ahead, distance)).y - here;
      return y > MAX_STEP_UP * leg ? 0 : std::max(y, -1.6 * MAX_STEP_UP * leg);  // a wall, or a pit
    };
    // the foot in the air clears whatever is under it and where it will land
    double rise = floor(reach);
    if (swing > 0) rise = std::max({rise, floor(reach + toe), swing > 0.15 ? floor(landing + toe) : -1});
    // and the edge that it leaves, which it may be behind
    if (swing > 0 && swing < 0.7) rise = std::max({rise, floor(actual), floor(actual + toe)});
    double lift = (0.07 + 0.05 * v) * leg * std::sin(PI * swing);
    // the standing leg reaches a little deeper than the ground, to push the hip up to its height
    double height = hip.y - here, high = swing > 0 ? height : clamp(HIP * bones[thigh].pos.y, height, height + PUSH_UP * leg);
    double down = std::max(0.3 * leg, high - rise - bones[foot].pos.y - lift);
    double r = clamp(std::sqrt(reach * reach + down * down), 0.4 * (l1 + l2), 0.995 * (l1 + l2));
    double knee = PI - acosd((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2));
    double forward = atan2d(reach, down) + acosd((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r));
    V3 hipEffort, kneeEffort;
    if (planted) {
      V3 share = mul(force, mass_ * load[side] / loads);
      hipEffort = sub(cross(sub(hip, ankle), share), mul(balance_, load[side] / loads));
      kneeEffort = cross(sub(knuckle, ankle), share);
    }
    // the angles are meant in the world, so take off how far the hips are tilted; a planted foot stays where it is
    double out = side ? -1 : 1, away = dot(sub(ankle, hip), left);
    double across = swing > 0 ? atan2d(dot(sub(from_[side], hip), left), down) * (1 - ease) + (out * WIDTH + aside) * ease : planted ? atan2d(away, down) : 0;
    aim(thigh, {-forward + pitch, 0, across - roll}, 1.3, planted ? &hipEffort : nullptr);
    aim(shin, {knee, 0, 0}, 1.3, planted ? &kneeEffort : nullptr);
    aim(foot, {forward - knee, 0, planted || swing > 0 ? -across : 0}, 1);

    // the arm swings with the other leg
    int arm = arms[side];
    V3 rest = bones[arm].rest;
    double back = std::cos(2 * PI * p) * std::min(0.16 + 0.2 * v, 0.7);
    aim(arm, {rest.x + back, rest.y, rest.z * 1.12}, 0.5);
    aim(arm + 1, {bones[arm + 1].rest.x - 0.15 - 0.22 * v - 0.3 * std::max(0.0, -back), 0, 0}, 0.5);
  }
  double twist = 0.09 * std::min(v, 2.0) * std::cos(2 * PI * phase_);
  aim(ABDOMEN, {0.02 * v, twist, 0}, 1);
  aim(CHEST, {0.02 * v, twist, 0}, 1);
  aim(HEAD, {0, -twist, 0}, 1);
}

// Someone who runs waits until a foot has just come down in front
bool Player::readyToJump() const {
  if (gait_ == 0 || speed_ < 0.3) return true;
  for (int side = 0; side < 2; side++) {
    double p = std::fmod(phase_ + side * 0.5, 1.0);
    if (p > PLANT && p < PLANT + 0.14 && world.touching[size_t(first_ + (side ? FOOT_R : FOOT_L))]) return true;
  }
  return false;
}

// Crouches, pushes off with the feet, draws the legs up, and gives way when it lands
void Player::leap() {
  const BoneDef* bones = rig.skel.bones;
  const int thighs[2] = {THIGH_L, THIGH_R}, arms[2] = {UPPER_ARM_L, UPPER_ARM_R};
  bool running = speed_ > 0.3;
  double leg = leg_, push = running ? SPRING_RUNNING : SPRING, quick = std::sqrt(leg), high = LEAP * quick * std::min(0.4 + 0.6 * strength, 1.0);
  double dip = (running ? CROUCH_RUNNING : CROUCH) * quick, absorb = ABSORB * quick;
  V3 now = comVelocity(), ahead = facing(heading_), left{ahead.z, 0, -ahead.x}, pelvis = pivot(PELVIS), center = centerOfMass();
  double height = pelvis.y - floor_;
  auto next = [&](Leap phase) { leap_ = phase; leapTime_ = 0; };
  leapTime_ += DT;
  if (leap_ == Leap::Crouch && leapTime_ > dip) next(Leap::Thrust);
  else if (leap_ == Leap::Thrust && (now.y > high - 0.5 * push * DT || (!onFeet() && now.y > 0.5 * high) || leapTime_ > 0.4)) next(Leap::Air);
  else if (leap_ == Leap::Air && leapTime_ > 0.1 && onFeet() && now.y < 0.5) next(Leap::Land);
  else if (leap_ == Leap::Air && leapTime_ > 9) { leap_ = Leap::None; return; }
  else if (leap_ == Leap::Land && leapTime_ > (running ? 0.1 * quick : absorb)) {
    phase_ = dot(pivot(FOOT_L), ahead) > dot(pivot(FOOT_R), ahead) ? 0.05 : 0.55;  // goes on with the foot in front on the ground
    pace_ = clamp(dot(now, ahead), 0, 3);
    leap_ = Leap::None;
    return;
  }
  const double time = leapTime_;
  const bool crouch = leap_ == Leap::Crouch, thrust = leap_ == Leap::Thrust, air = leap_ == Leap::Air, land = leap_ == Leap::Land;
  bool planted[2];
  for (int side = 0; side < 2; side++) planted[side] = !air && world.touching[size_t(first_ + thighs[side] + 2)];
  int feet = planted[0] + planted[1];

  // the push of the legs together, per kilogram
  V3 force;
  double sink = 0;  // how far the hips have yet to go down
  if (feet) {
    double low = stand_ * (crouch ? 1 - DIP * std::min(time / dip, 1.0) : 0.8 + 0.17 * std::min(time / absorb, 1.0));
    double rise = thrust ? push : clamp(120 * (low - height) - (crouch ? 14 : 16) * now.y, crouch ? -9 : -4, 22);
    sink = thrust ? -0.12 * leg : clamp(height - low, -0.15 * leg, 0.15 * leg);
    // stay over the feet, or keep the speed
    V3 base;
    for (int side = 0; side < 2; side++) if (planted[side]) base = add(base, pivot(thighs[side] + 2));
    base = mul(base, 1.0 / feet);
    double lean = running ? 0 : clamp(dot(sub(center, base), ahead) - 0.05 * leg, -0.1, 0.1), aside = running ? 0 : clamp(dot(sub(center, base), left), -0.1, 0.1);
    double along = clamp((thrust ? 2 : 1) * DRIVE * (speed_ - dot(now, ahead)) - 40 * lean, -THRUST, thrust ? 3 * THRUST : THRUST);
    double across = clamp(-6 * dot(now, left) - 40 * aside, -THRUST, THRUST);
    force = add(add(mul(ahead, along), mul(left, across)), {0, std::max(world.gravity + rise, 0.0), 0});
  }

  V3 tilt = qrot(world.rot(first_ + PELVIS), {0, 1, 0});
  double pitch = -dot(tilt, ahead), roll = -dot(tilt, left);
  for (int side = 0; side < 2; side++) {
    int thigh = thighs[side], shin = thigh + 1, foot = thigh + 2;
    V3 hip = pivot(thigh);
    if (!planted[side]) {
      // draw the legs up, and stretch them to where the feet will land
      double soil = -1e300;
      for (double d : {-0.25, 0.0, 0.25, 0.5}) soil = std::max(soil, world.groundAt(mad(hip, ahead, d * leg)).y);
      double ground = pelvis.y - soil - stand_, soon = now.y < 0 ? clamp(1 - (ground + now.y * 0.16) / (0.12 * leg), 0, 1) : 0;
      double tuck = air ? std::min(time / 0.12, 1.0) * (1 - soon) : 0, fore = clamp(0.2 * dot(now, ahead) / leg, -0.6, 0.6);
      aim(thigh, {-(0.12 + fore + 1.1 * tuck + (side ? 0 : 0.2 * tuck * std::min(speed_, 1.0))) + pitch, 0, (side ? -1 : 1) * WIDTH - roll}, 1, nullptr, 1);
      aim(shin, {0.25 + 1.6 * tuck, 0, 0}, 1, nullptr, 1);
      aim(foot, {thrust ? 0.5 : -0.12 + 0.3 * tuck, 0, 0}, 1, nullptr, 1);
      continue;
    }
    double l1 = len(sub(bones[shin].pos, bones[thigh].pos)), l2 = len(sub(bones[foot].pos, bones[shin].pos));
    V3 knuckle = pivot(shin), ankle = pivot(foot), way = sub(ankle, hip);
    // the feet stay where they are while the hips move; for the push the muscles give all they have
    double reach = dot(way, ahead), down = std::max(-way.y - sink, 0.3 * leg), r = clamp(std::hypot(reach, down), 0.4 * (l1 + l2), 0.995 * (l1 + l2));
    double knee = PI - acosd((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2)), forward = atan2d(reach, down) + acosd((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r));
    double across = atan2d(dot(way, left), down);
    V3 share = mul(force, mass_ / feet), toe = mul(ahead, 0.6 * len(sub(bones[foot].tip, bones[foot].pos)));
    V3 hipEffort = sub(cross(sub(hip, ankle), share), mul(balance_, 1.0 / feet)), kneeEffort = cross(sub(knuckle, ankle), share), footEffort = cross(mul(toe, -1), share);
    aim(thigh, {-forward + pitch, 0, across - roll}, 1.3, &hipEffort, 1);
    aim(shin, {knee, 0, 0}, 1.3, &kneeEffort, 1);
    aim(foot, {forward - knee, 0, -across}, 1, thrust ? &footEffort : nullptr, 1);
    for (int bone : {thigh, shin, foot}) {
      Joint& j = world.joints[size_t(joint0_ + bone - 1)];
      j.maxTorque = bones[bone].torque * STRAIN * strength;
      if (thrust) j.kd = bones[bone].stiffness * 0.012;
    }
  }

  // the arms swing back, then up, and out for balance
  double lift = crouch ? 0.7 * std::min(time / 0.2, 1.0) : thrust ? -1.5 : air ? -0.9 : -0.4 * (1 - std::min(time / 0.3, 1.0));
  for (int arm : arms) {
    V3 rest = bones[arm].rest;
    aim(arm, {bones[UPPER_ARM_L].rest.x + lift, rest.y, rest.z * (1.1 - (air ? 0.55 : 0))}, 0.6, nullptr, 1);
    aim(arm + 1, {bones[arm + 1].rest.x - 0.4, 0, 0}, 0.5, nullptr, 1);
  }
  double bend = crouch ? 0.2 * std::min(time / 0.2, 1.0) : air ? 0.08 : land ? 0.12 * (1 - std::min(time / absorb, 1.0)) : 0;
  for (int bone : {ABDOMEN, CHEST}) aim(bone, {bend, 0, 0}, 1.2, nullptr, 1);
  aim(HEAD, {-bend, 0, 0}, 1, nullptr, 1);
}

// The torques that keep the trunk upright and turn it: a part comes from outside, the rest from the planted legs.
void Player::steady() {
  double help = help_ * strength, size = mass_ * leg_ * leg_;
  V3 ahead = facing(heading_), look = qrot(qyaw(world.rot(first_ + PELVIS)), {0, 0, 1});
  double turn = wrap(heading_ - atan2d(look.x, look.z));
  balance_ = {0, 0, 0};
  for (int bone : {PELVIS, CHEST}) {
    double share = bone == PELVIS ? 1 : 0.7;
    V3 up = qrot(world.rot(first_ + bone), {0, 1, 0}), wish = add({0, 1, 0}, mul(ahead, 0.05 * speed_));
    V3 spin = world.ang(first_ + bone);
    size_t body = size_t(first_ + bone);
    V3 torque = mad(mul(cross(up, wish), UPRIGHT), spin, -DAMP);
    torque.y = bone == PELVIS ? clamp(9 * turn, -8, 8) * (leap_ != Leap::None ? 1 : gait_) - 1.3 * spin.y : 0;
    V3 impulse = mul(torque, OUTSIDE * size * share * help * DT);
    const double* iw = &world.iw[body * 9];
    for (size_t i = 0; i < 3; i++) world.w[body * 3 + i] += iw[i * 3] * impulse.x + iw[i * 3 + 1] * impulse.y + iw[i * 3 + 2] * impulse.z;
    balance_ = mad(balance_, torque, (1 - OUTSIDE) * size * share);
  }
}

// ---- everyone together ----

const Place START{"start", "Playground", "0", 0, 0, {0, 0, 0}, 0};

namespace {
// What each one's colours are multiplied by; the first is as the model has them
const Color TINTS[Crew::MOST] = {{1, 1, 1, 1}, {0.36f, 0.62f, 1, 1}, {1, 0.40f, 0.34f, 1}, {0.46f, 0.88f, 0.42f, 1},
                                 {1, 0.76f, 0.22f, 1}, {0.72f, 0.48f, 1, 1}, {0.30f, 0.86f, 0.86f, 1}, {0.36f, 0.37f, 0.40f, 1}};
// Where to look for room: to the side and behind, metres
const double ROOM[][2] = {{0, 0}, {1.2, 0}, {-1.2, 0}, {0, -1.2}, {1.2, -1.2}, {-1.2, -1.2}, {2.3, 0}, {-2.3, 0}, {2.3, -1.2}, {-2.3, -1.2}, {0, 1.3}, {1.2, 1.3}, {-1.2, 1.3}, {0, -2.4}, {3.5, 0}, {-3.5, 0}};

double lookOf(const Player& player) {
  V3 look = qrot(qyaw(player.world.rot(player.body(PELVIS))), {0, 0, 1});
  return std::atan2(look.x, look.z);
}
}  // namespace

Crew::Crew(Rig rig, std::shared_ptr<const Model> model, const Map& map) : props(map.props), map_(map) {
  join(std::make_unique<Player>(std::move(rig), std::move(model), map, props));
  reset();
}

Player& Crew::join(std::unique_ptr<Player> player) {
  int id = 1;  // the first free one
  for (const auto& other : list) if (other->id == id) id++;
  player->id = id;
  player->tint = TINTS[id - 1];
  return **list.insert(list.begin() + (id - 1), std::move(player));
}

Player* Crew::spawn(Player& beside) {
  if (list.size() >= MOST) return nullptr;
  list[0]->removeBalls();
  V3 feet = beside.pivot(PELVIS), spot;
  feet.y = world().groundAt(feet).y;
  double yaw = lookOf(beside);
  bool found = beside.mode == Mode::Balance && room(feet, yaw, nullptr, spot);
  Player& player = join(std::make_unique<Player>(beside));
  if (found) player.place(spot, yaw);
  else place(player, START);
  return &player;
}

void Crew::remove(Player& player) {
  if (list.size() < 2) return;
  for (auto& other : list) other->calmDown();  // bodies change places
  player.leave();
  list.erase(std::find_if(list.begin(), list.end(), [&](const auto& p) { return p.get() == &player; }));
}

void Crew::place(Player& player, const Place& place) {
  V3 spot = place.feet;
  if (!room(place.feet, place.yaw, &player, spot)) spot = place.feet;
  player.place(spot, place.yaw);
  player.stuck = 0;
}

void Crew::reset() {
  list[0]->removeBalls();
  resetProps();
  world().gravity = 9.81;
  for (size_t i = 0; i < list.size(); i++) list[i]->place({0, 0, 1000 + 5 * double(i)}, 0);  // out of each other's way
  for (auto& player : list) { limp(*player, false); place(*player, START); }
}

void Crew::resetProps(const std::string& group) {
  for (const Prop& p : props) {
    if (!group.empty() && p.group != group) continue;
    world().setPos(p.body, p.at);
    world().setRot(p.body, {0, 0, 0, 1});
    world().sleep(p.body);
  }
}

void Crew::limp(Player& player, bool limp) {
  player.limp = limp;
  player.strength = limp ? 0 : player.power;
}

// A spot near `feet` on the same level with nobody and nothing on it
bool Crew::room(V3 feet, double yaw, const Player* except, V3& out) const {
  const World& world = list[0]->world;
  V3 side{std::cos(yaw), 0, -std::sin(yaw)}, ahead{std::sin(yaw), 0, std::cos(yaw)};
  for (const auto& [aside, forward] : ROOM) {
    V3 spot = mad(mad(feet, side, aside), ahead, forward), hip = add(spot, {0, 0.9, 0});
    auto near = [&](V3 p, double far) { return std::hypot(p.x - spot.x, p.z - spot.z) < far && std::fabs(p.y - hip.y) < 2; };
    bool free = true;
    for (const auto& other : list) if (other.get() != except && near(other->pivot(PELVIS), 1)) free = false;
    for (const Prop& p : props) if (near(world.pos(p.body), 0.35 + std::min(std::max({p.size.x, p.size.y, p.size.z}), 0.5))) free = false;
    const double around[5][2] = {{0, 0}, {0.35, 0}, {-0.35, 0}, {0, 0.35}, {0, -0.35}};
    for (const auto& [dx, dz] : around) if (free && std::fabs(world.groundAt(add(hip, {dx, 0, dz})).y - spot.y) >= 0.12) free = false;
    if (free) { out = spot; return true; }
  }
  return false;
}

void Crew::step(double dt, bool rescue, const Player* held) {
  list[0]->step(dt);
  for (auto& p : list) {
    if (p->mode == Mode::Balance || p->limp || p.get() == held) p->stuck = 0;
    else if (p->mode != Mode::Fall) p->stuck += dt;
    if (!rescue || p->stuck < (p->strength > 0.3 ? 12 : 3)) continue;
    Place here;
    here.feet = p->pivot(PELVIS);
    here.feet.y = world().groundAt(add(here.feet, {0, 0.5, 0})).y;
    here.yaw = lookOf(*p);
    place(*p, here);
  }
}

void Crew::throwBall(V3 from, V3 velocity, double radius, double mass) {
  size_t count = 0;
  for (const auto& p : list) count += p->balls.size();
  if (count >= MAX_BALLS) list[0]->removeBalls();
  list[0]->addBall(from, velocity, radius, mass);
}

void Crew::press(const Button& button, Player& player) {
  const std::string& act = button.act;
  if (act == "restore") resetProps(button.group);
  else if (act == "gravity") world().gravity = world().gravity > 5 ? 1.62 : 9.81;
  else if (act == "launch") {
    for (int b = 0; b < NUM_BONES; b++) world().setVel(player.body(b), {0, 17, -2});
    player.mode = Mode::Fall;
  } else if (act == "rain") {
    V3 p = player.pivot(PELVIS);
    list[0]->removeBalls();
    for (int i = 0; i < 14; i++) {
      double a = i * 2.39996, r = 0.55 * std::sqrt(double(i));
      throwBall({p.x + r * std::sin(a), 7 + 0.9 * i, p.z + r * std::cos(a)}, {0, -2, 0}, 0.13 + 0.03 * (i % 3), 2.5);
    }
  } else if (act == "cannon") {
    V3 way = sub(player.pivot(CHEST), map_.cannon);
    double time = len(way) / 19;
    throwBall(mad(map_.cannon, way, 0.9 / len(way)), {way.x / time, way.y / time + world().gravity * time / 2, way.z / time}, 0.15, 7);
  }
}

int Player::pickProp(V3 origin, V3 direction, V3& point, double& distance) const {
  int best = -1;
  auto take = [&](int body, double t) {
    if (best >= 0 && t >= distance) return;
    best = body;
    distance = t;
    point = mad(origin, direction, t);
  };
  for (const Prop& prop : props_) {
    V3 center = world.pos(prop.body);
    if (prop.kind == "box") {
      double t = rayBox(origin, direction, center, world.rot(prop.body), prop.size);
      if (t > 0) take(prop.body, t);
      continue;
    }
    double radius = prop.size.x;
    V3 end = qrot(world.rot(prop.body), {0, prop.kind == "barrel" ? std::max(prop.size.y - radius, 0.0) : 0, 0});
    double l2 = dot(end, end), t = 0;
    for (int i = 0; i < 48 && t < 60; i++) {
      V3 p = mad(origin, direction, t), way = sub(p, center);
      double u = l2 > 1e-9 ? clamp(dot(way, end) / l2, -1, 1) : 0, d = len(mad(way, end, -u)) - radius;
      if (d < 2e-3) { take(prop.body, t); break; }
      t += d;
    }
  }
  return best;
}

Crew::Pick Crew::pick(V3 origin, V3 direction, const Player* except) const {
  Pick best;
  for (const auto& player : list) {
    if (player.get() == except) continue;
    RayHit hit = player->raycast(origin, direction);
    if (hit.bone >= 0 && (best.body < 0 || hit.distance < best.distance)) best = {player.get(), hit.bone, player->body(hit.bone), hit.point, hit.distance};
  }
  V3 point;
  double distance = 0;
  int thing = list[0]->pickProp(origin, direction, point, distance);
  if (thing >= 0 && (best.body < 0 || distance < best.distance)) best = {nullptr, -1, thing, point, distance};
  return best;
}

void Crew::punch(Player& player, V3 origin, V3 direction, double force) {
  World& w = world();
  V3 chest = player.pivot(CHEST);
  Pick hit = pick(origin, direction, &player);
  if (hit.body >= 0 && len(sub(hit.point, chest)) < 2.6) {
    player.punch(hit.body, qrotInv(w.rot(hit.body), sub(hit.point, w.pos(hit.body))), force);
    return;
  }
  V3 way = hit.body >= 0 ? sub(hit.point, chest) : direction;
  way.y = 0;
  V3 ahead = len(way) > 1e-6 ? norm(way) : qrot(qyaw(w.rot(player.body(PELVIS))), {0, 0, 1});
  Player* best = nullptr;
  double least = 1.9;
  for (auto& other : list) {
    V3 to = sub(other->pivot(CHEST), chest);
    double far = len(to);
    if (other.get() != &player && far < least && dot(to, ahead) > 0.5 * far) { best = other.get(); least = far; }
  }
  if (best) player.punch(best->body(CHEST), {0, 0.1, 0}, force);
  else player.punch(-1, mad(chest, ahead, 5), force);
}

}  // namespace demo
