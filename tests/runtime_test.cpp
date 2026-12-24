// usage: runtime_test <repo root> [-v]
// Runs scenarios on DEFAULT.GLB, checks that the physics stays sane, and prints "name hash" for
// runtime.test.mjs, which must reproduce every bit. -v also prints a line "name:step hash" per step.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>

#include "../src/runtime/native/ragdoll.hpp"

using namespace op;

static void check(bool ok, const std::string& what) {
  if (!ok) { std::fprintf(stderr, "FAILED: %s\n", what.c_str()); std::exit(1); }
}

static bool verbose = false;
static constexpr double DT = Ragdoll::DT;

struct Run {
  std::string name;
  Ragdoll r;
  bool print = false;
  bool gentle = true;  // no input that may pull joints open or push limbs into the floor for a moment
  uint32_t hash = 2166136261u;
  int steps = 0;
  double deepest = 0.05;  // that a limb may go under ground, metres
  double gap = 0, depth = 0, worstGap = 0, worstDepth = 0;  // metres: joints open, limbs under ground

  Run(std::string n, const Rig& rig, std::shared_ptr<const Model> m) : name(std::move(n)), r(rig, std::move(m)) {}

  void bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; i++) hash = (hash ^ b[i]) * 16777619u;
  }
  void number(double v) { bytes(&v, 8); }

  std::vector<M4> nodes() const {  // in float precision, as the C API and JS give them
    std::vector<M4> m(r.rig.bodyOf.size());
    r.nodes(m.data());
    for (M4& a : m) for (double& v : a.m) v = (float)v;
    return m;
  }

  void record() {
    const World& w = r.world;
    for (const std::vector<double>* a : {&w.x, &w.q, &w.v, &w.w}) bytes(a->data(), a->size() * 8);
    for (const M4& m : nodes()) for (double v : m.m) { float f = (float)v; bytes(&f, 4); }
    number((int)r.mode);
    for (const Ball& b : r.balls) { number(b.pos.x); number(b.pos.y); number(b.pos.z); }
    if (print) std::printf("%s:%d %08x\n", name.c_str(), steps, (unsigned)hash);

    std::string at = name + " step " + std::to_string(steps++);
    for (const std::vector<double>* a : {&w.x, &w.q, &w.v, &w.w})
      for (double v : *a) check(std::isfinite(v), at + ": not finite");
    gap = depth = 0;
    for (const Joint& j : w.joints) {
      V3 a = add(w.pos(j.a), qrot(w.rot(j.a), j.la)), b = add(w.pos(j.b), qrot(w.rot(j.b), j.lb));
      gap = std::fmax(gap, len(sub(a, b)));
    }
    for (const Probe& p : w.probes)
      for (const Static& s : w.statics)
        if (s.plane()) depth = std::fmax(depth, s.d + p.r - dot(s.n, add(w.pos(p.body), qrot(w.rot(p.body), p.p))));
    worstGap = std::fmax(worstGap, gap);
    worstDepth = std::fmax(worstDepth, depth);
    if (gentle) sane();
  }

  void sane() const {
    check(gap < 0.05, name + ": a joint is " + std::to_string(gap) + " m open at step " + std::to_string(steps));
    check(depth < deepest, name + ": " + std::to_string(depth) + " m under the ground at step " + std::to_string(steps));
  }

  void go(int n, double dt = DT) { for (int i = 0; i < n; i++) { r.step(dt); record(); } }
  void hit(int bone, V3 offset, V3 impulse) { r.hit(bone, add(r.pivot(bone), offset), impulse); }
  void ray(V3 from, V3 dir) {
    RayHit h = r.raycast(from, dir);
    number(h.bone);
    if (h.bone >= 0) { number(h.point.x); number(h.point.y); number(h.point.z); number(h.distance); }
  }
};

struct Scenario { const char* name; std::function<void(Run&)> run; };

static void ground(Run& t) { t.r.world.addPlane({0, 1, 0}, 0, 0.9); }

static const Scenario SCENARIOS[] = {
  {"stand", [](Run& t) { t.record(); ground(t); t.go(240); }},
  {"shoves", [](Run& t) {
    const int bones[] = {CHEST, PELVIS, HEAD, FOREARM_L, THIGH_R, FOOT_L};
    ground(t);
    for (int i = 0; i < 6; i++) {
      t.r.reset({0, 0, 0}, 0.3 * i);
      t.go(20);
      double s, c;
      sincos(i * 1.1, s, c);
      t.hit(bones[i], {0.05 * s, 0.05, 0.05 * c}, {-40 * s, 5, -40 * c});
      t.go(70);
      t.hit(CHEST, {0, 0.1, 0}, {25 * c, 0, -25 * s});
      t.go(20);
    }
  }},
  {"slope", [](Run& t) { t.r.world.addPlane({0.25, 1, 0.12}, 0, 0.8); t.go(300); }},
  {"boxes", [](Run& t) {
    ground(t);
    double s, c;
    sincos(0.35, s, c);
    t.r.world.addBox({0, 0.1, -0.6}, {0, 0, 0, 1}, {0.8, 0.1, 0.2}, 0.8);
    t.r.world.addBox({0.4, 0.2, -1.1}, {s, 0, 0, c}, {0.3, 0.2, 0.3}, 0.5);
    t.r.world.addBox({-0.5, 0.15, 0.7}, {0, s, 0.1, c}, {0.4, 0.15, 0.2}, 1);
    t.r.world.addBox({30, 0, 0}, {0, 0, 0, 1}, {1, 1, 1}, 1);  // out of reach
    t.go(30);
    t.hit(CHEST, {0, 0.1, 0}, {0, 0, -60});
    t.go(150);
    t.r.reset({0, 0, 0.1}, 0.5);
    t.go(20);
    t.hit(HEAD, {0, 0.1, 0}, {-10, 0, 45});
    t.go(150);
    t.r.world.clearStatics();
    ground(t);
    t.go(30);
  }},
  {"inside_box", [](Run& t) {  // starts with the feet deep in a box: must be pushed out
    ground(t);
    t.r.world.addBox({0.1, 0, 0.05}, {0, 0, 0, 1}, {0.4, 0.15, 0.3}, 0.8);
    t.r.world.addBox({0.5, 1, 0}, {0, 0, 0, 1}, {0.2, 0.3, 0.5}, 0.8);
    t.go(180);
  }},
  {"balls", [](Run& t) {
    ground(t);
    t.go(10);
    t.r.addBall({0.1, 1.2, 3}, {0, 1, -11}, 0.11, 3);
    t.go(5, DT * 0.7);
    t.r.addBall({-2, 1.4, 0.1}, {9, 1, 0}, 0.15, 6);
    t.r.addBall({-2.5, 1.4, 0.1}, {12, 1, 0}, 0.05, 0.4);
    t.go(200);
    t.r.reset({0, 0, 0}, 1);  // the balls stay
    t.go(40);
    t.r.removeBalls();
    t.go(20, DT * 0.6);
    t.r.addBall({0, 3, 0}, {0, 0, 0}, 0.2, 5);
    t.go(120);
  }},
  {"grab", [](Run& t) {
    ground(t);
    t.go(15);
    V3 p = add(t.r.pivot(HAND_L), {0, -0.05, 0.02});
    t.r.grab(HAND_L, p);
    for (int i = 0; i < 150; i++) {
      double s, c;
      sincos(i * 0.05, s, c);
      t.r.moveGrab(add(p, {0.5 * s, 0.006 * i, 0.5 - 0.5 * c}));
      t.go(1);
    }
    t.r.release();
    t.go(60);
    p = t.r.pivot(CHEST);
    t.r.grab(CHEST, p);
    t.r.moveGrab(add(p, {0, 1.5, 0}));
    t.go(120);
    t.deepest = 0.08;  // it lands at 5 m/s: about 5 cm is usual for a few frames, 7 cm the most in 600 such drops
    t.r.release();
    t.go(60);
  }},
  {"limp", [](Run& t) {
    ground(t);
    t.r.strength = 0;
    t.go(600);
    double fastest = 0;
    for (int b = 0; b < NUM_BONES; b++) fastest = std::fmax(fastest, len(t.r.world.vel(b)));
    check(fastest < 0.05, "limp: still moving at " + std::to_string(fastest) + " m/s after 10 s");
    check(t.r.mode == Mode::Down, "limp: not down after 10 s");
  }},
  {"weak", [](Run& t) { ground(t); t.r.strength = 0.5; t.go(100); t.hit(CHEST, {0, 0, 0}, {30, 0, 10}); t.go(200); }},
  {"reset", [](Run& t) {
    ground(t);
    t.go(30);
    t.hit(HEAD, {0, 0.1, 0.05}, {0, 0, 80});
    t.go(200, DT * 1.3);
    t.r.reset({2, 0, -1}, 2.2);
    t.record();
    t.go(60);
  }},
  {"pose", [](Run& t) {  // hands the motion of one character to another
    ground(t);
    Run o("", t.r.rig, nullptr);
    ground(o);
    o.hit(CHEST, {0, 0, 0}, {30, 0, 60});
    o.go(25);
    std::vector<M4> before = o.nodes();
    o.go(3);
    std::vector<M4> now = o.nodes();
    t.r.setPoseFromNodes(now.data(), before.data(), 3 * DT);
    t.record();
    t.go(100);
    t.r.setPoseFromNodes(now.data(), nullptr, 0);
    t.record();
    t.go(100);
  }},
  {"variable_dt", [](Run& t) {
    ground(t);
    Rng rng(5);
    for (int i = 0; i < 300; i++) t.go(1, i % 50 == 49 ? 0.4 : i % 17 == 0 ? 0 : rng.range(0.001, 0.045));
  }},
  {"rays", [](Run& t) {
    ground(t);
    Rng rng(9);
    for (int i = 0; i < 60; i++) {
      for (int k = 0; k < 10; k++) {
        double v[6];
        for (int n = 0; n < 6; n++) v[n] = rng.uni();
        V3 from{v[0] * 6 - 3, v[1] * 3, v[2] * 6 - 3}, to{v[3] * 0.6 - 0.3, v[4] * 1.8, v[5] * 0.6 - 0.3};
        t.ray(from, sub(to, from));
      }
      t.go(2);
    }
    check(t.r.raycast({0, 5, 0}, {0, 1, 0}).bone < 0, "a ray away from the body hit it");
  }},
  {"drop", [](Run& t) {  // lands at 9 m/s, which may stretch an arm for a moment
    t.gentle = false;
    ground(t);
    t.r.reset({0, 4, 0}, 0);
    t.hit(HEAD, {0, 0.1, 0}, {0, 0, 40});
    t.go(300);
    check(t.worstGap < 0.1, t.name + ": a joint came apart");
    t.sane();
  }},
  {"bricks", [](Run& t) {  // out of a bent tube, and a ball into a sleeping wall of loose bricks
    t.gentle = false;
    ground(t);
    World& world = t.r.world;
    std::vector<V3> points;
    for (int i = 0; i < 16; i++) points.push_back({0.02 * i * i, 5.2 - 0.6 * i + 0.02 * i * i, -8 + 0.5 * i});
    world.addTube(points, 0.9, 0.2, 0);
    std::vector<int> wall;
    const double inertia[6] = {0.05, 0, 0, 0.1, 0, 0.1};
    for (int i = 0; i < 12; i++) {
      int row = i / 3, body = world.addBody({4 + (i % 3) * 0.52 + (row % 2) * 0.25, 0.125 + row * 0.25, 2.5}, 4, inertia, {0, 0, 0}, {0, 0, 0}, 0.2, 0.7);
      for (int k = 0; k < 8; k++) world.probes.push_back({body, {k & 1 ? 0.23 : -0.23, k & 2 ? 0.105 : -0.105, k & 4 ? 0.105 : -0.105}, 0.02});
      for (int b = 0; b < body; b++) world.pairs.push_back({body, b});
      world.setBox(body, {0.25, 0.125, 0.125});
      world.sleep(body);
      wall.push_back(body);
    }
    t.r.reset({0.1, 4.6, -7.6}, 0.2);
    for (int b = 0; b < NUM_BONES; b++) world.setVel(b, {1, -3, 5});
    t.go(120);
    check(world.asleep(wall[0]), t.name + ": the wall woke up by itself");
    t.r.addBall({4.6, 1, -1}, {0, 1, 11}, 0.15, 9);
    t.go(300);
    check(world.pos(wall[10]).y < 0.8, t.name + ": the ball did not knock the wall down");
    for (int b : wall) check(world.pos(b).y > 0.05 && world.asleep(b), t.name + ": a brick did not come to rest on the ground");
  }},
  {"walls", [](Run& t) {  // nothing gets through a thin wall, a tube, or in between the spheres of a limb
    t.gentle = false;
    ground(t);
    World& world = t.r.world;
    auto fling = [&](V3 v) { for (int b = 0; b < NUM_BONES; b++) world.setVel(b, v); };
    world.addBox({0, 3, 3}, {0, 0, 0, 1}, {6, 3, 0.03}, 0.6);
    for (int i = 0; i < 4; i++) {
      t.r.reset({0, 1, 0}, 1.5 * i);
      fling({0, 2, 15.0 * (i + 1)});
      t.go(60);
      for (int b = 0; b < NUM_BONES; b++) check(world.pos(b).z < 3, t.name + ": a part went through the wall");
    }
    std::vector<V3> points;
    for (int i = 0; i < 60; i++) { double s, c; sincos(0.1 * i, s, c); points.push_back({20 + 5 * c, 12 - 0.18 * i, 5 * s}); }
    world.addTube(points, 1.2, 0.08, 0);
    const Tube& tube = *world.statics.back().tube;
    t.r.reset({25, 10.92, 0.3}, 0);
    fling({0, -4, 25});
    for (int i = 0; i < 90; i++) {
      t.go(1);
      if (i == 20) for (int k = 0; k < 3; k++) t.r.addBall(add(points[1], {0, 0, 0.1 * k}), {0, -5, 30}, 0.3, 60);  // heavy ones that push from behind
      for (int b = 0; b < NUM_BONES; b++) {
        V3 center, way;
        if (tube.nearest(world.pos(b), center, way)) check(len(sub(world.pos(b), center)) < 1.24, t.name + ": a part went through the tube");
      }
    }
    t.r.removeBalls();
    t.r.strength = 0;
    for (int i = -4; i < 5; i++) world.addBox({-20, 0.8, 0.3 * i}, {0, 0, 0, 1}, {3, 0.02, 0.02}, 0.7);
    t.r.reset({-20, 1.2, 0}, 0.4);
    t.go(120);
    t.r.strength = 1;
  }},
  {"abuse", [](Run& t) {  // random input of every kind, some of it absurd
    t.gentle = false;
    ground(t);
    t.r.world.addBox({1, 0.3, 0}, {0, 0.2, 0, 1}, {0.3, 0.3, 0.6}, 0.7);
    Rng rng(77);
    for (int i = 0; i < 150; i++) {
      double v[8];
      for (double& u : v) u = rng.uni();
      V3 a{v[0] * 2 - 1, v[1] * 1.3 - 0.3, v[2] * 2 - 1};
      int bone = (int)(v[3] * NUM_BONES);
      double what = v[4], size = v[5];
      if (what < 0.4) t.hit(bone, mul(a, 0.05), mul(a, 90 * size * size));
      else if (what < 0.5) t.hit(bone, mul(a, 0.1), mul(a, 500));
      else if (what < 0.6) { if (t.r.balls.size() < 5) t.r.addBall(add(t.r.pivot(CHEST), mul(a, 3)), mul(a, -12), 0.05 + 0.15 * size, 0.5 + 8 * size); }
      else if (what < 0.63) t.r.removeBalls();
      else if (what < 0.75) t.r.grab(bone, t.r.pivot(bone));
      else if (what < 0.85) t.r.moveGrab(add(t.r.pivot(bone), a));
      else if (what < 0.92) t.r.release();
      else if (what < 0.96) t.r.reset({a.x, 0, a.z}, 6 * size);
      else t.r.strength = size;
      t.go(1 + (int)(v[6] * 25), 0.004 + 0.026 * v[7]);
    }
    t.r.release();
    t.go(120);
    t.sane();  // it must recover
  }},
};

// The same numbers as in runtime.test.mjs
static Net randomNet(Rng& rng) {
  Net n;
  n.sizes = {NUM_OBS, 40, 24, NUM_ACTIONS};
  auto fill = [&](std::vector<float>& v, size_t size, double lo, double hi) {
    v.resize(size);
    for (float& f : v) f = (float)rng.range(lo, hi);
  };
  fill(n.mean, NUM_OBS, -0.3, 0.3);
  fill(n.invStd, NUM_OBS, 0.5, 2);
  fill(n.outScale, NUM_ACTIONS, 0.1, 0.6);
  fill(n.weights, Net::weightCount(n.sizes), -0.35, 0.35);
  return n;
}

static std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), {}};
}
static const uint8_t* binary(const std::string& s) { return reinterpret_cast<const uint8_t*>(s.data()); }

int main(int argc, char** argv) {
  check(argc > 1, "usage: runtime_test <repo root> [-v]");
  const std::string root = argv[1];
  verbose = argc > 2 && !std::strcmp(argv[2], "-v");
  std::string map = readFile(root + "/assets/RIGMAP.JSON"), glb = readFile(root + "/assets/DEFAULT.GLB");
  std::string trained = readFile(root + "/build/MODEL.BIN");
  Rig rig = Rig::fromGlb(Glb::parse(binary(glb), glb.size()), RigMap::parse(map.data(), map.size()));

  std::vector<std::pair<std::string, std::shared_ptr<const Model>>> models{{"none", nullptr}};
  Rng rng(1234);
  auto random = std::make_shared<Model>();
  random->nets.emplace_back("balance", randomNet(rng));
  random->nets.emplace_back("fall", randomNet(rng));
  random->nets.emplace_back("rise", randomNet(rng));
  models.push_back({"random", random});
  if (!trained.empty()) models.push_back({"trained", std::make_shared<Model>(Model::parse(binary(trained), trained.size()))});

  for (auto& m : models)
    for (const Scenario& s : SCENARIOS) {
      Run a(m.first + "/" + s.name, rig, m.second);
      a.print = verbose;
      s.run(a);
      std::printf("%s %08x\n", a.name.c_str(), (unsigned)a.hash);
      if (verbose) std::fprintf(stderr, "%s: %d steps, joints open %.1f mm, %.1f mm under ground\n", a.name.c_str(), a.steps, a.worstGap * 1000, a.worstDepth * 1000);

      Run b(a.name + " again", rig, m.second);
      s.run(b);
      check(a.hash == b.hash, a.name + " does not repeat");
    }

  // two in one world, thrown at each other
  for (auto& m : models) {
    Run a(m.first + "/two", rig, m.second);
    Ragdoll other(rig, m.second, &a.r);
    for (const Pair& p : a.r.world.pairs) check(p.own || p.slack == 0, a.name + ": two ragdolls may overlap because the second was made inside the first");
    ground(a);
    a.r.reset({0, 0, -1}, 0);
    other.reset({0.1, 0, 1}, 3);
    double energy = 0;
    auto go = [&](int n) {
      for (int i = 0; i < n; i++) {
        (i % 2 ? a.r : other).step(DT);
        a.record();
        a.number((int)other.mode);
        std::vector<M4> nodes(rig.bodyOf.size());
        other.nodes(nodes.data());
        for (const M4& n : nodes) for (double v : n.m) { float f = (float)v; a.bytes(&f, 4); }
        energy = std::fmax(energy, len(other.comVelocity()));
      }
    };
    go(20);
    for (int b = 0; b < NUM_BONES; b++) a.r.hit(b, a.r.pivot(b), {0, 1 / a.r.world.im[b], 9 / a.r.world.im[b]});
    go(40);
    check(energy > 1, a.name + ": the second one did not feel the first");
    other.hit(HEAD, other.pivot(HEAD), {10, 0, 0});
    a.number(other.raycast({0, 5, 1.5}, sub(other.pivot(CHEST), {0, 5, 1.5})).distance);
    a.r.addBall({0, 2, 0}, {0, 0, 3}, 0.1, 2);
    go(60);
    a.r.removeBalls();
    other.reset({1, 0, 1}, 1);
    go(60);
    std::printf("%s %08x\n", a.name.c_str(), (unsigned)a.hash);
  }

  // a used character that is reset behaves like a new one
  for (auto& m : models) {
    Run a(m.first + "/new", rig, m.second), b(m.first + "/used", rig, m.second);
    ground(a);
    ground(b);
    b.hit(HEAD, {0, 0.1, 0}, {20, 0, 50});
    b.go(120, DT * 0.9);
    a.r.reset({1, 0, 1}, 1);
    b.r.reset({1, 0, 1}, 1);
    b.hash = a.hash;
    a.go(120);
    b.go(120);
    check(a.hash == b.hash, m.first + ": reset leaves something behind");
  }
}
