// usage: ppo_test [case...]          all cases by default, see main()
//        ppo_test bench [threads]
// Includes ppo.cpp to reach its internals: build this file alone, with the trainer's flags
//   g++ -std=c++17 -O3 -march=native -ffast-math tests/ppo_test.cpp -pthread
#include <random>
#include "../src/train/ppo.cpp"
using namespace op;

static int failures = 0;
static void check(bool ok, const char* what) {
  printf("%s %s\n", ok ? "  ok    " : "  FAILED", what);
  if (!ok) failures++;
}

// ---- environments

// Swing up a pendulum whose motor is too weak to lift it directly (Gym's Pendulum-v1)
struct Pendulum : Env {
  Random r;
  float angle = 0, speed = 0;  // 0 is upright
  // The first episode is cut short at random. If all envs timed out in the same step, most batches would show
  // one phase of the episode only, with next to no signal in the advantages, and training would be unstable.
  int t = 0, start;
  explicit Pendulum(int i, bool stagger = true) : r{uint64_t(i) + 77} { start = stagger ? int(r.next() % 200) : 0; }
  void reset() override { angle = 3.14159f * (2 * r.uniform() - 1); speed = 2 * r.uniform() - 1; t = start; start = 0; }
  void observe(float* o) override { o[0] = std::cos(angle); o[1] = std::sin(angle); o[2] = speed; }
  Step step(const float* a) override {
    const float u = 2 * a[0], wrapped = angle - 6.2831853f * std::floor(angle / 6.2831853f + 0.5f);
    const float cost = wrapped * wrapped + 0.1f * speed * speed + 0.001f * u * u;
    speed = std::min(8.f, std::max(-8.f, speed + (15 * std::sin(angle) + 3 * u) * 0.05f));
    angle += speed * 0.05f;
    return {-cost, false, ++t >= 200};
  }
};

// Two outputs should follow two inputs, but the env only ever shows left > 0 and right < 0. Mirroring
// swaps the sides and flips the signs, so half of the training data shows the other quadrant.
struct Sided : Env {
  Random r;
  float left = 0, right = 0;
  int t = 0;
  explicit Sided(int i) : r{uint64_t(i)} {}
  void draw() { left = r.uniform(); right = -0.5f * r.uniform(); }
  void reset() override { draw(); t = 0; }
  void observe(float* o) override { o[0] = left; o[1] = right; o[2] = float(t); }
  static float target(float x) { return 0.9f * x * x * (x > 0 ? 1 : -1); }
  Step step(const float* a) override {
    const float e = a[0] - target(left), f = a[1] - target(right);
    draw();
    return {1 - e * e - f * f, ++t == 8, false};
  }
};

// Counts its steps; ends by timeout or by terminal, or breaks
struct Counter : Env {
  int kind, t = 0;
  explicit Counter(int k) : kind(k) {}
  void reset() override { t = 0; }
  void observe(float* o) override { o[0] = float(t); o[1] = kind == 2 && t == 3 ? std::strtof("nan", nullptr) : 1; }
  Step step(const float*) override {
    t++;
    return {kind == 3 && t == 2 ? std::strtof("inf", nullptr) : 1.f, kind == 0 && t == 5, kind == 1 && t == 5};
  }
};

struct Dummy : Env {  // no physics, to time the library alone
  Random r;
  explicit Dummy(int i) : r{uint64_t(i)} {}
  int t = 0;
  void reset() override { t = 0; }
  void observe(float* o) override {
    const uint64_t a = r.next();
    for (int i = 0; i < 130; i++) o[i] = float(int((a >> (i & 31)) & 255) - 128) * 0.01f;
  }
  Step step(const float* a) override { return {a[0], false, ++t == 300}; }
};

template <class E> static std::function<std::unique_ptr<Env>(int)> make() {
  return [](int i) { return std::unique_ptr<Env>(new E(i)); };
}

// ---- tests

static void testMatrix() {
  Random r{5};
  double worst = 0;
  for (int m : {1, 5, 6, 13}) for (int n : {16, 48, 64, 112}) for (int k : {1, 9}) for (int turned : {0, 1}) {
    Buf a, b, c;
    a.assign(size_t(m * k), 0); b.assign(size_t(k * n), 0); c.assign(size_t(m * n), 0);
    for (int i = 0; i < m * k; i++) a.data()[i] = r.normal();
    for (int i = 0; i < k * n; i++) b.data()[i] = r.normal();
    for (int i = 0; i < m * n; i++) c.data()[i] = 1;
    const int rs = turned ? 1 : k, cs = turned ? m : 1;
    gemm(m, n, k, a.data(), rs, cs, b.data(), n, c.data(), n);
    for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) {
      double s = 1;
      for (int p = 0; p < k; p++) s += double(a.data()[i * rs + p * cs]) * b.data()[p * n + j];
      worst = std::max(worst, std::fabs(s - c.data()[i * n + j]));
    }
  }
  check(worst < 1e-5, "matrix product");
}

// Directional derivatives of the loss, per parameter block, along the gradient and along random directions
static void testGradients() {
  PpoConfig c;
  c.policyHidden = {24, 20};
  c.valueHidden = {33, 7};
  c.numEnvs = 40; c.horizon = 8; c.threads = 2;
  c.entropyCoef = 0.05f; c.meanPenalty = 0.3f;
  Ppo ppo(c, 130, 5, make<Dummy>());
  auto& p = *ppo.impl;
  p.policy.randomise(Random{3}, 1);  // means well outside of [-1, 1] too
  PpoStats st;
  p.sample(st);
  p.updateReturnScale();
  Random r{9};
  for (float& a : p.adv) a = r.normal();
  for (size_t i = 0; i < p.policy.count; i++) p.policy.p.data()[i] += 0.02f * r.normal();  // leave ratio = 1
  p.policy.turn();

  auto& w = p.workers[0];
  auto losses = [&](double out[2]) {
    p.clearGradients(w);
    out[0] = p.gradients(p.order.data(), p.B, p.B, w);
    out[1] = w.valueLoss;
  };
  double l[2], hi[2], lo[2], worst = 0;
  losses(l);
  for (int which : {0, 1}) {
    Mlp& net = which ? p.value : p.policy;
    std::vector<float> grad((which ? w.gradV : w.gradP).data(), (which ? w.gradV : w.gradP).data() + net.count);
    const Buf saved = net.p;
    struct Block { size_t from, rows; int cols, pad; };
    std::vector<Block> blocks;
    for (auto& L : net.layers) { blocks.push_back({L.w, size_t(L.in), L.out, L.pad}); blocks.push_back({L.b, 1, L.out, L.pad}); }
    if (!which) blocks.push_back({net.extra, 1, p.A, padded(p.A)});
    for (auto& b : blocks) for (int random = 0; random < 4; random++) {
      std::vector<float> dir(net.count, 0.f);
      double norm = 0, want = 0, gg = 0;
      for (size_t i = 0; i < b.rows; i++) for (int j = 0; j < b.cols; j++) {
        const size_t k = b.from + i * size_t(b.pad) + size_t(j);
        // the random ones are still correlated with the gradient, or the float noise would drown them
        dir[k] = random ? grad[k] * r.uniform() * 2 : grad[k];
        norm += dir[k] * dir[k];
        gg += grad[k] * grad[k];
      }
      norm = std::sqrt(norm);
      if (norm == 0) { check(false, "a block has no gradient"); continue; }
      for (size_t k = 0; k < net.count; k++) { dir[k] /= float(norm); want += dir[k] * grad[k]; }
      const double h = 4e-3;
      for (int side : {1, -1}) {
        for (size_t k = 0; k < net.count; k++) net.p.data()[k] = saved.data()[k] + float(side * h) * dir[k];
        net.turn();
        losses(side > 0 ? hi : lo);
      }
      net.p = saved;
      net.turn();
      const double got = (hi[which] - lo[which]) / (2 * h), error = std::fabs(got - want) / std::sqrt(gg);
      if (error > 0.02) printf("    net %d block at %zu: finite difference %g, gradient %g\n", which, b.from, got, want);
      worst = std::max(worst, error);
    }
  }
  printf("    worst relative error %.2g\n", worst);
  check(worst < 0.02, "gradients match finite differences");
}

static void testEpisodeEnds() {
  PpoConfig c;
  c.policyHidden = c.valueHidden = {16};
  c.numEnvs = 8; c.horizon = 12; c.threads = 3;
  Ppo ppo(c, 2, 1, [](int i) { return std::unique_ptr<Env>(new Counter(i / 2)); });
  auto& p = *ppo.impl;
  PpoStats st;
  p.sample(st);
  auto value = [&](float t) { const std::vector<float> o{t, 1}; return p.valueOf(o.data(), p.workers[0]); };
  bool terminal = true, timeout = true, broken = true, gae = true;
  for (int t = 0; t < 12; t++) {
    const bool end = t % 5 == 4;
    terminal &= p.done[size_t(t)] == end && p.boot[size_t(t)] == 0;
    timeout &= p.done[size_t(24 + t)] == end && std::fabs(p.boot[size_t(24 + t)] - (end ? value(5) : 0)) < 1e-6f;
    broken &= p.done[size_t(48 + t)] == (t % 3 == 2) && p.rew[size_t(48 + t)] == (t % 3 == 2 ? 0 : 1);
    broken &= p.done[size_t(72 + t)] == (t % 2 == 1) && p.rew[size_t(72 + t)] == (t % 2 == 1 ? 0 : 1);
  }
  for (int e : {0, 2}) {  // the returns of the first episode, from the definition
    float next = e ? value(5) : 0, adv = 0;
    for (int t = 4; t >= 0; t--) {
      const float v = value(float(t));
      adv = 1 + c.gamma * next - v + c.gamma * c.lambda * adv;
      next = v;
      gae &= std::fabs(p.adv[size_t(e * 12 + t)] - adv) < 1e-4f;
    }
  }
  check(terminal, "no bootstrap after a terminal state");
  check(timeout, "timeouts bootstrap from the observation before the reset");
  check(gae, "advantages");
  check(broken && st.badSteps == 2 * 4 + 2 * 6, "NaN and infinity end the episode with reward 0 and are counted");
  st = ppo.iterate();
  check(isFinite(st.kl) && isFinite(st.valueLoss) && st.skippedUpdates == 0, "learning survives them");
}

static double pendulumReturn(const Net& net) {
  double total = 0;
  for (int i = 0; i < 100; i++) {
    Pendulum env(1000 + i, false);
    env.reset();
    for (bool end = false; !end;) {
      float o[3];
      env.observe(o);
      double in[3] = {o[0], o[1], o[2]}, out;
      net.forward(in, &out);
      const float a = float(out);
      auto s = env.step(&a);
      total += s.reward;
      end = s.timeout;
    }
  }
  return total / 100;
}

static PpoConfig pendulumConfig() {
  PpoConfig c;
  c.policyHidden = c.valueHidden = {64, 64};
  c.numEnvs = 256; c.horizon = 32; c.minibatch = 2048;
  c.gamma = 0.97f;
  return c;
}

static void testPendulum() {
  const double t0 = seconds();
  Ppo ppo(pendulumConfig(), 3, 1, make<Pendulum>(), {{0, 1, 2}, {1, -1, -1}}, {{0}, {-1}});
  const double before = pendulumReturn(ppo.exportPolicy());
  PpoStats st;
  for (int i = 0; i < 150; i++) {
    st = ppo.iterate();
    if (i % 30 == 29) printf("    iteration %d: return %.0f kl %.4f lr %.1e std %.2f explained %.2f\n", st.iteration, st.episodeReturn, st.kl, st.lr, st.std, st.explainedVariance);
  }
  const Net net = ppo.exportPolicy();
  const double after = pendulumReturn(net);
  printf("    return %.0f -> %.0f in %.1f s\n", before, after, seconds() - t0);
  check(after > -150, "pendulum swing-up solved");

  // The exported network against the one being trained
  auto& p = *ppo.impl;
  auto& w = p.workers[0];
  Random r{4};
  double worst = 0;
  for (int i = 0; i < 1000; i++) {
    const std::vector<float> o{3 * r.normal(), r.normal(), 20 * r.normal()};
    double in[3] = {o[0], o[1], o[2]}, out;
    net.forward(in, &out);
    p.normalise(o.data(), w.x.data());
    worst = std::max(worst, std::fabs(out - std::min(1.f, std::max(-1.f, w.policy.forward(p.policy, w.x.data(), 1)[0]))));
  }
  printf("    worst difference %.2g\n", worst);
  check(worst < 1e-4, "exported network matches the training policy");

  // Fine-tuning from the exported network starts at its quality
  Ppo tuned(pendulumConfig(), 3, 1, make<Pendulum>());
  tuned.loadPolicy(net);
  check(std::fabs(pendulumReturn(tuned.exportPolicy()) - after) < 5, "loadPolicy");
}

static void testMirror() {
  double error[2];
  for (int on : {0, 1}) {
    PpoConfig c = pendulumConfig();
    c.targetKl = 0.006f;
    const Mirror obs = on ? Mirror{{1, 0, 2}, {-1, -1, 1}} : Mirror{}, act = on ? Mirror{{1, 0}, {-1, -1}} : Mirror{};
    Ppo ppo(c, 3, 2, make<Sided>(), obs, act);
    for (int i = 0; i < 80; i++) ppo.iterate();
    const Net net = ppo.exportPolicy();
    Random r{8};
    double task = 0, symmetry = 0;
    for (int i = 0; i < 1000; i++) {
      const double l = r.uniform(), q = -0.5 * r.uniform(), in[3] = {l, q, 3}, flipped[3] = {-q, -l, 3};
      double a[2], b[2];
      net.forward(in, a);
      net.forward(flipped, b);
      task += (std::fabs(a[0] - Sided::target(float(l))) + std::fabs(a[1] - Sided::target(float(q)))) / 2000;
      symmetry += (std::fabs(a[0] + b[1]) + std::fabs(a[1] + b[0])) / 2000;
    }
    printf("    mirroring %s: task error %.3f, asymmetry %.3f\n", on ? "on " : "off", task, symmetry);
    error[on] = symmetry;
    if (on) check(task < 0.03, "mirrored task solved");
  }
  check(error[1] < 0.03 && error[1] < error[0] / 2, "mirroring makes the policy symmetric");
}

static void testReproducible() {
  PpoConfig c = pendulumConfig();
  c.threads = 5;
  const std::string path = "ppo_test_" + std::to_string(std::random_device{}()) + ".ckpt";  // several tests may run at once
  // Each run finds the heap in another state, and the scheduler hands the envs to other threads
  Net first;
  int different = 0;
  for (int run = 0; run < 24; run++) {
    std::vector<std::vector<char>> shift;
    for (int i = 0; i < run; i++) shift.emplace_back(size_t(16 + 16 * (i % 7)));
    Ppo ppo(c, 3, 1, make<Pendulum>());
    for (int i = 0; i < 3; i++) ppo.iterate();
    const Net net = ppo.exportPolicy();
    if (!run) { first = net; ppo.save(path); }
    different += net.weights != first.weights || net.mean != first.mean;
  }
  if (different) printf("    %d of 23 runs differ\n", different);
  check(!different, "same seed, same result");
  Ppo other(c, 3, 1, make<Pendulum>());
  other.load(path);
  check(other.exportPolicy().weights == first.weights && other.iteration() == 3, "checkpoint");
  other.save(path + "2");
  auto slurp = [](const std::string& s) { std::string d; FILE* f = fopen(s.c_str(), "rb"); for (int ch; (ch = fgetc(f)) != EOF;) d += char(ch); fclose(f); return d; };
  check(slurp(path) == slurp(path + "2"), "checkpoint keeps the optimiser and normalisers");
  const PpoStats st = other.iterate();
  check(isFinite(st.kl) && st.iteration == 4, "training goes on after loading");
  c.policyHidden = {64, 32};
  bool thrown = false;
  try { Ppo(c, 3, 1, make<Pendulum>()).load(path); } catch (const std::runtime_error&) { thrown = true; }
  check(thrown, "checkpoint of other sizes rejected");
  remove(path.c_str());
  remove((path + "2").c_str());

  struct Thrower : Pendulum { using Pendulum::Pendulum; Step step(const float*) override { throw std::runtime_error("env"); } };
  thrown = false;
  Ppo bad(pendulumConfig(), 3, 1, make<Thrower>());
  try { bad.iterate(); } catch (const std::runtime_error&) { thrown = true; }
  check(thrown, "exceptions of envs reach the caller");
}

static void bench(int threads) {
  PpoConfig c;
  c.threads = threads;
  Ppo ppo(c, 130, 32, make<Dummy>());
  ppo.iterate();
  double sample = 0, learn = 0;
  for (int i = 0; i < 10; i++) {
    const PpoStats st = ppo.iterate();
    sample = std::max(sample, st.sampleFps);
    learn = std::max(learn, st.learnFps);
    printf("sampling %.2f M/s, learning %.0f k/s through all %d epochs (%.2f M samples/s per epoch)\n", st.sampleFps / 1e6, st.learnFps / 1e3, c.epochs, st.learnFps * c.epochs / 1e6);
  }
  printf("best with %d threads: sampling %.2f M/s, learning %.0f k/s\n", ppo.impl->pool.size(), sample / 1e6, learn / 1e3);
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "bench") { bench(argc > 2 ? atoi(argv[2]) : 0); return 0; }
  const std::pair<const char*, void (*)()> cases[] = {
    {"matrix", testMatrix}, {"gradients", testGradients}, {"ends", testEpisodeEnds},
    {"reproducible", testReproducible}, {"mirror", testMirror}, {"pendulum", testPendulum}};
  int ran = 0;
  for (auto& [name, test] : cases)
    if (argc < 2 || std::find(argv + 1, argv + argc, std::string(name)) != argv + argc) { test(); ran++; }
  if (ran < argc - 1) { printf("unknown case\n"); return 2; }
  printf(failures ? "%d FAILED\n" : "ppo: all passed\n", failures);
  return failures != 0;
}
