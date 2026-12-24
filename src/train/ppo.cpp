#include "ppo.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>

namespace op {
namespace ppo {

// ---- numbers -------------------------------------------------------------------------------------

// NaN, infinity or an absurd magnitude. Tested on the bits because -ffast-math assumes NaN never happens.
bool bad(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return (b & 0x7fffffffu) > 0x49742400u;  // the bits of 1e6f
}
bool isFinite(double x) {
  uint64_t b;
  std::memcpy(&b, &x, 8);
  return (b >> 52 & 0x7ff) != 0x7ff;
}

struct Random {  // splitmix64
  uint64_t s;
  uint64_t next() {
    uint64_t z = s += 0x9E3779B97F4A7C15u;
    z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9u;
    z = (z ^ z >> 27) * 0x94D049BB133111EBu;
    return z ^ z >> 31;
  }
  float uniform() { return float((next() >> 40) + 1) * 0x1p-24f; }  // (0, 1]
  float normal() {
    return std::sqrt(-2 * std::log(uniform())) * std::cos(6.2831853f * uniform());
  }
};
Random randomFor(uint64_t seed, uint64_t a, uint64_t b) {
  Random r{seed};
  r.s = r.next() ^ a * 0xD1342543DE82EF95u;
  r.s = r.next() ^ b * 0xAF251AF3B0F025B5u;
  return r;
}

constexpr int PAD = 16;  // rows of internal matrices are padded to whole cache lines; the padding is never read back
int padded(int n) { return (n + PAD - 1) / PAD * PAD; }

// All arrays in this file start on a cache line and keep clear of their neighbours. GCC emits two versions of many
// loops and picks one at run time: vectorised, or scalar if the arrays are misaligned or so close that they might
// overlap. With -ffast-math the two round differently, so with plain vectors results would depend on the heap's
// layout and on which thread's scratch memory was used.
template <class T>
struct Apart {
  using value_type = T;
  static constexpr size_t GUARD = 256;  // bytes on both sides, more than any vectorised step
  static constexpr std::align_val_t LINE{64};
  Apart() = default;
  template <class U> Apart(const Apart<U>&) {}
  T* allocate(size_t n) { return reinterpret_cast<T*>(static_cast<char*>(::operator new(n * sizeof(T) + 2 * GUARD, LINE)) + GUARD); }
  void deallocate(T* p, size_t) { ::operator delete(reinterpret_cast<char*>(p) - GUARD, LINE); }
  template <class U> bool operator==(const Apart<U>&) const { return true; }
  template <class U> bool operator!=(const Apart<U>&) const { return false; }
};
template <class T> using Array = std::vector<T, Apart<T>>;
using Buf = Array<float>;

// ---- matrix product ------------------------------------------------------------------------------

#ifdef __AVX512F__
constexpr int LANES = 16, VECS = 4;  // 24 accumulators, 4 loads and a broadcast in 32 registers
#else
constexpr int LANES = 8, VECS = 2;   // 12 + 2 + 1 in 16 registers
#endif
constexpr int ROWS = 6;
typedef float Vec __attribute__((vector_size(LANES * 4)));
typedef float VecU __attribute__((vector_size(LANES * 4), aligned(4), may_alias));

template <int R, int V>
void kernel(int k, const float* a, ptrdiff_t ars, ptrdiff_t acs, const float* b, ptrdiff_t bs, float* c, ptrdiff_t cs) {
  Vec s[R][V];
#pragma GCC unroll 8
  for (int r = 0; r < R; r++)
#pragma GCC unroll 8
    for (int v = 0; v < V; v++) s[r][v] = *reinterpret_cast<const VecU*>(c + r * cs + v * LANES);
  for (int p = 0; p < k; p++, a += acs, b += bs) {
    Vec bv[V];
#pragma GCC unroll 8
    for (int v = 0; v < V; v++) bv[v] = *reinterpret_cast<const VecU*>(b + v * LANES);
#pragma GCC unroll 8
    for (int r = 0; r < R; r++) {
      const float x = a[r * ars];
#pragma GCC unroll 8
      for (int v = 0; v < V; v++) s[r][v] += x * bv[v];
    }
  }
#pragma GCC unroll 8
  for (int r = 0; r < R; r++)
#pragma GCC unroll 8
    for (int v = 0; v < V; v++) *reinterpret_cast<VecU*>(c + r * cs + v * LANES) = s[r][v];
}

template <int R, int V>
void pickKernel(int r, int v, int k, const float* a, ptrdiff_t ars, ptrdiff_t acs, const float* b, ptrdiff_t bs, float* c, ptrdiff_t cs) {
  if constexpr (R > 1) if (r < R) return pickKernel<R - 1, V>(r, v, k, a, ars, acs, b, bs, c, cs);
  if constexpr (V > 1) if (v < V) return pickKernel<R, V - 1>(r, v, k, a, ars, acs, b, bs, c, cs);
  kernel<R, V>(k, a, ars, acs, b, bs, c, cs);
}

// C[m][n] += A[m][k] * B[k][n]. B and C are row-major with padded rows; A[i][p] = a[i * ars + p * acs], so
// that it can be a transposed matrix.
void gemm(int m, int n, int k, const float* a, ptrdiff_t ars, ptrdiff_t acs, const float* b, ptrdiff_t bs, float* c, ptrdiff_t cs) {
  for (int j = 0; j < n; j += VECS * LANES) {
    const int v = std::min(VECS, (n - j + LANES - 1) / LANES);
    for (int i = 0; i < m; i += ROWS)
      pickKernel<ROWS, VECS>(std::min(ROWS, m - i), v, k, a + i * ars, ars, acs, b + j, bs, c + i * cs + j, cs);
  }
}

// ---- networks ------------------------------------------------------------------------------------

constexpr int BLOCK = 96;  // samples per pass through a network, so that its activations stay in L2

// Parameters are stored transposed, W[in][padded out], then b[padded out]: the order gemm wants for the
// forward pass and for the gradient. `extra` more parameters follow (the policy's log std).
struct Mlp {
  struct Layer { int in, out, pad; size_t w, b; };
  std::vector<Layer> layers;
  size_t extra = 0, count = 0;
  Buf p, m, v, g;            // parameters, Adam moments, gradient
  std::vector<Buf> turned;   // W[out][padded in] per layer, for the backward pass
  int64_t steps = 0;

  int in() const { return layers[0].in; }
  int out() const { return layers.back().out; }
  int outPad() const { return layers.back().pad; }

  void init(const std::vector<int>& sizes, int extras) {
    for (size_t l = 1; l < sizes.size(); l++) {
      const int pad = padded(sizes[l]);
      const size_t w = count, b = w + size_t(sizes[l - 1]) * size_t(pad);
      layers.push_back({sizes[l - 1], sizes[l], pad, w, b});
      count = b + size_t(pad);
    }
    extra = count;
    count += size_t(padded(extras));
    for (Buf* x : {&p, &m, &v, &g}) x->assign(count, 0.f);
    turned.resize(layers.size());
    for (size_t l = 0; l < layers.size(); l++) turned[l].resize(size_t(layers[l].out) * size_t(padded(layers[l].in)));
  }

  void randomise(Random r, float lastGain) {
    for (auto& L : layers) {
      const float std = (&L == &layers.back() ? lastGain : 1.4f) / std::sqrt(float(L.in));
      for (int i = 0; i < L.in; i++)
        for (int o = 0; o < L.out; o++) p.data()[L.w + size_t(i * L.pad + o)] = std * r.normal();
      std::fill_n(p.data() + L.b, L.out, 0.f);
    }
    restart();
  }

  void restart() {  // forget the optimiser state
    m.assign(count, 0.f);
    v.assign(count, 0.f);
    steps = 0;
    turn();
  }

  void turn() {
    for (size_t l = 1; l < layers.size(); l++) {  // the first layer needs no gradient for its input
      const Layer& L = layers[l];
      const int pad = padded(L.in);
      const float* w = p.data() + L.w;
      float* t = turned[l].data();
      for (int i = 0; i < L.in; i++) for (int o = 0; o < L.out; o++) t[o * pad + i] = w[i * L.pad + o];
    }
  }

  void adam(float lr, float gradScale) {
    constexpr float b1 = 0.9f, b2 = 0.999f;
    steps++;
    const float c1 = float(1 / (1 - std::pow(double(b1), double(steps)))), c2 = float(1 / (1 - std::pow(double(b2), double(steps))));
    float *__restrict P = p.data(), *__restrict M = m.data(), *__restrict S = v.data();
    const float* __restrict G = g.data();
    for (size_t i = 0; i < count; i++) {
      const float d = G[i] * gradScale;
      M[i] = b1 * M[i] + (1 - b1) * d + 1e-30f;  // the offset keeps unused moments from becoming slow denormals
      S[i] = b2 * S[i] + (1 - b2) * d * d + 1e-30f;
      P[i] -= lr * (M[i] * c1) / (std::sqrt(S[i] * c2) + 1e-5f);
    }
    turn();
  }
};

struct Pass {  // one thread's activations for up to BLOCK samples
  std::vector<Buf> y, slope, delta;
  void init(const Mlp& net) {
    for (auto* v : {&y, &slope, &delta}) {
      v->resize(net.layers.size());
      for (size_t l = 0; l < v->size(); l++) (*v)[l].assign(size_t(BLOCK) * size_t(net.layers[l].pad), 0.f);
    }
  }

  // Returns the outputs, n rows of net.outPad()
  float* forward(const Mlp& net, const float* x, int n) {
    int stride = net.in();
    for (size_t l = 0; l < net.layers.size(); l++) {
      const auto& L = net.layers[l];
      float *__restrict Y = y[l].data(), *__restrict D = slope[l].data();
      for (int i = 0; i < n; i++) std::memcpy(Y + i * L.pad, net.p.data() + L.b, size_t(L.pad) * 4);
      gemm(n, L.out, L.in, x, stride, 1, net.p.data() + L.w, L.pad, Y, L.pad);
      if (l + 1 < net.layers.size())
        for (int i = 0; i < n * L.pad; i++) {
          const float v = std::min(3.f, std::max(-3.f, Y[i])), u = v * v, q = 1 / (9 + 3 * u), d = (9 - u) * q;
          Y[i] = v * (9 + u * (1 / 3.f)) * q;
          D[i] = d * d;
        }
      x = Y;
      stride = L.pad;
    }
    return y.back().data();
  }

  // Call after forward() with the loss gradient for the outputs in delta.back(); adds to grad
  void backward(const Mlp& net, const float* x0, int n, float* grad) {
    for (size_t l = net.layers.size(); l-- > 0;) {
      const auto& L = net.layers[l];
      const float* d = delta[l].data();
      const float* x = l ? y[l - 1].data() : x0;
      const int stride = l ? net.layers[l - 1].pad : net.in();
      gemm(L.in, L.out, n, x, 1, stride, d, L.pad, grad + L.w, L.pad);
      float* __restrict gb = grad + L.b;
      for (int i = 0; i < n; i++) for (int o = 0; o < L.pad; o++) gb[o] += d[i * L.pad + o];
      if (!l) break;
      float* __restrict e = delta[l - 1].data();
      const float* __restrict s = slope[l - 1].data();
      std::fill_n(e, n * stride, 0.f);
      gemm(n, L.in, L.out, d, L.pad, 1, net.turned[l].data(), stride, e, stride);
      for (int i = 0; i < n * stride; i++) e[i] *= s[i];
    }
  }
};

// ---- threads -------------------------------------------------------------------------------------

class Pool {
 public:
  explicit Pool(int n) : errors(size_t(n)) {
    for (int i = 1; i < n; i++) threads.emplace_back([this, i] { loop(i); });
  }
  ~Pool() {
    { std::lock_guard<std::mutex> l(mutex); quit = true; }
    wake.notify_all();
    for (auto& t : threads) t.join();
  }
  int size() const { return int(errors.size()); }

  // Calls f(0) .. f(size - 1), each on its own thread, the first one on the calling thread
  void run(const std::function<void(int)>& f) {
    {
      std::lock_guard<std::mutex> l(mutex);
      job = &f;
      left = size() - 1;
      round++;
    }
    wake.notify_all();
    call(0);
    std::unique_lock<std::mutex> l(mutex);
    done.wait(l, [&] { return left == 0; });
    for (auto& e : errors) if (e) { auto x = e; for (auto& y : errors) y = nullptr; std::rethrow_exception(x); }
  }

  // Calls f(0) .. f(n - 1), each on the next free thread
  void each(int n, const std::function<void(int item, int worker)>& f) {
    std::atomic<int> next{0};
    run([&](int w) { for (int i; (i = next++) < n;) f(i, w); });
  }

 private:
  std::vector<std::thread> threads;
  std::vector<std::exception_ptr> errors;
  std::mutex mutex;
  std::condition_variable wake, done;
  const std::function<void(int)>* job = nullptr;
  int left = 0;
  uint64_t round = 0;
  bool quit = false;

  void call(int i) { try { (*job)(i); } catch (...) { errors[size_t(i)] = std::current_exception(); } }
  void loop(int i) {
    for (uint64_t seen = 0;;) {
      {
        std::unique_lock<std::mutex> l(mutex);
        wake.wait(l, [&] { return quit || round != seen; });
        if (quit) return;
        seen = round;
      }
      call(i);
      std::lock_guard<std::mutex> l(mutex);
      if (--left == 0) done.notify_one();
    }
  }
};

double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

}  // namespace ppo
using namespace ppo;

// ---- PPO -----------------------------------------------------------------------------------------

struct Ppo::Impl {
  static constexpr int GROUP = ROWS;           // envs stepped together, so that inference fills the kernel
  static constexpr double MAX_COUNT = 5e7;     // the observation normaliser keeps adapting at this rate

  PpoConfig cfg;
  int O, A, N, T, B;                           // observation, action, envs, horizon, batch
  Mirror obsMirror, actMirror;
  std::vector<std::unique_ptr<Env>> envs;
  Pool pool;
  Mlp policy, value;
  int iterations = 0;
  bool started = false;

  // Observation normaliser; mean and invStd are what the networks see and only change between iterations
  double count = 0;
  Array<double> obsMean, obsVar;
  Array<float> mean, invStd;
  double retMean = 0, retStd = 1;              // the value network predicts (return - retMean) / retStd

  // The batch: sample (env e, time t) is row e * T + t
  Array<float> raw;                      // current observation per env
  Array<float> obs, act, mu, logp, val, boot, rew, adv, ret;
  Array<uint8_t> done;
  Array<float> oldLogStd;
  Array<int> epLen;
  Array<double> epRet;
  Array<int> order;
  double lastLen = 0, lastRet = 0;

  struct Tally {                               // per group of envs, merged in order: independent of timing
    double reward = 0, len = 0, ret = 0;
    int episodes = 0, bad = 0;
    Array<double> sum, sq;               // observations relative to obsMean
  };
  std::vector<Tally> tallies;

  struct Worker {
    Pass policy, value;
    Buf gradP, gradV;
    Array<float> x, scratch;
    double kl = 0, valueLoss = 0, normP = 0, normV = 0;
  };
  std::vector<Worker> workers;

  static int threadCount(int n) { return n > 0 ? n : std::max(1, int(std::thread::hardware_concurrency())); }

  Impl(const PpoConfig& c, int o, int a, const std::function<std::unique_ptr<Env>(int)>& makeEnv, Mirror om, Mirror am)
      : cfg(c), O(o), A(a), N(c.numEnvs), T(c.horizon), B(N * T), obsMirror(std::move(om)), actMirror(std::move(am)), pool(threadCount(c.threads)) {
    if (O < 1 || A < 1 || N < 1 || T < 1 || cfg.minibatch < 1 || cfg.epochs < 1) throw std::runtime_error("ppo: bad configuration");
    checkMirror(obsMirror, O);
    checkMirror(actMirror, A);
    auto sizes = [&](const std::vector<int>& hidden, int out) {
      std::vector<int> s{O};
      s.insert(s.end(), hidden.begin(), hidden.end());
      s.push_back(out);
      return s;
    };
    policy.init(sizes(cfg.policyHidden, A), A);
    value.init(sizes(cfg.valueHidden, 1), 0);
    policy.randomise(randomFor(cfg.seed, 1, 0), 0.01f);
    value.randomise(randomFor(cfg.seed, 2, 0), 1);
    std::fill_n(logStd(), A, cfg.initLogStd);
    obsMean.assign(size_t(O), 0);
    obsVar.assign(size_t(O), 1);
    refreshNormaliser();

    const size_t b = size_t(B);
    raw.resize(size_t(N * O));
    obs.resize(b * size_t(O));
    act.resize(b * size_t(A));
    mu.resize(b * size_t(A));
    for (auto* v : {&logp, &val, &boot, &rew, &adv, &ret}) v->resize(b);
    done.resize(b);
    epLen.resize(size_t(N));
    epRet.resize(size_t(N));
    for (int i = 0; i < B; i++) order.push_back(i);
    tallies.resize(size_t((N + GROUP - 1) / GROUP));
    workers.resize(size_t(pool.size()));
    for (auto& w : workers) {
      w.policy.init(policy);
      w.value.init(value);
      w.gradP.resize(policy.count);
      w.gradV.resize(value.count);
      w.x.resize(size_t(BLOCK * O));
      w.scratch.resize(size_t(std::max(O, A)));
    }
    for (int i = 0; i < N; i++) envs.push_back(makeEnv(i));
  }

  float* logStd() { return policy.p.data() + policy.extra; }
  const float* logStd() const { return policy.p.data() + policy.extra; }

  static void checkMirror(const Mirror& m, int n) {
    if (m.index.empty() && m.sign.empty()) return;
    std::vector<int> seen(m.index);
    std::sort(seen.begin(), seen.end());
    bool ok = int(m.index.size()) == n && int(m.sign.size()) == n;
    for (int i = 0; ok && i < n; i++) ok = seen[size_t(i)] == i && std::fabs(m.sign[size_t(i)]) == 1;
    if (!ok) throw std::runtime_error("ppo: a mirror must be a permutation with signs of +-1");
  }

  void refreshNormaliser() {
    mean.assign(obsMean.begin(), obsMean.end());
    invStd.resize(size_t(O));
    for (size_t i = 0; i < size_t(O); i++) invStd[i] = float(1 / (std::sqrt(obsVar[i]) + 0.01));
  }
  void normalise(const float* __restrict in, float* __restrict out) const {
    const float *__restrict m = mean.data(), *__restrict s = invStd.data();
    for (int i = 0; i < O; i++) out[i] = std::min(5.f, std::max(-5.f, (in[i] - m[i]) * s[i]));
  }

  // ---- sampling

  bool mirrored(int e) const { return e & 1; }

  // Reads the observation of env e into out; false (and zeros) if it is unusable
  bool observe(int e, float* out, Array<float>& tmp) {
    const bool flip = mirrored(e) && !obsMirror.index.empty();
    float* o = flip ? tmp.data() : out;
    std::fill_n(o, O, 0.f);
    envs[size_t(e)]->observe(o);
    bool ok = true;
    for (int i = 0; i < O; i++) ok &= !bad(o[i]);
    if (!ok) std::fill_n(out, O, 0.f);
    else if (flip) for (int i = 0; i < O; i++) out[i] = obsMirror.sign[size_t(i)] * o[obsMirror.index[size_t(i)]];
    return ok;
  }

  void restartEnv(int e, Worker& w, Tally& tally) {
    envs[size_t(e)]->reset();
    epLen[size_t(e)] = 0;
    epRet[size_t(e)] = 0;
    if (!observe(e, &raw[size_t(e * O)], w.scratch)) tally.bad++;
  }

  float valueOf(const float* o, Worker& w) {  // of one raw observation
    normalise(o, w.x.data());
    return w.value.forward(value, w.x.data(), 1)[0] * float(retStd) + float(retMean);
  }

  // The whole horizon for one group of envs, up to the advantages
  void sampleGroup(int group, Worker& w) {
    Tally& tally = tallies[size_t(group)];
    tally = {};
    tally.sum.assign(size_t(O), 0);
    tally.sq.assign(size_t(O), 0);
    const int e0 = group * GROUP, n = std::min(GROUP, N - e0);
    const float* ls = oldLogStd.data();
    const float logNorm = -0.9189385f * float(A);
    std::vector<Random> rng;
    for (int j = 0; j < n; j++) {
      rng.push_back(randomFor(cfg.seed, 3 + uint64_t(iterations), uint64_t(e0 + j)));
      if (!started) restartEnv(e0 + j, w, tally);
    }

    for (int t = 0; t < T; t++) {
      for (int j = 0; j < n; j++) {
        const float* o = &raw[size_t((e0 + j) * O)];
        for (int i = 0; i < O; i++) {
          const double d = o[i] - obsMean[size_t(i)];
          tally.sum[size_t(i)] += d;
          tally.sq[size_t(i)] += d * d;
        }
        normalise(o, &w.x[size_t(j * O)]);
        std::copy_n(&w.x[size_t(j * O)], O, &obs[size_t((e0 + j) * T + t) * size_t(O)]);
      }
      const float* means = w.policy.forward(policy, w.x.data(), n);
      const float* values = w.value.forward(value, w.x.data(), n);
      for (int j = 0; j < n; j++) val[size_t((e0 + j) * T + t)] = values[j * value.outPad()] * float(retStd) + float(retMean);

      for (int j = 0; j < n; j++) {
        const int e = e0 + j;
        const size_t k = size_t(e * T + t);
        const float* m = means + j * policy.outPad();
        float *a = &act[k * size_t(A)], *send = w.scratch.data(), lp = logNorm;
        const bool flip = mirrored(e) && !actMirror.index.empty();
        for (int i = 0; i < A; i++) {
          const float z = rng[size_t(j)].normal();
          a[i] = m[i] + std::exp(ls[i]) * z;
          lp -= 0.5f * z * z + ls[i];
          const float c = std::min(1.f, std::max(-1.f, a[i]));
          if (flip) send[actMirror.index[size_t(i)]] = actMirror.sign[size_t(i)] * c;
          else send[i] = c;
        }
        std::copy_n(m, A, &mu[k * size_t(A)]);
        logp[k] = lp;

        Env::Step s = envs[size_t(e)]->step(send);
        float* o = &raw[size_t(e * O)];
        // The final observation of a timeout is read before the reset, for its value
        bool ok = !bad(s.reward);
        if (ok && !s.terminal) ok = observe(e, o, w.scratch);
        if (!ok) { s = {0, true, false}; tally.bad++; }
        rew[k] = s.reward;
        done[k] = s.terminal || s.timeout;
        boot[k] = done[k] && !s.terminal ? valueOf(o, w) : 0;
        tally.reward += s.reward;
        epLen[size_t(e)]++;
        epRet[size_t(e)] += s.reward;
        if (done[k]) {
          tally.episodes++;
          tally.len += epLen[size_t(e)];
          tally.ret += epRet[size_t(e)];
          restartEnv(e, w, tally);
        }
      }
    }

    for (int e = e0; e < e0 + n; e++) {
      float next = valueOf(&raw[size_t(e * O)], w), gae = 0;
      for (int t = T; t-- > 0;) {
        const size_t k = size_t(e * T + t);
        if (done[k]) { next = boot[k]; gae = 0; }
        gae = rew[k] + cfg.gamma * next - val[k] + cfg.gamma * cfg.lambda * gae;
        adv[k] = gae;
        ret[k] = gae + val[k];
        next = val[k];
      }
    }
  }

  void sample(PpoStats& st) {
    oldLogStd.assign(logStd(), logStd() + A);
    pool.each(int(tallies.size()), [&](int g, int w) { sampleGroup(g, workers[size_t(w)]); });
    started = true;
    double len = 0, total = 0;
    for (auto& t : tallies) {
      st.reward += t.reward / B;
      st.episodes += t.episodes;
      st.badSteps += t.bad;
      len += t.len;
      total += t.ret;
    }
    if (st.episodes) { lastLen = len / st.episodes; lastRet = total / st.episodes; }
    st.episodeLength = lastLen;
    st.episodeReturn = lastRet;
  }

  void updateNormaliser() {  // Chan's formula for merging the batch into the running moments
    const double total = count + B;
    for (size_t i = 0; i < size_t(O); i++) {
      double s = 0, q = 0;
      for (auto& t : tallies) { s += t.sum[i]; q += t.sq[i]; }
      const double d = s / B, var = std::max(0.0, q / B - d * d);
      obsVar[i] = (obsVar[i] * count + var * B) / total + d * d * count * B / (total * total);
      obsMean[i] += d * B / total;
    }
    count = std::min(total, MAX_COUNT);
    refreshNormaliser();
  }

  // Follows the scale of the returns, and corrects the last layer so that the predicted values do not change
  void updateReturnScale() {
    double m = 0, s = 0;
    for (float r : ret) m += r;
    m /= B;
    for (float r : ret) s += (r - m) * (r - m);
    s = std::sqrt(s / B);
    const double k = iterations ? 0.1 : 1, newMean = retMean + k * (m - retMean), newStd = std::max(1e-3, retStd + k * (s - retStd));
    const auto& L = value.layers.back();
    float *w = value.p.data() + L.w, *b = value.p.data() + L.b;
    for (int i = 0; i < L.in * L.pad; i++) w[i] *= float(retStd / newStd);
    b[0] = float((b[0] * retStd + retMean - newMean) / newStd);
    value.turn();
    retMean = newMean;
    retStd = newStd;
  }

  // ---- learning

  // Adds the gradient of the mean loss over `rows` (a part of a minibatch of size total) to w.gradP and
  // w.gradV; returns that part of the policy loss
  double gradients(const int* rows, int n, int total, Worker& w) {
    const float scale = 1 / float(total);
    const float *ls = logStd(), *ols = oldLogStd.data();
    Array<float> inv(static_cast<size_t>(A)), klVar(static_cast<size_t>(A));
    float logNorm = -0.9189385f * float(A), klConst = -0.5f * float(A);
    for (int i = 0; i < A; i++) {
      inv[size_t(i)] = std::exp(-ls[i]);
      klVar[size_t(i)] = std::exp(2 * ols[i]);
      logNorm -= ls[i];
      klConst += ls[i] - ols[i];
    }
    float* gradLs = w.gradP.data() + policy.extra;
    double loss = 0;
    for (int at = 0; at < n; at += BLOCK) {
      const int m = std::min(BLOCK, n - at);
      for (int j = 0; j < m; j++) std::memcpy(&w.x[size_t(j * O)], &obs[size_t(rows[at + j]) * size_t(O)], size_t(O) * 4);

      const float* out = w.policy.forward(policy, w.x.data(), m);
      float* delta = w.policy.delta.back().data();
      for (int j = 0; j < m; j++) {
        const size_t k = size_t(rows[at + j]);
        const float *__restrict u = out + j * policy.outPad(), *__restrict a = &act[k * size_t(A)], *__restrict u0 = &mu[k * size_t(A)];
        const float *__restrict is = inv.data(), *__restrict kv = klVar.data();
        float* __restrict d = delta + j * policy.outPad();
        float zz = 0, kl = klConst, excess = 0;
        for (int i = 0; i < A; i++) {
          const float z = (a[i] - u[i]) * is[i], du = u[i] - u0[i], e = std::max(0.f, std::fabs(u[i]) - 1);
          zz += z * z;
          kl += 0.5f * (kv[i] + du * du) * is[i] * is[i];
          excess += e * e;
        }
        const float ratio = std::exp(std::min(20.f, logNorm - 0.5f * zz - logp[k]));
        const float plain = ratio * adv[k], clipped = std::min(1 + cfg.clip, std::max(1 - cfg.clip, ratio)) * adv[k];
        const float push = plain <= clipped ? -plain * scale : 0;  // d loss / d log-prob
        for (int i = 0; i < A; i++) {
          const float z = (a[i] - u[i]) * is[i], e = std::max(0.f, std::fabs(u[i]) - 1);
          d[i] = push * z * is[i] + 2 * cfg.meanPenalty * scale * std::copysign(e, u[i]);
          gradLs[i] += push * (z * z - 1);
        }
        w.kl += kl * scale;
        loss += (cfg.meanPenalty * excess - std::min(plain, clipped)) * scale;
      }
      w.policy.backward(policy, w.x.data(), m, w.gradP.data());

      const float* v = w.value.forward(value, w.x.data(), m);
      delta = w.value.delta.back().data();
      for (int j = 0; j < m; j++) {
        const float target = (ret[size_t(rows[at + j])] - float(retMean)) / float(retStd);
        const float e = v[j * value.outPad()] - target;
        delta[j * value.outPad()] = e * scale;
        w.valueLoss += 0.5f * e * e * scale;
      }
      w.value.backward(value, w.x.data(), m, w.gradV.data());
    }
    for (int i = 0; i < A; i++) {  // entropy bonus
      gradLs[i] -= cfg.entropyCoef * float(n) * scale;
      loss -= cfg.entropyCoef * ls[i] * float(n) * scale;
    }
    return loss;
  }

  void clearGradients(Worker& w) const {
    std::fill_n(w.gradP.data(), policy.count, 0.f);
    std::fill_n(w.gradV.data(), value.count, 0.f);
    w.kl = w.valueLoss = 0;
  }

  // Sums thread i's slice of all threads' gradients; returns its squared norm
  double reduce(Mlp& net, Buf Worker::*grad, int i) {
    const size_t lines = net.count / PAD, a = lines * size_t(i) / workers.size() * PAD, b = lines * size_t(i + 1) / workers.size() * PAD;
    float* __restrict g = net.g.data();
    std::fill(g + a, g + b, 0.f);
    for (auto& w : workers) {
      const float* __restrict s = (w.*grad).data();
      for (size_t k = a; k < b; k++) g[k] += s[k];
    }
    double sum = 0;
    for (size_t k = a; k < b; k++) sum += double(g[k]) * g[k];
    return sum;
  }

  void learn(PpoStats& st) {
    double m = 0, s = 0;
    for (float a : adv) m += a;
    m /= B;
    for (float a : adv) s += (a - m) * (a - m);
    s = std::sqrt(s / B) + 1e-8;
    for (float& a : adv) a = float((a - m) / s);

    const int batches = std::max(1, B / cfg.minibatch);
    Random shuffle = randomFor(cfg.seed, 3 + uint64_t(iterations), ~0ull);
    for (int epoch = 0; epoch < cfg.epochs; epoch++) {
      for (int i = B - 1; i > 0; i--) std::swap(order[size_t(i)], order[shuffle.next() % uint64_t(i + 1)]);
      st.kl = st.valueLoss = 0;  // reported for the last epoch
      for (int b = 0; b < batches; b++) {
        const int from = int(int64_t(B) * b / batches), n = int(int64_t(B) * (b + 1) / batches) - from;
        pool.run([&](int i) {
          Worker& w = workers[size_t(i)];
          const int lo = int(int64_t(n) * i / pool.size()), hi = int(int64_t(n) * (i + 1) / pool.size());
          clearGradients(w);
          gradients(&order[size_t(from + lo)], hi - lo, n, w);
        });
        pool.run([&](int i) {
          Worker& w = workers[size_t(i)];
          w.normP = reduce(policy, &Worker::gradP, i);
          w.normV = reduce(value, &Worker::gradV, i);
        });
        double kl = 0, normP = 0, normV = 0, valueLoss = 0;
        for (auto& w : workers) { kl += w.kl; valueLoss += w.valueLoss; normP += w.normP; normV += w.normV; }
        if (!isFinite(normP) || !isFinite(normV) || !isFinite(kl)) { st.skippedUpdates++; continue; }
        st.kl += kl / batches;
        st.valueLoss += valueLoss / batches;
        auto limit = [&](double sq) { return float(std::min(1.0, cfg.maxGradNorm / (std::sqrt(sq) + 1e-6))); };
        policy.adam(cfg.lr, limit(normP));
        value.adam(cfg.valueLr, limit(normV));
        for (int i = 0; i < A; i++) logStd()[i] = std::min(0.f, std::max(cfg.minLogStd, logStd()[i]));
      }
    }
  }

  PpoStats iterate() {
    PpoStats st;
    const double t0 = seconds();
    sample(st);
    const double t1 = seconds();
    double mr = 0, me = 0, vr = 0, ve = 0;
    for (size_t k = 0; k < size_t(B); k++) { mr += ret[k]; me += ret[k] - val[k]; }
    mr /= B;
    me /= B;
    for (size_t k = 0; k < size_t(B); k++) {
      vr += (ret[k] - mr) * (ret[k] - mr);
      ve += (ret[k] - val[k] - me) * (ret[k] - val[k] - me);
    }
    st.explainedVariance = 1 - ve / (vr + 1e-12);
    updateReturnScale();
    learn(st);
    updateNormaliser();
    const double t2 = seconds();
    st.iteration = ++iterations;
    // Once per iteration, not per minibatch as in rsl_rl: the KL is measured from the start of the iteration,
    // so within one it always begins near zero, which would drive lr up and then make it crash.
    if (cfg.targetKl > 0) {
      if (st.kl > 1.5 * cfg.targetKl) cfg.lr = std::max(1e-5f, cfg.lr / 1.3f);
      else if (st.kl < 0.67 * cfg.targetKl) cfg.lr = std::min(3e-3f, cfg.lr * 1.3f);
    }
    st.lr = cfg.lr;
    for (int i = 0; i < A; i++) { st.entropy += logStd()[i] + 1.4189385; st.std += std::exp(logStd()[i]) / A; }
    st.sampleFps = B / (t1 - t0);
    st.learnFps = B / (t2 - t1);
    return st;
  }

  // ---- checkpoints: the arrays in host byte order, after a header that must match

  template <class F>
  void fields(F&& f) {
    f(&iterations, sizeof iterations);
    f(&cfg.lr, sizeof cfg.lr);
    f(&count, sizeof count);
    f(obsMean.data(), obsMean.size() * 8);
    f(obsVar.data(), obsVar.size() * 8);
    f(&retMean, sizeof retMean);
    f(&retStd, sizeof retStd);
    for (Mlp* n : {&policy, &value}) {
      f(&n->steps, sizeof n->steps);
      for (Buf* b : {&n->p, &n->m, &n->v}) f(b->data(), n->count * 4);
    }
  }
  std::vector<int32_t> header() const {
    std::vector<int32_t> h{0x4B43504F, 1, O, A};  // "OPCK"
    for (auto* v : {&cfg.policyHidden, &cfg.valueHidden}) { h.push_back(int32_t(v->size())); h.insert(h.end(), v->begin(), v->end()); }
    return h;
  }
};

Ppo::Ppo(const PpoConfig& c, int obsDim, int actDim, const std::function<std::unique_ptr<Env>(int)>& makeEnv, Mirror om, Mirror am)
    : impl(new Impl(c, obsDim, actDim, makeEnv, std::move(om), std::move(am))) {}
Ppo::~Ppo() = default;

PpoStats Ppo::iterate() { return impl->iterate(); }
int Ppo::iteration() const { return impl->iterations; }
void Ppo::setLr(float lr) { impl->cfg.lr = lr; }
void Ppo::setLogStd(float s) { std::fill_n(impl->logStd(), impl->A, s); }
void Ppo::setEntropyCoef(float c) { impl->cfg.entropyCoef = c; }
void Ppo::setTargetKl(float kl) { impl->cfg.targetKl = kl; }

Net Ppo::exportPolicy(const std::vector<float>& outScale) const {
  const Mlp& p = impl->policy;
  Net n;
  n.sizes.push_back(impl->O);
  n.mean.assign(impl->mean.begin(), impl->mean.end());
  n.invStd.assign(impl->invStd.begin(), impl->invStd.end());
  n.outScale = outScale.empty() ? std::vector<float>(size_t(impl->A), 1.f) : outScale;
  if (int(n.outScale.size()) != impl->A) throw std::runtime_error("ppo: outScale has the wrong size");
  for (auto& L : p.layers) {
    n.sizes.push_back(L.out);
    const float *w = p.p.data() + L.w, *b = p.p.data() + L.b;
    for (int o = 0; o < L.out; o++) for (int i = 0; i < L.in; i++) n.weights.push_back(w[i * L.pad + o]);
    n.weights.insert(n.weights.end(), b, b + L.out);
  }
  return n;
}

void Ppo::loadPolicy(const Net& n) {
  Mlp& p = impl->policy;
  bool same = n.sizes.size() == p.layers.size() + 1 && n.sizes[0] == impl->O;
  for (size_t l = 0; same && l < p.layers.size(); l++) same = n.sizes[l + 1] == p.layers[l].out;
  if (!same) throw std::runtime_error("ppo: the network has other sizes than this policy");
  const float* w = n.weights.data();
  for (auto& L : p.layers) {
    for (int o = 0; o < L.out; o++) for (int i = 0; i < L.in; i++) p.p.data()[L.w + size_t(i * L.pad + o)] = *w++;
    std::copy_n(w, L.out, p.p.data() + L.b);
    w += L.out;
  }
  p.restart();
  for (size_t i = 0; i < size_t(impl->O); i++) {
    const double std = std::max(0.0, 1.0 / n.invStd[i] - 0.01);
    impl->obsMean[i] = n.mean[i];
    impl->obsVar[i] = std * std;
  }
  impl->count = 1e7;  // trust it: the policy depends on this scaling
  impl->refreshNormaliser();
}

void Ppo::save(const std::string& path) const {
  const std::string tmp = path + ".tmp";  // so that a crash cannot destroy the previous checkpoint
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("ppo: cannot write " + tmp);
  bool ok = true;
  auto put = [&](const void* p, size_t n) { ok = ok && std::fwrite(p, 1, n, f) == n; };
  const auto h = impl->header();
  put(h.data(), h.size() * 4);
  impl->fields(put);
  ok = std::fclose(f) == 0 && ok;
  if (!ok || std::rename(tmp.c_str(), path.c_str())) throw std::runtime_error("ppo: cannot write " + path);
}

void Ppo::load(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("ppo: cannot read " + path);
  const auto want = impl->header();
  auto got = want;
  size_t size = want.size() * 4;
  impl->fields([&](void*, size_t n) { size += n; });
  std::vector<char> data(size + 1);
  const size_t n = std::fread(data.data(), 1, data.size(), f);
  std::fclose(f);
  std::memcpy(got.data(), data.data(), got.size() * 4);
  if (n != size || got != want) throw std::runtime_error("ppo: not a checkpoint for these networks: " + path);
  const char* at = data.data() + want.size() * 4;
  impl->fields([&](void* p, size_t k) { std::memcpy(p, at, k); at += k; });
  impl->refreshNormaliser();
  impl->policy.turn();
  impl->value.turn();
}

}  // namespace op
