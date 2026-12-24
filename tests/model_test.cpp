// usage: model_test <model file to write>
// Checks MODEL.BIN reading and writing, then prints a hash of many forward() results for model.test.mjs.
#include <cmath>
#include <cstdio>
#include <functional>
#include <thread>
#include "../src/gp/math.hpp"
#include "../src/runtime/native/model.hpp"
using namespace op;

static int failures = 0;
static void check(bool ok, const char* what) { if (!ok) { fprintf(stderr, "FAILED: %s\n", what); failures++; } }

static Net randomNet(Rng& r, std::vector<int> sizes) {
  Net n;
  n.sizes = std::move(sizes);
  for (int i = 0; i < n.sizes[0]; i++) { n.mean.push_back(float(r.range(-1, 1))); n.invStd.push_back(float(r.range(.2, 4))); }
  for (int i = 0; i < n.sizes.back(); i++) n.outScale.push_back(float(r.range(.1, 2)));
  for (size_t i = Net::weightCount(n.sizes); i--;) n.weights.push_back(float(r.range(-.4, .4)));
  return n;
}

static bool rejected(const std::vector<uint8_t>& f) {
  try { Model::parse(f.data(), f.size()); } catch (const std::runtime_error&) { return true; }
  return false;
}
static void fixCrc(std::vector<uint8_t>& f) {
  uint32_t c = ~0u;
  for (size_t i = 0; i + 4 < f.size(); i++) { c ^= f[i]; for (int k = 0; k < 8; k++) c = (c >> 1) ^ (c & 1 ? 0xEDB88320u : 0); }
  for (int i = 0; i < 4; i++) f[f.size() - 4 + size_t(i)] = uint8_t(~c >> (8 * i));
}

// FNV-1a over the bits of each output; model.test.mjs feeds the same inputs
static uint32_t hashForward(const Net& net, uint32_t seed) {
  uint32_t h = 2166136261u;
  Rng r(seed);
  std::vector<double> in(size_t(net.sizes[0])), out(size_t(net.sizes.back()));
  for (int k = 0; k < 200; k++) {
    for (double& v : in) v = r.range(-3, 3);
    net.forward(in.data(), out.data());
    for (double v : out) { unsigned char b[8]; memcpy(b, &v, 8); for (unsigned char c : b) { h ^= c; h *= 16777619u; } }
  }
  return h;
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  Rng r(7);
  Model m;
  m.nets.emplace_back("policy", randomNet(r, {130, 256, 128, 32}));
  m.nets.emplace_back("small", randomNet(r, {3, 7, 5}));
  m.nets.emplace_back("linear", randomNet(r, {2, 1}));
  const std::vector<uint8_t> file = m.serialize();

  Model back = Model::parse(file.data(), file.size());
  check(back.nets.size() == 3 && !back.find("nope"), "net list");
  for (auto& [name, net] : m.nets) {
    const Net* b = back.find(name);
    check(b && b->sizes == net.sizes && b->mean == net.mean && b->invStd == net.invStd &&
          b->outScale == net.outScale && b->weights == net.weights, "round trip");
  }

  { // forward against a direct evaluation of the definition
    const Net& n = *m.find("small");
    double in[3] = {0.3, -40, 0.9}, got[5];
    n.forward(in, got);
    std::vector<double> x;
    for (int i = 0; i < 3; i++) x.push_back(clamp((in[i] - n.mean[size_t(i)]) * n.invStd[size_t(i)], -5, 5));
    const float* w = n.weights.data();
    for (int l = 1; l < 3; l++) {
      std::vector<double> y;
      for (int o = 0; o < n.sizes[size_t(l)]; o++) {
        double s = w[x.size() * size_t(n.sizes[size_t(l)]) + size_t(o)];
        for (size_t i = 0; i < x.size(); i++) s += w[size_t(o) * x.size() + i] * x[i];
        y.push_back(l == 2 ? s : s <= -3 ? -1 : s >= 3 ? 1 : s * (27 + s * s) / (27 + 9 * s * s));
      }
      w += (x.size() + 1) * y.size();
      x = y;
    }
    for (int o = 0; o < 5; o++) check(std::fabs(got[o] - clamp(x[size_t(o)], -1, 1) * n.outScale[size_t(o)]) < 1e-12, "forward");
  }

  // Damage. Without a new checksum every change must be noticed; with one, the other checks must hold.
  for (size_t n = 0; n < file.size(); n += n < 200 ? 1 : 9973) check(rejected({file.begin(), file.begin() + long(n)}), "truncated file");
  for (size_t i = 0; i < file.size(); i += i < 200 ? 1 : 9973) { auto f = file; f[i] ^= 0x10; check(rejected(f), "flipped bit"); }
  auto patched = [&](size_t at, std::vector<uint8_t> bytes) {
    auto f = file;
    std::copy(bytes.begin(), bytes.end(), f.begin() + long(at));
    fixCrc(f);
    return f;
  };
  check(!rejected(patched(0, {'O'})), "the CRC helper of this test");
  check(rejected(patched(0, {'X'})), "bad magic");
  check(rejected(patched(4, {2})), "bad version");
  check(rejected(patched(8, {4})), "one net too many");
  check(rejected(patched(8, {2})), "trailing data");
  check(rejected(patched(8, {255, 255, 255, 255})), "huge net count");
  const size_t sizes = 12 + 1 + 6;  // the layer count of the first net
  check(rejected(patched(sizes, {1})), "too few layers");
  check(rejected(patched(sizes, {255, 255, 255, 255})), "huge layer count");
  check(rejected(patched(sizes + 4, {0, 0, 0, 0})), "zero width");
  check(rejected(patched(sizes + 4, {0, 32, 0, 0, 0, 32, 0, 0})), "sizes beyond the file");
  check(rejected(patched(sizes + 4, {255, 255, 255, 255})), "huge width");
  check(rejected(patched(sizes + 20, {0, 0, 192, 127})), "NaN");
  check(rejected(patched(sizes + 20, {0, 0, 128, 255})), "infinity");
  { auto f = file; f.insert(f.end() - 4, 0); fixCrc(f); check(rejected(f), "extra byte"); }
  for (uint32_t k = 0; k < 20000; k++) {  // random damage with a valid checksum must never crash
    auto f = std::vector<uint8_t>(file.begin(), file.begin() + 200);
    for (int j = 0; j < 3; j++) f[8 + size_t(r.range(0, 60))] = uint8_t(r.range(0, 256));
    fixCrc(f);
    rejected(f);
  }
  Model bad = m;
  bad.nets[0].second.weights.pop_back();
  try { bad.serialize(); check(false, "inconsistent net"); } catch (const std::runtime_error&) {}

  // One Net used by several threads
  const uint32_t h = hashForward(*back.find("policy"), 99);
  uint32_t ht[4];
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; t++) threads.emplace_back([&, t] { ht[t] = hashForward(*back.find("policy"), 99); });
  for (auto& t : threads) t.join();
  for (uint32_t v : ht) check(v == h, "threads disagree");

  FILE* f = fopen(argv[1], "wb");
  if (!f || fwrite(file.data(), 1, file.size(), f) != file.size() || fclose(f)) return 2;
  if (failures) return 1;
  printf("%08x\n", h ^ hashForward(*back.find("small"), 5) ^ hashForward(*back.find("linear"), 6));
}
