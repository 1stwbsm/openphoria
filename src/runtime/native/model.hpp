// MODEL.BIN: a set of named feed-forward networks. model.js is the JS twin.
//
// Little-endian: "OPHM", u32 version, u32 net count; per net: u8 name length, name, u32 size count,
// u32 sizes, then f32 mean[in], invStd[in], outScale[out], weights; last a CRC-32 of all of the above.
#pragma once
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace op {

struct Net {
  std::vector<int> sizes;                    // in, hidden..., out
  std::vector<float> mean, invStd, outScale;
  std::vector<float> weights;                // per layer: W[out][in] row-major, then b[out]

  // All arithmetic is double, and each output is summed strictly in input order, as in model.js. Taking
  // four outputs at a time does not change that order, it only keeps the CPU's adders busy.
  void forward(const double* in, double* out) const {
    static thread_local std::vector<double> scratch;  // grows once per thread
    size_t widest = 0;
    for (int s : sizes) if (size_t(s) > widest) widest = size_t(s);
    if (scratch.size() < 2 * widest) scratch.resize(2 * widest);
    double *x = scratch.data(), *y = x + widest;

    for (int i = 0; i < sizes[0]; i++) x[i] = limit((in[i] - mean[i]) * invStd[i], 5);
    const float* w = weights.data();
    for (size_t l = 1; l < sizes.size(); l++) {
      const int n = sizes[l - 1], m = sizes[l];
      const float* b = w + size_t(n) * m;
      int o = 0;
      for (; o + 4 <= m; o += 4) {
        const float *w0 = w + size_t(o) * n, *w1 = w0 + n, *w2 = w1 + n, *w3 = w2 + n;
        double s0 = b[o], s1 = b[o + 1], s2 = b[o + 2], s3 = b[o + 3];
        for (int i = 0; i < n; i++) {
          const double v = x[i];
          s0 += w0[i] * v; s1 += w1[i] * v; s2 += w2[i] * v; s3 += w3[i] * v;
        }
        y[o] = s0; y[o + 1] = s1; y[o + 2] = s2; y[o + 3] = s3;
      }
      for (; o < m; o++) {
        const float* wo = w + size_t(o) * n;
        double s = b[o];
        for (int i = 0; i < n; i++) s += wo[i] * x[i];
        y[o] = s;
      }
      if (l + 1 < sizes.size()) for (o = 0; o < m; o++) y[o] = act(y[o]);
      std::swap(x, y);
      w = b + m;
    }
    for (int o = 0; o < sizes.back(); o++) out[o] = limit(x[o], 1) * outScale[o];
  }

  static size_t weightCount(const std::vector<int>& sizes) {
    size_t n = 0;
    for (size_t l = 1; l < sizes.size(); l++) n += (size_t(sizes[l - 1]) + 1) * size_t(sizes[l]);
    return n;
  }

 private:
  static double limit(double v, double a) { return v < -a ? -a : v > a ? a : v; }
  static double act(double x) {  // a rational tanh: needs no libm
    return x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x * x) / (27 + 9 * x * x);
  }
};

struct Model {
  static constexpr uint32_t VERSION = 1, MAX_NETS = 64, MAX_LAYERS = 16, MAX_WIDTH = 8192;
  std::vector<std::pair<std::string, Net>> nets;

  const Net* find(const std::string& name) const {
    for (auto& n : nets) if (n.first == name) return &n.second;
    return nullptr;
  }

  static Model parse(const uint8_t* data, size_t size) {
    Reader r{data, size};
    if (size < 16 || std::memcmp(data, "OPHM", 4) != 0) fail("not a model file");
    r.pos = 4;
    if (r.u32() != VERSION) fail("unsupported version");
    r.end = size - 4;
    if (Reader{data, size, r.end}.u32() != crc32(data, r.end)) fail("checksum mismatch");
    const uint32_t count = r.u32();
    if (count > MAX_NETS) fail("too many networks");
    Model model;
    for (uint32_t k = 0; k < count; k++) {
      const size_t len = *r.take(1);
      const uint8_t* s = r.take(len);
      std::string name(s, s + len);
      if (model.find(name)) fail("duplicate network");
      Net net;
      const uint32_t layers = r.u32();
      if (layers < 2 || layers > MAX_LAYERS) fail("bad layer count");
      for (uint32_t i = 0; i < layers; i++) {
        const uint32_t v = r.u32();
        if (v < 1 || v > MAX_WIDTH) fail("bad layer size");
        net.sizes.push_back(int(v));
      }
      r.floats(net.mean, size_t(net.sizes[0]));
      r.floats(net.invStd, size_t(net.sizes[0]));
      r.floats(net.outScale, size_t(net.sizes.back()));
      r.floats(net.weights, Net::weightCount(net.sizes));
      model.nets.emplace_back(std::move(name), std::move(net));
    }
    if (r.pos != r.end) fail("trailing data");
    return model;
  }

  std::vector<uint8_t> serialize() const {
    std::vector<uint8_t> out{'O', 'P', 'H', 'M'};
    auto u32 = [&](uint32_t v) { for (int i = 0; i < 4; i++) out.push_back(uint8_t(v >> (8 * i))); };
    auto floats = [&](const std::vector<float>& v, size_t n) {
      if (v.size() != n) fail("network arrays do not match its sizes");
      for (float f : v) { uint32_t b; std::memcpy(&b, &f, 4); u32(b); }
    };
    u32(VERSION);
    u32(uint32_t(nets.size()));
    for (auto& [name, net] : nets) {
      if (name.size() > 255 || net.sizes.size() < 2) fail("cannot store this network");
      out.push_back(uint8_t(name.size()));
      out.insert(out.end(), name.begin(), name.end());
      u32(uint32_t(net.sizes.size()));
      for (int s : net.sizes) u32(uint32_t(s));
      floats(net.mean, size_t(net.sizes[0]));
      floats(net.invStd, size_t(net.sizes[0]));
      floats(net.outScale, size_t(net.sizes.back()));
      floats(net.weights, Net::weightCount(net.sizes));
    }
    u32(crc32(out.data(), out.size()));
    parse(out.data(), out.size());  // never write a file that could not be read back
    return out;
  }

 private:
  [[noreturn]] static void fail(const char* why) { throw std::runtime_error(std::string("model: ") + why); }

  static uint32_t crc32(const uint8_t* p, size_t n) {
    uint32_t c = ~0u;
    for (size_t i = 0; i < n; i++) {
      c ^= p[i];
      for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1)));
    }
    return ~c;
  }

  struct Reader {
    const uint8_t* data;
    size_t end, pos = 0;
    const uint8_t* take(size_t n) {
      if (n > end - pos) fail("truncated");
      pos += n;
      return data + pos - n;
    }
    uint32_t u32() {
      const uint8_t* p = take(4);
      return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
    }
    void floats(std::vector<float>& v, size_t n) {
      if (n > (end - pos) / 4) fail("truncated");  // before allocating
      v.resize(n);
      for (float& f : v) {
        const uint32_t b = u32();
        if ((b & 0x7f800000u) == 0x7f800000u) fail("value is not finite");
        std::memcpy(&f, &b, 4);
      }
    }
  };
};

}  // namespace op
