#include "detail.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace demo {
namespace {

constexpr int FINEST = 12, FINEST_FIGURE = 2;
constexpr double CELLS[] = {1.0 / 300, 1.0 / 150, 1.0 / 50, 1.0 / 25}, FIGURE = 1.8;

V3 at(const std::vector<float>& list, size_t i) { return {double(list[i * 3]), double(list[i * 3 + 1]), double(list[i * 3 + 2])}; }

V3 pull(V3 q, V3 n, V3 m, V3 p) {
  V3 v = sub(q, p);
  double c = dot(n, m), h = dot(v, n), k = dot(v, m);
  if (c > 0.94) { V3 both = norm(add(n, m)); return mul(both, dot(v, both)); }
  if (c < -0.9) return mul(add(mul(n, h), mul(m, k)), 0.5);
  return mul(add(mul(n, h - c * k), mul(m, k - c * h)), 1 / (1 - c * c));
}

double bulgeOf(V3 a, V3 b, V3 na, V3 nb, V3 ma, V3 mb) {
  V3 p = mul(add(a, b), 0.5);
  return len(add(pull(a, na, ma, p), pull(b, nb, mb, p))) / 4;
}

int split(double size, double far, int most) { return int(clamp(std::ceil(std::sqrt(size / std::max(far, 0.05))), 1, most)); }

}  // namespace

Detail prepare(Arrays arrays, const std::vector<unsigned>& order, int colorSize, const std::vector<unsigned>& starts) {
  auto has = [&](int i) { return arrays[i] && !arrays[i]->empty(); };
  const std::vector<float>&positions = *arrays[0], &normals = *arrays[1];
  size_t count = positions.size() / 3;
  Detail d;
  d.stride = has(3) || has(5) ? 6 : 3;
  d.vertices.reserve(count * size_t(d.stride) * 4);
  auto put = [&](std::initializer_list<float> values) { d.vertices.insert(d.vertices.end(), values); };
  auto four = [&](int which, size_t i, std::initializer_list<float> otherwise) {
    if (has(which)) d.vertices.insert(d.vertices.end(), arrays[which]->begin() + long(i * 4), arrays[which]->begin() + long(i * 4 + 4));
    else put(otherwise);
  };
  for (size_t i = 0; i < count; i++) {
    put({positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2], has(6) ? (*arrays[6])[i * 2] : 0});
    put({normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2], has(6) ? (*arrays[6])[i * 2 + 1] : 0});
    if (has(2)) {
      const float* c = arrays[2]->data() + i * size_t(colorSize);
      put({c[0], c[1], c[2], colorSize > 3 ? c[3] : 1});
    } else {
      put({1, 1, 1, 1});
    }
    if (d.stride < 6) continue;
    four(5, i, {0, 0, 0, 1});
    four(3, i, {0, 0, 0, 0});
    four(4, i, {1, 0, 0, 0});
  }

  // vertices at the same place are one corner
  float size = 0;
  for (float v : positions) size = std::max(size, std::fabs(v));
  double grid = 1e5 / (size > 0 ? double(size) : 1);
  std::unordered_map<uint64_t, unsigned> corners;
  corners.reserve(count);
  std::vector<uint64_t> corner(count);
  for (size_t i = 0; i < count; i++) {
    uint64_t key = 0;
    for (size_t k = 0; k < 3; k++) key = key * 200001 + uint64_t(std::floor(double(positions[i * 3 + k]) * grid + 0.5) + 100000);
    corner[i] = corners.try_emplace(key, unsigned(corners.size())).first->second;
  }
  // an edge belongs to two triangles, whichever way round they are: the sum of their places in `order`
  struct Edge { size_t sum = 0; int uses = 0; };
  std::unordered_map<uint64_t, Edge> edges;
  auto next = [](size_t i) { return i % 3 == 2 ? i - 2 : i + 1; };
  auto edge = [&](size_t i) { uint64_t a = corner[order[i]], b = corner[order[next(i)]]; return std::min(a, b) * count + std::max(a, b); };
  edges.reserve(order.size() / 2);
  for (size_t i = 0; i < order.size(); i++) { Edge& e = edges[edge(i)]; e.sum += i; e.uses++; }
  std::vector<double> bulges;
  for (size_t t = 0; t + 2 < order.size(); t += 3) {
    d.triangles.insert(d.triangles.end(), {order[t], order[t + 1], order[t + 2], 0});
    for (size_t k = 0; k < 3; k++) {
      unsigned a = order[t + k], b = order[next(t + k)];
      const Edge& shared = edges[edge(t + k)];
      size_t other = shared.uses == 2 ? shared.sum - t - k : t + k;
      unsigned c = order[other], e = order[next(other)];
      if (corner[c] != corner[a]) std::swap(c, e);
      d.triangles.push_back(c);
      d.triangles.push_back(e);
      bulges.push_back(bulgeOf(at(positions, a), at(positions, b), norm(at(normals, a)), norm(at(normals, b)), norm(at(normals, c)), norm(at(normals, e))));
    }
    d.triangles.insert(d.triangles.end(), {0, 0});
  }

  for (size_t i = 0; i < starts.size(); i++) {
    size_t first = starts[i], end = i + 1 < starts.size() ? starts[i + 1] : order.size();
    V3 lo{1e300, 1e300, 1e300}, hi{-1e300, -1e300, -1e300};
    double most = 0;
    for (size_t k = first; k < end; k++) {
      V3 p = at(positions, order[k]);
      lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
      hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
      most = std::max(most, bulges[k]);
    }
    if (end > first) d.chunks.push_back({int(first), int(end - first), mul(add(lo, hi), 0.5), len(sub(hi, lo)) / 2, most});
  }
  std::sort(bulges.begin(), bulges.end());
  if (!bulges.empty()) d.bulge = bulges[size_t(double(bulges.size()) * 0.98)];
  return d;
}

std::vector<Coarse> coarser(Arrays arrays, std::vector<unsigned>& order) {
  const std::vector<float>&positions = *arrays[0];
  size_t count = positions.size() / 3, dense = order.size();
  float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
  for (size_t i = 0; i < positions.size(); i++) { lo[i % 3] = std::min(lo[i % 3], positions[i]); hi[i % 3] = std::max(hi[i % 3], positions[i]); }
  double whole = std::max({double(hi[0]) - double(lo[0]), double(hi[1]) - double(lo[1]), double(hi[2]) - double(lo[2])});
  if (whole <= 0) whole = 1;
  std::vector<Coarse> out;
  for (double size : CELLS) {
    std::unordered_map<uint64_t, unsigned> cells;
    std::vector<unsigned> one(count);
    for (size_t i = 0; i < count; i++) {
      uint64_t key = 0;
      for (size_t k = 0; k < 3; k++) key = key * 512 + uint64_t((double(positions[i * 3 + k]) - double(lo[k])) / (whole * size));
      if (arrays[6] && !arrays[6]->empty())
        for (size_t k = 0; k < 2; k++) key = key * 64 + (uint64_t(int64_t(clamp(std::floor(double((*arrays[6])[i * 2 + k]) * 16), -1e9, 1e9))) & 63);
      one[i] = cells.try_emplace(key, unsigned(i)).first->second;
    }
    size_t first = order.size();
    for (size_t t = 0; t + 2 < dense; t += 3) {
      unsigned a = one[order[t]], b = one[order[t + 1]], c = one[order[t + 2]];
      if (a != b && b != c && c != a) order.insert(order.end(), {a, b, c});
    }
    out.push_back({int(first), int(order.size() - first), size});
  }
  return out;
}

void patch(int level, std::vector<float>& points, std::vector<unsigned>& indices) {
  auto index = [&](int i, int j) { return unsigned(j * (level + 1) - j * (j - 1) / 2 + i); };
  for (int j = 0; j <= level; j++)
    for (int i = 0; i <= level - j; i++) {
      points.insert(points.end(), {float(i), float(j), 0});
      if (i + j < level) indices.insert(indices.end(), {index(i, j), index(i + 1, j), index(i, j + 1)});
      if (i + j < level - 1) indices.insert(indices.end(), {index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)});
    }
}

Planes sides(const M4& view) {
  Planes out;
  for (size_t i = 0; i < 4; i++) {
    double p[4], sign = i % 2 ? -1 : 1;
    for (size_t c = 0; c < 4; c++) p[c] = view.m[c * 4 + 3] + sign * view.m[c * 4 + i / 2];
    double size = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    for (size_t c = 0; c < 4; c++) out[i][c] = p[c] / size;
  }
  return out;
}

bool inView(const Planes& planes, V3 p, double radius) {
  for (const auto& s : planes) if (s[0] * p.x + s[1] * p.y + s[2] * p.z + s[3] <= -radius) return false;
  return true;
}

Piece figurePiece(int count, const std::vector<Coarse>& coarse, double bulge, double far, double pixels, double scale, bool shadow) {
  int k = shadow && !coarse.empty() ? 0 : -1;  // a shadow is never sharper than that
  while (k + 1 < int(coarse.size()) && coarse[size_t(k + 1)].size * FIGURE * pixels < far) k++;
  if (k >= 0) return {1, coarse[size_t(k)].first, coarse[size_t(k)].count};
  return {split(bulge * scale * pixels / TOLERANCE, far, FINEST_FIGURE), 0, count};
}

std::vector<Piece> pieces(const std::vector<Chunk>& chunks, const float* f, V3 eye, double pixels, const Planes& planes) {
  std::vector<Piece> list;
  V3 x{double(f[0]), double(f[1]), double(f[2])}, y{double(f[4]), double(f[5]), double(f[6])}, z{double(f[8]), double(f[9]), double(f[10])}, o{double(f[12]), double(f[13]), double(f[14])};
  double scale = std::max({len(x), len(y), len(z)});
  for (const Chunk& c : chunks) {
    V3 p = mad(mad(mad(o, x, c.center.x), y, c.center.y), z, c.center.z);
    if (!inView(planes, p, c.radius * scale * 1.1)) continue;  // a little more, as it is rounded
    int level = split(1.02 * c.bulge * scale * pixels / TOLERANCE, len(sub(p, eye)) - c.radius * scale, FINEST);
    if (!list.empty() && list.back().level == level && list.back().first + list.back().count == c.first) list.back().count += c.count;
    else list.push_back({level, c.first, c.count});
  }
  return list;
}

}  // namespace demo
