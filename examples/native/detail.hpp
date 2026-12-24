// Level of detail: a port of examples/web/detail.js, which explains it.
#pragma once
#include <array>
#include <vector>
#include "../../src/gp/math.hpp"

namespace demo {
using namespace op;

constexpr double TOLERANCE = 0.5;
struct Piece { int level, first, count; };
struct Chunk { int first, count; V3 center; double radius, bulge; };
struct Coarse { int first, count; double size; };
struct Detail {
  std::vector<float> vertices;       // `stride` texels for each
  std::vector<unsigned> triangles;   // three texels for each
  int stride = 0;
  std::vector<Chunk> chunks;
  double bulge = 0;
};
using Arrays = const std::vector<float>* const*;  // by attribute location, null or empty where the mesh lacks one
using Planes = std::array<std::array<double, 4>, 4>;

Detail prepare(Arrays arrays, const std::vector<unsigned>& order, int colorSize, const std::vector<unsigned>& starts);
// Appends the versions with fewer triangles to `order`
std::vector<Coarse> coarser(Arrays arrays, std::vector<unsigned>& order);
void patch(int level, std::vector<float>& points, std::vector<unsigned>& indices);
Planes sides(const M4& view);
bool inView(const Planes& planes, V3 p, double radius);
Piece figurePiece(int count, const std::vector<Coarse>& coarse, double bulge, double far, double pixels, double scale, bool shadow);
std::vector<Piece> pieces(const std::vector<Chunk>& chunks, const float* matrix, V3 eye, double pixels, const Planes& planes);

}  // namespace demo
