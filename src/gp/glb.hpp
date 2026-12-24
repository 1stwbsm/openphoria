// Reads the node hierarchy of a binary glTF 2.0 file. The input is not trusted.
#pragma once
#include <cstdint>
#include "json.hpp"
#include "math.hpp"

namespace op {

struct GlbNode {
  std::string name;
  int parent = -1;
  std::vector<int> children;
  M4 local, world;  // rest pose
};

struct Glb {
  std::vector<GlbNode> nodes;
  std::vector<int> joints;  // joints of the first skin, else empty

  static Glb parse(const uint8_t* data, size_t size) {
    auto fail = [](const char* what) { throw std::runtime_error(std::string("glb: ") + what); };
    auto u32 = [&](size_t at) { return uint32_t(data[at]) | uint32_t(data[at + 1]) << 8 | uint32_t(data[at + 2]) << 16 | uint32_t(data[at + 3]) << 24; };
    if (size < 20 || u32(0) != 0x46546C67) fail("not a GLB file");
    if (u32(4) != 2) fail("unsupported version");
    size_t length = u32(8);
    if (length < 20 || length > size) fail("truncated file");
    size_t text = u32(12);
    if (u32(16) != 0x4E4F534A) fail("the first chunk is not JSON");
    if (text > length - 20) fail("truncated chunk");
    while (text > 0 && data[20 + text - 1] == 0) text--;  // some exporters pad with zeros
    Json doc = Json::parse(reinterpret_cast<const char*>(data) + 20, text);

    Glb g;
    auto numbers = [&](const Json& j, size_t n, double* out) {
      if (j.array().size() != n) fail("bad node transform");
      for (size_t i = 0; i < n; i++) out[i] = j.items[i].number();
    };
    if (const Json* list = doc.find("nodes")) {
      size_t n = list->array().size();
      g.nodes.resize(n);
      for (size_t i = 0; i < n; i++) {
        const Json& in = list->items[i];
        if (in.type != Json::OBJ) fail("bad node");
        GlbNode& node = g.nodes[i];
        if (const Json* j = in.find("name")) node.name = j->string();
        if (const Json* j = in.find("matrix")) numbers(*j, 16, node.local.m);
        else {
          double t[3] = {0, 0, 0}, r[4] = {0, 0, 0, 1}, s[3] = {1, 1, 1};
          if ((j = in.find("translation"))) numbers(*j, 3, t);
          if ((j = in.find("rotation"))) numbers(*j, 4, r);
          if ((j = in.find("scale"))) numbers(*j, 3, s);
          node.local = mtrs({t[0], t[1], t[2]}, qnorm({r[0], r[1], r[2], r[3]}), {s[0], s[1], s[2]});
        }
        if (const Json* j = in.find("children"))
          for (const Json& c : j->array()) {
            int child = c.index(n);
            if (g.nodes[child].parent >= 0) fail("node has two parents");
            g.nodes[child].parent = int(i);
            node.children.push_back(child);
          }
      }
    }
    std::vector<int> order;
    for (size_t i = 0; i < g.nodes.size(); i++)
      if (g.nodes[i].parent < 0) order.push_back(int(i));
    for (size_t i = 0; i < order.size(); i++) {  // grows while it runs
      GlbNode& node = g.nodes[order[i]];
      node.world = node.parent < 0 ? node.local : mmul(g.nodes[node.parent].world, node.local);
      for (double v : node.world.m)
        if (!std::isfinite(v)) fail("node transform is not finite");
      order.insert(order.end(), node.children.begin(), node.children.end());
    }
    if (order.size() != g.nodes.size()) fail("cyclic node hierarchy");  // a cycle has no root

    const Json* skins = doc.find("skins");
    if (skins && !skins->array().empty())
      for (const Json& j : skins->items[0].at("joints").array()) g.joints.push_back(j.index(g.nodes.size()));
    return g;
  }
};

}  // namespace op
