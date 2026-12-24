// rig.js is a line-for-line port of this file. Keep the operation order in sync.
#include "rig.hpp"
#include <algorithm>

namespace op {

const char* const BONE_NAMES[NUM_BONES] = {
  "pelvis", "abdomen", "chest", "head",
  "upper_arm_l", "forearm_l", "hand_l", "upper_arm_r", "forearm_r", "hand_r",
  "thigh_l", "shin_l", "foot_l", "thigh_r", "shin_r", "foot_r"};

namespace {

const int PARENT[NUM_BONES] = {-1, PELVIS, ABDOMEN, CHEST, CHEST, UPPER_ARM_L, FOREARM_L, CHEST, UPPER_ARM_R, FOREARM_R,
                               PELVIS, THIGH_L, SHIN_L, PELVIS, THIGH_R, SHIN_R};
const int NEXT[NUM_BONES] = {ABDOMEN, CHEST, HEAD, -1, FOREARM_L, HAND_L, -1, FOREARM_R, HAND_R, -1,
                             SHIN_L, FOOT_L, -1, SHIN_R, FOOT_R, -1};
const int LIMB[4] = {UPPER_ARM_L, UPPER_ARM_R, THIGH_L, THIGH_R};  // first of three consecutive bones

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("rig: " + what); }

// ---------------------------------------------------------------- names

struct Name {
  int side = 0;      // 0 centre, 1 left, 2 right
  std::string key;   // "mixamorig:LeftUpLeg" -> "upleg", "spine_01" -> "spine1"
  std::string base;  // key without a trailing number, as in "Hips_07"; empty if it has none
};

const char* const NOISE[] = {"def", "org", "armature", "cc", "base", "j", "bip", "biped", "valve", "mixamorig", "mixamo", "rig",
                             "quick", "character", "char", "skeleton", "skel", "joint", "jnt", "jt", "bone", "bn", "bnd", "bind",
                             "bend", "b", "c", "m", "sk"};

enum Kind { SEPARATOR, DIGIT, UPPER, LOWER };
Kind kindOf(char c) { return c >= '0' && c <= '9' ? DIGIT : c >= 'A' && c <= 'Z' ? UPPER : c >= 'a' && c <= 'z' ? LOWER : SEPARATOR; }

// Lower case words and numbers: "Bip01 L UpperArm" -> bip 01 l upper arm. Drops namespaces.
std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t colon = s.find_last_of(":|");
  Kind prev = SEPARATOR;
  for (size_t i = colon == std::string::npos ? 0 : colon + 1; i < s.size(); i++) {
    Kind kind = kindOf(s[i]), next = i + 1 < s.size() ? kindOf(s[i + 1]) : SEPARATOR;
    if (kind != SEPARATOR) {
      if (prev == SEPARATOR || (kind == DIGIT) != (prev == DIGIT) || (kind == UPPER && (prev == LOWER || next == LOWER))) out.emplace_back();
      out.back() += kind == UPPER ? char(s[i] - 'A' + 'a') : s[i];
    }
    prev = kind;
  }
  return out;
}

Name parseName(const std::string& s) {
  Name name;
  std::string last;
  bool noise = false;  // was the previous word noise? Then a number belongs to it.
  for (std::string t : split(s)) {
    if (kindOf(t[0]) == DIGIT) {
      if (noise) continue;
      size_t zeros = 0;
      while (zeros + 1 < t.size() && t[zeros] == '0') zeros++;
      last = t.substr(zeros);
      name.key += last;
      continue;
    }
    if (!name.side) {
      if (t == "l" || t == "lt" || t == "left") { name.side = 1; continue; }
      if (t == "r" || t == "rt" || t == "right") { name.side = 2; continue; }
      if (t.compare(0, 4, "left") == 0) { name.side = 1; t = t.substr(4); }
      else if (t.compare(0, 5, "right") == 0) { name.side = 2; t = t.substr(5); }
    }
    noise = std::find(std::begin(NOISE), std::end(NOISE), t) != std::end(NOISE);
    if (noise) continue;
    last.clear();
    name.key += t;
  }
  if (!last.empty() && name.key.size() > last.size()) name.base = name.key.substr(0, name.key.size() - last.size());
  return name;
}

// ---------------------------------------------------------------- finding the bones

struct Candidate { int node, cost; };

struct Matcher {
  const Glb& g;
  const RigMap& map;
  int n;
  std::vector<int> first, last;  // preorder interval of each subtree
  std::vector<char> skinned;     // joints and their ancestors, or everything when there is no skin
  std::vector<Name> names;
  std::vector<Candidate> cand[NUM_BONES];
  int forced[NUM_BONES], found[NUM_BONES];

  Matcher(const Glb& g_, const RigMap& map_) : g(g_), map(map_), n(int(g_.nodes.size())), first(n), last(n), skinned(n, g_.joints.empty()) {
    std::vector<int> stack;
    int time = 0;
    for (int i = n - 1; i >= 0; i--) if (g.nodes[i].parent < 0) stack.push_back(i);
    while (!stack.empty()) {
      int i = stack.back();
      stack.pop_back();
      if (i < 0) { last[~i] = time; continue; }  // leaving the node
      first[i] = time++;
      stack.push_back(~i);
      const std::vector<int>& children = g.nodes[i].children;
      for (size_t c = children.size(); c-- > 0;) stack.push_back(children[c]);
    }
    for (int j : g.joints) for (int i = j; i >= 0 && !skinned[i]; i = parent(i)) skinned[i] = 1;
    for (const GlbNode& node : g.nodes) names.push_back(parseName(node.name));

    for (int b = 0; b < NUM_BONES; b++) {
      found[b] = forced[b] = -1;
      auto it = map.nodes.find(BONE_NAMES[b]);
      if (it != map.nodes.end()) {
        for (int i = n - 1; i >= 0; i--) if (g.nodes[i].name == it->second) forced[b] = i;
        if (forced[b] < 0) fail("RIGMAP \"nodes\" maps " + it->first + " to \"" + it->second + "\", but the model has no such node");
        cand[b].push_back({forced[b], 0});
        continue;
      }
      int side = b < UPPER_ARM_L ? 0 : (b >= UPPER_ARM_R && b <= HAND_R) || b >= THIGH_R ? 2 : 1;
      std::vector<std::string> aliases;
      for (const std::string& a : map.skel.bones[b].aliases) aliases.push_back(parseName(a).key);
      for (int i = 0; i < n && cand[b].size() < 256; i++) {
        if (names[i].side != side || names[i].key.empty()) continue;
        for (int a = 0; a < int(aliases.size()); a++) {
          bool exact = names[i].key == aliases[a];
          if (!exact && names[i].base != aliases[a]) continue;
          int cost = a + (exact ? 0 : 30) + (skinned[i] ? 0 : 100);
          if (cand[b].empty() || cand[b].back().node != i) cand[b].push_back({i, cost});
          else cand[b].back().cost = std::min(cand[b].back().cost, cost);
        }
      }
    }
  }

  int parent(int i) const { return g.nodes[i].parent; }
  V3 pos(int i) const { return mpos(g.nodes[i].world); }
  bool under(int top, int i) const { return first[top] <= first[i] && first[i] < last[top]; }  // or the same node
  bool below(int top, int i) const { return top != i && under(top, i); }
  int common(int a, int b) const {  // lowest common ancestor, or -1
    if (b < 0) return -1;
    while (a >= 0 && !under(a, b)) a = parent(a);
    return a;
  }
  int branch(int top, int i) const {  // the child of top that leads to i
    while (parent(i) != top) i = parent(i);
    return i;
  }

  // The best upper / lower / end triple by name that is also a chain in the hierarchy.
  bool limbByName(int b) {
    int best = 1 << 30;
    for (const Candidate& mid : cand[b + 1]) {
      Candidate top{-1, 0}, end{-1, 1000};
      for (const Candidate& c : cand[b]) if (below(c.node, mid.node) && (top.node < 0 || c.cost < top.cost)) top = c;
      for (const Candidate& c : cand[b + 2]) if (below(mid.node, c.node) && c.cost < end.cost) end = c;
      int cost = top.cost + mid.cost + end.cost;
      if (top.node < 0 || cost >= best) continue;
      best = cost;
      found[b] = top.node; found[b + 1] = mid.node; found[b + 2] = end.node;
    }
    return best < 1 << 30;
  }

  // Picks the joints of a limb out of a path of nodes: the triple whose two long
  // segments best match the reference proportions. The end may be missing.
  bool fitLimb(int top, int leaf, int b, double size, int* out) const {
    std::vector<int> path;
    for (int i = leaf; i != top; i = parent(i)) path.push_back(i);
    std::reverse(path.begin(), path.end());
    if (path.size() > 64) return false;
    const BoneDef* ref = map.skel.bones;
    double k = size / map.skel.height, best = 1e300;
    double upper = len(sub(ref[b].tip, ref[b].pos)) * k, lower = len(sub(ref[b + 1].tip, ref[b + 1].pos)) * k;
    for (size_t i = 0; i < path.size(); i++)
      for (size_t j = i + 1; j < path.size(); j++) {
        double d = len(sub(pos(path[j]), pos(path[i]))) - upper, e1 = d < 0 ? -d : d;
        for (size_t e = j + 1; e <= path.size(); e++) {
          double e2 = 0.07 * size;  // no end
          if (e < path.size()) { d = len(sub(pos(path[e]), pos(path[j]))) - lower; e2 = d < 0 ? -d : d; }
          if (e1 + e2 >= best) continue;
          best = e1 + e2;
          out[0] = path[i]; out[1] = path[j]; out[2] = e < path.size() ? path[e] : -1;
        }
      }
    return best < 1e300;
  }

  // Finds the limbs from the shape of the hierarchy alone, for one guess of the up axis.
  // Returns how upright the result is: 2 for a perfect stance, 0 for no result.
  double limbsByShape(const std::vector<char>& use, V3 up, int out[4][3]) const {
    std::vector<int> leaves;
    double low = 1e300, high = -1e300;
    for (int i = 0; i < n; i++) {
      if (!use[i]) continue;
      double h = dot(pos(i), up);
      if (h < low) low = h;
      if (h > high) high = h;
      bool leaf = true;
      for (int c : g.nodes[i].children) if (use[c]) leaf = false;
      if (leaf) leaves.push_back(i);
    }
    double size = high - low;
    if (!(size > 1e-9) || leaves.size() > 4096) return 0;  // no character, and slow to search

    // legs: the lowest leaf, and the next one that is not on the same leg
    int a = leaves[0], b = -1, hips = -1;
    for (int i : leaves) if (dot(pos(i), up) < dot(pos(a), up)) a = i;
    for (int i : leaves) {
      if (b >= 0 && dot(pos(i), up) >= dot(pos(b), up)) continue;
      int j = common(i, a);
      if (j < 0 || i == a || dot(pos(j), up) < dot(pos(a), up) + 0.25 * size) continue;
      b = i; hips = j;
    }
    if (b < 0 || !fitLimb(hips, a, THIGH_L, size, out[2]) || !fitLimb(hips, b, THIGH_R, size, out[3])) return 0;

    // arms: the widest leaves
    V3 side = sub(pos(out[2][0]), pos(out[3][0]));
    side = norm(mad(side, up, -dot(side, up)));
    int legA = branch(hips, a), legB = branch(hips, b), c = -1, d = -1;
    for (int i : leaves) {
      if (under(legA, i) || under(legB, i)) continue;
      if (c < 0 || dot(pos(i), side) > dot(pos(c), side)) c = i;
      if (d < 0 || dot(pos(i), side) < dot(pos(d), side)) d = i;
    }
    if (c < 0 || c == d) return 0;
    int chest = common(c, d);
    if (chest < 0 || !fitLimb(chest, c, UPPER_ARM_L, size, out[0]) || !fitLimb(chest, d, UPPER_ARM_R, size, out[1])) return 0;

    // which side is left: feet point forward, else the glTF (+Z) or Blender (-Y) convention
    V3 forward;
    if (out[2][2] >= 0) forward = add(forward, sub(pos(a), pos(out[2][2])));
    if (out[3][2] >= 0) forward = add(forward, sub(pos(b), pos(out[3][2])));
    forward = mad(forward, up, -dot(forward, up));
    if (len(forward) < 0.04 * size) forward = up.z != 0 ? V3{0, -1, 0} : V3{0, 0, 1};
    if (dot(side, cross(up, forward)) < 0)
      for (int i = 0; i < 3; i++) { std::swap(out[0][i], out[1][i]); std::swap(out[2][i], out[3][i]); }

    V3 hip = add(pos(out[2][0]), pos(out[3][0])), shoulder = add(pos(out[0][0]), pos(out[1][0]));
    double legs = std::min(dot(norm(sub(pos(out[2][0]), pos(out[2][1]))), up), dot(norm(sub(pos(out[3][0]), pos(out[3][1]))), up));
    double trunk = dot(norm(sub(shoulder, hip)), up);
    return legs > 0.7 && trunk > 0.7 ? legs + trunk : 0;
  }

  void completeLimbs(const bool* named) {
    static const V3 AXES[6] = {{0, 1, 0}, {0, 0, 1}, {1, 0, 0}, {0, -1, 0}, {0, 0, -1}, {-1, 0, 0}};
    int shape[4][3], trial[4][3];
    double best = 0;
    for (int pass = 0; pass < 2 && best == 0; pass++) {  // the first skin may be just the eyes: then use all nodes
      std::vector<char> use = pass ? std::vector<char>(n, 1) : skinned;
      for (V3 up : AXES) {
        if (best > 1.6) break;  // glTF is +Y up, so an earlier axis wins if it looks right
        double score = limbsByShape(use, up, trial);
        if (score <= best) continue;
        best = score;
        std::copy(&trial[0][0], &trial[0][0] + 12, &shape[0][0]);
      }
    }
    if (best == 0) return;
    // the bones that are known by name decide which side is left
    bool swap = false;
    for (int l = 0; l < 4; l++)
      for (int i = 0; i < 3; i++) if (found[LIMB[l] + i] >= 0 && found[LIMB[l] + i] == shape[l ^ 1][i]) swap = true;
    for (int l = 0; l < 4; l++)
      for (int i = 0; i < 3; i++) {
        int b = LIMB[l] + i;
        if (!named[l]) found[b] = forced[b] >= 0 ? forced[b] : shape[swap ? l ^ 1 : l][i];
      }
  }

  bool onLimb(int i) const {
    for (int b : LIMB) if (under(found[b], i)) return true;
    return false;
  }

  void findTrunk() {
    int chest = common(found[UPPER_ARM_L], found[UPPER_ARM_R]), hips = common(found[THIGH_L], found[THIGH_R]);
    V3 hip = mul(add(pos(found[THIGH_L]), pos(found[THIGH_R])), 0.5);

    int head = forced[HEAD], best = 1 << 30;
    bool skull = false;  // matched the head itself, not the neck
    if (head < 0)
      for (const Candidate& c : cand[HEAD])
        if (c.cost < best && !onLimb(c.node)) { head = c.node; best = c.cost; skull = isSkull(head); }
    if (head < 0 && chest >= 0) {  // the highest thing above the chest that is not an arm
      V3 up = norm(sub(mul(add(pos(found[UPPER_ARM_L]), pos(found[UPPER_ARM_R])), 0.5), hip));
      int armL = branch(chest, found[UPPER_ARM_L]), armR = branch(chest, found[UPPER_ARM_R]), top = -1;
      for (int i = 0; i < n; i++)
        if (skinned[i] && below(chest, i) && !under(armL, i) && !under(armR, i) && !onLimb(i) && (top < 0 || dot(pos(i), up) > dot(pos(top), up))) top = i;
      if (top >= 0) head = branch(chest, top);
    }
    if (head < 0) { found[PELVIS] = hips; found[CHEST] = chest; return; }  // reports just the head
    found[HEAD] = head;

    // The pelvis is an ancestor of everything, but close to the hip joints: a "root" node may lie on the floor.
    double reach = len(sub(pos(found[THIGH_L]), pos(found[SHIN_L])));
    auto near = [&](int i) { return i >= 0 && len(sub(pos(i), hip)) < reach; };
    auto named = [&](int below) {
      int node = -1, cost = 1 << 30;
      for (const Candidate& c : cand[PELVIS]) if (below >= 0 && c.cost < cost && under(c.node, below) && near(c.node)) { node = c.node; cost = c.cost; }
      return node;
    };
    int all = common(common(hips, chest), head), pelvis = forced[PELVIS];
    if (pelvis < 0) pelvis = named(all);
    if (pelvis < 0 && near(all)) pelvis = all;
    if (pelvis < 0) pelvis = named(hips);
    if (pelvis < 0) pelvis = near(hips) ? hips : all;
    if (pelvis < 0) return;
    found[PELVIS] = pelvis;

    // The chest is where the arms join, unless that is the neck (3ds Max Biped).
    if (forced[CHEST] >= 0) chest = forced[CHEST];
    else if (chest < 0 || under(chest, pelvis) || under(head, chest)) {
      chest = parent(head);
      if (chest < 0 || under(chest, pelvis)) return;
    }
    found[CHEST] = chest;
    if (skull && below(chest, head)) found[HEAD] = branch(chest, head);  // an unnamed neck

    found[ABDOMEN] = forced[ABDOMEN];
    if (forced[ABDOMEN] < 0 && under(pelvis, chest)) {
      best = 1 << 30;
      for (int i = parent(chest); i >= 0 && below(pelvis, i); i = parent(i)) {
        int cost = 1 << 29;
        for (const Candidate& c : cand[ABDOMEN]) if (c.node == i) cost = c.cost;
        if (cost <= best) { found[ABDOMEN] = i; best = cost; }
      }
    }
  }

  bool isSkull(int i) const { return names[i].key == "head" || names[i].base == "head"; }

  void run() {
    bool named[4], limbs = true;
    for (int l = 0; l < 4; l++) {
      named[l] = limbByName(LIMB[l]);
      if (!named[l]) for (int i = 0; i < 3; i++) found[LIMB[l] + i] = forced[LIMB[l] + i];
    }
    if (!(named[0] && named[1] && named[2] && named[3])) completeLimbs(named);
    for (int b : LIMB) if (found[b] < 0 || found[b + 1] < 0) limbs = false;
    if (limbs) findTrunk();
    else for (int b : {PELVIS, CHEST, HEAD}) found[b] = cand[b].empty() ? -1 : cand[b][0].node;  // for the message

    std::string missing, example;
    for (int b = 0; b < NUM_BONES; b++) {
      if (found[b] >= 0 || b == ABDOMEN || b == HAND_L || b == HAND_R || b == FOOT_L || b == FOOT_R) continue;
      if (missing.empty()) example = BONE_NAMES[b];
      missing += (missing.empty() ? "" : ", ") + std::string(BONE_NAMES[b]);
    }
    if (!missing.empty())
      fail("could not find " + missing + ". Name the nodes in RIGMAP, like \"nodes\": {\"" + example + "\": \"<node name>\"}");
    for (int b = 0; b < NUM_BONES; b++) {
      if (found[b] < 0) continue;
      for (int o = 0; o < b; o++)
        if (found[o] == found[b]) fail(std::string(BONE_NAMES[o]) + " and " + BONE_NAMES[b] + " are the same node \"" + g.nodes[found[b]].name + "\"; correct it in RIGMAP \"nodes\"");
      bool limb = b >= UPPER_ARM_L && PARENT[b] >= UPPER_ARM_L;
      if (limb && !under(found[PARENT[b]], found[b])) fail(std::string(BONE_NAMES[b]) + " is not below " + BONE_NAMES[PARENT[b]] + "; correct it in RIGMAP \"nodes\"");
    }
  }
};

// ---------------------------------------------------------------- geometry

bool snap(V3& v) {  // to the nearest axis, if that is within 15 degrees
  double c[3] = {v.x, v.y, v.z};
  for (int i = 0; i < 3; i++) {
    double s = c[i] < 0 ? -1 : 1;
    if (c[i] * s < 0.9659258262890683) continue;
    v = {i == 0 ? s : 0, i == 1 ? s : 0, i == 2 ? s : 0};
    return true;
  }
  return false;
}

double refLength(const BoneDef& b) { return len(sub(b.tip, b.pos)); }

bool within(double v, double lo, double hi) { return v >= lo && v <= hi; }

}  // namespace

// ---------------------------------------------------------------- RigMap

RigMap RigMap::parse(const char* text, size_t size) {
  Json doc = Json::parse(text, size);
  auto vec = [](const Json& j) {
    if (j.array().size() != 3) fail("RIGMAP: expected three numbers");
    return V3{j.items[0].number(), j.items[1].number(), j.items[2].number()};
  };
  RigMap map;
  if (doc.at("format").string() != "openphoria.rigmap" || doc.at("version").number() != 1) fail("not a version 1 RIGMAP");
  map.skel.height = doc.at("height").number();
  map.skel.mass = doc.at("mass").number();
  if (!(map.skel.height > 0 && map.skel.mass > 0)) fail("RIGMAP: height and mass must be positive");
  if (const Json* nodes = doc.find("nodes")) {
    if (nodes->type != Json::OBJ) fail("RIGMAP: \"nodes\" must be an object");
    for (size_t i = 0; i < nodes->keys.size(); i++) {
      const std::string& bone = nodes->keys[i];
      if (std::find(std::begin(BONE_NAMES), std::end(BONE_NAMES), bone) == std::end(BONE_NAMES)) fail("RIGMAP \"nodes\": unknown bone \"" + bone + "\"");
      map.nodes[bone] = nodes->items[i].string();
    }
  }
  bool seen[NUM_BONES] = {};
  for (const Json& j : doc.at("bones").array()) {
    const std::string& name = j.at("name").string();
    int b = 0;
    while (b < NUM_BONES && name != BONE_NAMES[b]) b++;
    if (b == NUM_BONES || seen[b]) fail("RIGMAP: unknown or repeated bone \"" + name + "\"");
    seen[b] = true;
    const Json& parent = j.at("parent");
    if (PARENT[b] < 0 ? parent.type != Json::NUL : parent.string() != BONE_NAMES[PARENT[b]]) fail("RIGMAP: wrong parent for " + name);
    BoneDef& d = map.skel.bones[b];
    d.name = name;
    d.parent = PARENT[b];
    d.pos = vec(j.at("position"));
    d.tip = vec(j.at("tip"));
    d.radius = j.at("radius").number();
    d.mass = j.at("mass").number();
    d.min = vec(j.at("min"));
    d.max = vec(j.at("max"));
    d.rest = vec(j.at("rest"));
    d.stiffness = j.at("stiffness").number();
    d.torque = j.at("torque").number();
    for (const Json& a : j.at("aliases").array()) d.aliases.push_back(a.string());
    if (!(refLength(d) > 1e-6 && d.radius > 0 && d.mass > 0)) fail("RIGMAP: " + name + " needs a length, radius and mass");
  }
  for (int b = 0; b < NUM_BONES; b++) {
    if (!seen[b]) fail("RIGMAP: missing bone " + std::string(BONE_NAMES[b]));
    if (PARENT[b] >= 0 && !(len(sub(map.skel.bones[b].pos, map.skel.bones[PARENT[b]].pos)) > 1e-6)) fail("RIGMAP: " + std::string(BONE_NAMES[b]) + " coincides with its parent");
  }
  return map;
}

// ---------------------------------------------------------------- Rig

Rig Rig::fromMap(const RigMap& map) {
  Rig r;
  r.skel = map.skel;
  for (int b = 0; b < NUM_BONES; b++) { r.nodeOf[b] = -1; r.restPivot[b] = map.skel.bones[b].pos; }
  return r;
}

Rig Rig::fromGlb(const Glb& g, const RigMap& map) {
  Rig r;
  r.build(g, map);
  return r;
}

void Rig::build(const Glb& g, const RigMap& map) {
  Matcher match(g, map);
  match.run();
  int n = int(g.nodes.size());
  for (int b = 0; b < NUM_BONES; b++) nodeOf[b] = match.found[b];
  bodyOf.assign(n, -1);
  std::vector<int> order(n);
  for (int i = 0; i < n; i++) order[match.first[i]] = i;
  for (int i : order) {
    if (g.nodes[i].parent >= 0) bodyOf[i] = bodyOf[g.nodes[i].parent];
    for (int b = 0; b < NUM_BONES; b++) if (nodeOf[b] == i) bodyOf[i] = b;
  }

  // Canonical axes: up along the spine, left across the hips and shoulders.
  auto at = [&](int b) { return mpos(g.nodes[nodeOf[b]].world); };
  V3 up = norm(sub(at(HEAD), at(PELVIS)));
  bool aligned = snap(up);
  V3 left = add(sub(at(THIGH_L), at(THIGH_R)), sub(at(UPPER_ARM_L), at(UPPER_ARM_R)));
  left = norm(mad(left, up, -dot(left, up)));
  if (aligned) snap(left);
  if (dot(up, up) < 0.5 || dot(left, left) < 0.5) fail("the skeleton has no height or width");
  Q4 axes = qbasis(left, up, cross(left, up));

  // Rest positions in canonical axes but still in model units, for all 16 bodies.
  const BoneDef* ref = map.skel.bones;
  V3 p[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) if (nodeOf[b] >= 0) p[b] = qrotInv(axes, at(b));
  if (nodeOf[ABDOMEN] < 0)
    p[ABDOMEN] = lerp(p[PELVIS], p[CHEST], len(sub(ref[ABDOMEN].pos, ref[PELVIS].pos)) / len(sub(ref[CHEST].pos, ref[PELVIS].pos)));
  double size = len(sub(p[HEAD], p[PELVIS])), refSize = len(sub(ref[HEAD].pos, ref[PELVIS].pos));
  for (int b : LIMB) {
    V3 d = sub(p[b + 1], p[b]);
    double upper = len(d);
    if (!(upper > 0.01 * size)) fail(std::string(BONE_NAMES[b]) + " has no length");
    align[b] = qarc(norm(sub(ref[b].tip, ref[b].pos)), norm(d));
    if (nodeOf[b + 2] < 0)  // the limb is straight
      p[b + 2] = mad(p[b + 1], qrot(align[b], sub(ref[b + 1].tip, ref[b + 1].pos)), upper / refLength(ref[b]));
    if (!(len(sub(p[b + 2], p[b + 1])) > 0.01 * size)) fail(std::string(BONE_NAMES[b + 1]) + " has no length");
  }
  for (int b : {THIGH_L, SHIN_L, THIGH_R, SHIN_R}) {
    size += len(sub(p[b + 1], p[b])) * 0.5;
    refSize += len(sub(ref[b + 1].pos, ref[b].pos)) * 0.5;
  }
  const double k = size / refSize;  // model units per reference metre

  // Tips and rest directions. Torso and head keep the identity, limbs follow their child.
  double length[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) length[b] = refLength(ref[b]) * k;
  for (int l : LIMB) {
    V3 d = sub(p[l + 2], p[l + 1]);
    length[l] = len(sub(p[l + 1], p[l]));
    length[l + 1] = len(d);
    align[l + 1] = nodeOf[l + 2] < 0 ? align[l] : qarc(norm(sub(ref[l + 1].tip, ref[l + 1].pos)), norm(d));
  }
  double skull = 0, top = 0;  // heights above the neck
  bool hasSkull = false;
  V3 hand[2], toe[2];
  for (int i = 0; i < n; i++) {
    int b = bodyOf[i];
    if (b < 0 || i == nodeOf[b] || !match.skinned[i]) continue;
    V3 d = sub(qrotInv(axes, mpos(g.nodes[i].world)), p[b]);
    if (b == HEAD) {
      if (d.y > top) top = d.y;
      if (!hasSkull && match.isSkull(i)) { hasSkull = true; skull = d.y; }
    } else if (b == HAND_L || b == HAND_R) {
      V3& far = hand[b == HAND_R];  // the middle finger
      if (len(d) > len(far)) far = d;
    } else if (b == FOOT_L || b == FOOT_R) {
      V3& far = toe[b == FOOT_R];
      d.y = 0;
      if (len(d) > len(far)) far = d;
    }
  }
  if (hasSkull) length[HEAD] = skull + (top - skull > 0.1 * k ? std::min(top - skull, 0.6 * k) : length[HEAD] * 0.65);
  else if (top > 0.7 * length[HEAD]) length[HEAD] = std::min(top, 0.8 * k);
  for (int s = 0; s < 2; s++) {
    int b = s ? HAND_R : HAND_L;
    align[b] = align[b - 1];
    if (len(hand[s]) > 0.5 * length[b]) {
      align[b] = qarc(norm(sub(ref[b].tip, ref[b].pos)), norm(hand[s]));
      length[b] = std::min(len(hand[s]), 1.6 * length[b]);
    }
    b = s ? FOOT_R : FOOT_L;
    V3 flat = sub(ref[b].tip, ref[b].pos);
    flat.y = 0;
    length[b] = len(flat) * k;
    if (len(toe[s]) > 0.3 * length[b] && dot(toe[s], flat) > 0) {
      align[b] = qarc(norm(flat), norm(toe[s]));
      length[b] = clamp(len(toe[s]), 0.8 * length[b], 1.5 * length[b]);
    }
  }

  // Put the bones in the reference pose, then the soles on the ground.
  V3 pos[NUM_BONES], tip[NUM_BONES];
  for (int b = 1; b < NUM_BONES; b++) {
    int parent = ref[b].parent;
    pos[b] = add(pos[parent], qrotInv(align[parent], sub(p[b], p[parent])));
  }
  double ankle = std::min(p[FOOT_L].y, p[FOOT_R].y), refAnkle = ref[FOOT_L].pos.y * k;
  if (!within(ankle, 0.5 * refAnkle, 2 * refAnkle)) ankle = refAnkle;
  double lift = ankle - std::min(pos[FOOT_L].y, pos[FOOT_R].y);
  for (V3& v : pos) v.y += lift;

  // Sizes: half by the bone's own proportion, half by the body's.
  auto width = [&](int l, int r) { return len(sub(p[l], p[r])) / len(sub(ref[l].pos, ref[r].pos)); };
  double hips = width(THIGH_L, THIGH_R), shoulders = width(UPPER_ARM_L, UPPER_ARM_R), radius[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) {
    V3 dir = sub(ref[b].tip, ref[b].pos);
    double own = b == PELVIS ? hips : b == ABDOMEN || b == CHEST ? shoulders : length[b] / refLength(ref[b]);
    radius[b] = ref[b].radius * 0.5 * (clamp(own, 0.6 * k, 1.6 * k) + k);
    if (b == HEAD) radius[b] = ref[b].radius * clamp(own, 0.6 * k, 2.5 * k);
    if (b == FOOT_L || b == FOOT_R) {
      radius[b] = ref[b].radius * k;
      dir.y = 0;
      tip[b] = mad(pos[b], norm(dir), length[b]);
      tip[b].y = radius[b];
    } else if (NEXT[b] >= 0) {
      V3 d = sub(pos[NEXT[b]], pos[b]);
      double part = refLength(ref[b]) / len(sub(ref[NEXT[b]].pos, ref[b].pos));
      tip[b] = len(d) * part > 0.3 * length[b] ? mad(pos[b], d, part) : mad(pos[b], norm(dir), 0.3 * length[b]);
    } else tip[b] = mad(pos[b], norm(dir), length[b]);
  }

  // To metres.
  double height = tip[HEAD].y;
  double scale = within(height, 0.5, 3) ? 1 : map.skel.height / height;
  skel = map.skel;
  skel.height = height * scale;
  double tall = skel.height / map.skel.height;
  skel.mass = clamp(map.skel.mass * tall * tall * tall, 20, 200);
  double strength = skel.mass / map.skel.mass * tall;
  double check = strength;
  for (int b = 0; b < NUM_BONES; b++) {
    BoneDef& d = skel.bones[b];
    d.pos = mul(pos[b], scale);
    d.tip = mul(tip[b], scale);
    d.radius = radius[b] * scale;
    d.stiffness = ref[b].stiffness * strength;
    d.torque = ref[b].torque * strength;
    restPivot[b] = mul(p[b], scale);
    check += dot(d.pos, d.tip) + d.radius + align[b].w;
  }
  if (!std::isfinite(check)) fail("degenerate skeleton");

  toModel = mtrs({0, 0, 0}, axes, {1 / scale, 1 / scale, 1 / scale});
  fromModel = minv(toModel);
  M4 fromBody[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) fromBody[b] = mmul(minv(mrigid(align[b], restPivot[b])), fromModel);
  rest.resize(n);
  offset.resize(n);
  for (int i = 0; i < n; i++) {
    rest[i] = g.nodes[i].world;
    if (bodyOf[i] >= 0) offset[i] = mmul(fromBody[bodyOf[i]], rest[i]);
  }
  for (int b = 0; b < NUM_BONES; b++) {
    if (nodeOf[b] < 0) continue;
    const M4& m = offset[nodeOf[b]];
    V3 x{m.m[0], m.m[1], m.m[2]}, y{m.m[4], m.m[5], m.m[6]}, z{m.m[8], m.m[9], m.m[10]};
    double volume = dot(norm(x), cross(norm(y), norm(z)));
    if (volume < 1e-6 && volume > -1e-6) fail("node \"" + g.nodes[nodeOf[b]].name + "\" is scaled to nothing");
  }
}

void Rig::toNodes(const V3* pivot, const Q4* rot, M4* nodeWorld) const {
  M4 body[NUM_BONES];
  for (int b = 0; b < NUM_BONES; b++) body[b] = mmul(toModel, mrigid(rot[b], pivot[b]));
  for (size_t i = 0; i < rest.size(); i++) nodeWorld[i] = bodyOf[i] < 0 ? rest[i] : mmul(body[bodyOf[i]], offset[i]);
}

void Rig::fromNodes(const M4* nodeWorld, V3* pivot, Q4* rot) const {
  for (int b = 0; b < NUM_BONES; b++) {
    int node = nodeOf[b], parent = skel.bones[b].parent;
    if (node >= 0) {
      M4 body = mmul(mmul(fromModel, nodeWorld[node]), minv(offset[node]));
      pivot[b] = mpos(body);
      rot[b] = mrot(body);
    } else if (parent < 0) {
      pivot[b] = restPivot[b];
      rot[b] = align[b];
    } else {  // synthesised: rigid with its parent
      Q4 turn = qmul(rot[parent], qconj(align[parent]));
      pivot[b] = add(pivot[parent], qrot(turn, sub(restPivot[b], restPivot[parent])));
      rot[b] = qmul(turn, align[b]);
    }
  }
}

}  // namespace op
