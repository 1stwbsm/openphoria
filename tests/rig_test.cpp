// usage: rig_test <assets directory> <directory written by make_test_rigs.py>
// Checks json, glb and rig. Prints one "hash <file> <fnv-1a>" line per rig, which
// rig.test.mjs compares with its own.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include "../src/runtime/native/rig.hpp"
using namespace op;

static int failures = 0;
static void check(bool ok, const std::string& what) { if (!ok) { fprintf(stderr, "FAILED: %s\n", what.c_str()); failures++; } }

static std::string read(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  return {std::istreambuf_iterator<char>(f), {}};
}
static Glb parseGlb(const std::string& s) {
  std::vector<uint8_t> exact(s.begin(), s.end());  // so that the sanitiser sees any overrun
  return Glb::parse(exact.data(), exact.size());
}
template <class F> static std::string errorOf(F f) {  // empty when f does not throw
  try { f(); } catch (const std::runtime_error& e) { return e.what(); }
  return "";
}

struct Hash {
  uint64_t h = 14695981039346656037u;
  void put(double v) { unsigned char b[8]; memcpy(b, &v, 8); for (unsigned char c : b) h = (h ^ c) * 1099511628211u; }
  void put(V3 v) { put(v.x); put(v.y); put(v.z); }
  void put(Q4 q) { put(q.x); put(q.y); put(q.z); put(q.w); }
  void put(const M4& m) { for (double v : m.m) put(v); }
};

static double distance(const M4& a, const M4& b) {
  double d = 0;
  for (int i = 0; i < 16; i++) d = std::fmax(d, std::fabs(a.m[i] - b.m[i]));
  return d;
}
static double distance(V3 a, V3 b) { return len(sub(a, b)); }
static double angle(Q4 a, Q4 b) { return len(qlog(qmul(qconj(a), b))); }

static void testJson() {
  auto parse = [](const std::string& s) { return Json::parse(s.data(), s.size()); };
  Json j = parse(" {\"a\\n\\u00e9\\ud83d\\ude00\\ud800\" : [ 1, -0.5e1, true,false , null,\"\"], \"b\":{}, \"b\": 1e-3} ");
  check(j.keys[0] == "a\n\xC3\xA9\xF0\x9F\x98\x80\xEF\xBF\xBD", "json: string escapes");
  check(j.items[0].items.size() == 6 && j.items[0].items[1].number() == -5 && j.at("b").number() == 1e-3, "json: values");
  for (const char* bad : {"", " ", "{", "[", "[1", "[1,", "[1,]", "{\"a\"", "{\"a\":", "{\"a\":1", "{\"a\":1,}", "{a:1}", "\"", "\"\\", "\"\\u", "\"\\u12", "\"\\u12g4\"",
                          "\"\\ud800\\u", "\"\\x\"", "\"\n\"", "tru", "nul", "01", "-", "1.", ".5", "1e", "1e+", "+1", "NaN", "1e999", "1 2", "[1}", "'a'"})
    check(errorOf([&] { parse(bad); }).find("json: ") == 0, std::string("json: accepts ") + bad);
  check(!errorOf([&] { parse(std::string(100000, '[')); }).empty(), "json: depth limit");
  check(errorOf([&] { parse(std::string(100, '[') + std::string(100, ']')); }).empty(), "json: moderate depth");
}

static void testRig(const std::string& file, const Glb& glb, const Rig& r) {
  // The rest pose reproduces the model, and nodes above the pelvis never move.
  size_t n = glb.nodes.size();
  std::vector<M4> world(n);
  double extent = 0;
  for (const GlbNode& node : glb.nodes) extent = std::fmax(extent, len(mpos(node.world)));
  r.toNodes(r.restPivot, r.align, world.data());
  for (size_t i = 0; i < n; i++) check(distance(world[i], glb.nodes[i].world) < 1e-9 * extent, file + ": rest pose of " + glb.nodes[i].name);

  Hash h;
  h.put(r.skel.height); h.put(r.skel.mass);
  for (int b = 0; b < NUM_BONES; b++) {
    const BoneDef& d = r.skel.bones[b];
    h.put(d.pos); h.put(d.tip); h.put(d.radius); h.put(d.mass); h.put(d.min); h.put(d.max); h.put(d.rest); h.put(d.stiffness); h.put(d.torque);
    h.put(r.align[b]); h.put(r.restPivot[b]);
  }
  // Any pose survives the round trip, and nodes keep their distance to their body.
  Rng rng(7);
  for (int k = 0; k < 5; k++) {
    V3 pivot[NUM_BONES], pivot2[NUM_BONES];
    Q4 rot[NUM_BONES], rot2[NUM_BONES];
    for (int b = 0; b < NUM_BONES; b++) {
      pivot[b] = {rng.range(-2, 2), rng.range(-2, 2), rng.range(-2, 2)};
      rot[b] = qexp({rng.range(-2, 2), rng.range(-2, 2), rng.range(-2, 2)});
    }
    r.toNodes(pivot, rot, world.data());
    r.fromNodes(world.data(), pivot2, rot2);
    for (int b = 0; b < NUM_BONES; b++) {
      h.put(pivot2[b]); h.put(rot2[b]);
      int parent = r.skel.bones[b].parent;
      if (r.nodeOf[b] >= 0) check(distance(pivot[b], pivot2[b]) < 1e-9 && angle(rot[b], rot2[b]) < 1e-7, file + ": round trip of " + BONE_NAMES[b]);
      else check(std::fabs(distance(pivot2[b], pivot2[parent]) - distance(r.restPivot[b], r.restPivot[parent])) < 1e-9, file + ": synthesised " + BONE_NAMES[b]);
    }
    for (size_t i = 0; i < n; i++) {
      h.put(world[i]);
      if (r.bodyOf[i] < 0) check(distance(world[i], glb.nodes[i].world) == 0, file + ": free node moved");
      else for (int c = 0; c < 3; c++) {  // scale is preserved
        auto size = [&](const M4& m) { return len({m.m[c * 4], m.m[c * 4 + 1], m.m[c * 4 + 2]}); };
        check(std::fabs(size(world[i]) / size(glb.nodes[i].world) - 1) < 1e-9, file + ": scale of " + glb.nodes[i].name);
      }
    }
  }
  printf("hash %s %016llx\n", file.c_str(), static_cast<unsigned long long>(h.h));
}

static void testDefault(const RigMap& map, const Glb& glb) {
  Rig r = Rig::fromGlb(glb, map);
  for (int b = 0; b < NUM_BONES; b++) {
    const BoneDef &got = r.skel.bones[b], &want = map.skel.bones[b];
    check(distance(got.pos, want.pos) < 1e-4 && distance(got.tip, want.tip) < 1e-4 && std::fabs(got.radius - want.radius) < 1e-4, "DEFAULT.GLB: " + want.name);
    check(r.nodeOf[b] >= 0 && angle(r.align[b], {}) < 1e-4, "DEFAULT.GLB: node of " + want.name);
  }
  check(std::fabs(r.skel.height - 1.75) < 1e-4 && std::fabs(r.skel.mass - 75) < 0.02, "DEFAULT.GLB: size");
  testRig("DEFAULT.GLB", glb, r);
}

static void testVariant(const RigMap& standard, const std::string& dir, const Json& want) {
  const std::string file = want.at("file").string();
  Glb glb = parseGlb(read(dir + "/" + file));
  RigMap map = standard;
  const Json& names = want.at("override");
  for (size_t i = 0; i < names.keys.size(); i++) map.nodes[names.keys[i]] = names.items[i].string();
  Rig r;
  std::string error = errorOf([&] { r = Rig::fromGlb(glb, map); });
  check(error.empty(), file + ": " + error);
  if (!error.empty()) return;
  double height = want.at("height").number();
  for (int b = 0; b < NUM_BONES; b++) {
    const Json& node = want.at("bones").at(BONE_NAMES[b]);
    std::string got = r.nodeOf[b] < 0 ? "(none)" : glb.nodes[r.nodeOf[b]].name;
    check(got == (node.type == Json::NUL ? "(none)" : node.string()), file + ": " + BONE_NAMES[b] + " is mapped to " + got);
    const Json& p = want.at("pos").items[b];
    V3 pos = r.skel.bones[b].pos, right{p.items[0].num, p.items[1].num, p.items[2].num};
    check(distance(pos, right) < 2e-4, file + ": " + BONE_NAMES[b] + " is off by " + std::to_string(distance(pos, right)));
  }
  check(std::fabs(r.skel.height - height) < 2e-4, file + ": height " + std::to_string(r.skel.height));
  check(std::fabs(r.skel.mass - clamp(75 * std::pow(height / 1.75, 3), 20, 200)) < 0.05, file + ": mass " + std::to_string(r.skel.mass));
  for (int s = 0; s < 2; s++) check(std::fabs(r.skel.bones[s ? FOOT_R : FOOT_L].tip.y - r.skel.bones[s ? FOOT_R : FOOT_L].radius) < 1e-12, file + ": sole");
  testRig(file, glb, r);
}

// Damaged files must give an error or a rig, never a crash or a hang.
static void testDamage(const RigMap& map, const std::string& file) {
  for (size_t n = 0; n < file.size(); n += n < 64 ? 1 : 97) check(!errorOf([&] { parseGlb(file.substr(0, n)); }).empty(), "truncated file accepted");
  Rng rng(3);
  int parsed = 0, rigs = 0;
  for (int k = 0; k < 3000; k++) {
    std::string bad = file;
    for (int i = 0; i < 1 + k % 3; i++) {
      size_t at = size_t(rng.range(0, double(file.size())));
      bad[at] = k % 2 ? char('0' + int(rng.range(0, 10))) : char(rng.range(0, 256));
    }
    errorOf([&] { Glb g = parseGlb(bad); parsed++; Rig::fromGlb(g, map); rigs++; });
  }
  check(parsed > 100 && rigs > 100, "damage test reaches the rig code");
}

static void testErrors(const RigMap& map, const std::string& rigmap, const std::string& dir) {
  int bad = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    std::string name = e.path().filename().string();
    if (name.rfind("bad_", 0) != 0) continue;
    bad++;
    check(!errorOf([&] { parseGlb(read(e.path().string())); }).empty(), name + " is accepted");
  }
  check(bad >= 20, "malformed files are missing");

  auto has = [](const std::string& s, const char* part) { return s.find(part) != std::string::npos; };
  Glb noArms = parseGlb(read(dir + "/no_arms.glb"));
  std::string e = errorOf([&] { Rig::fromGlb(noArms, map); });
  check(has(e, "upper_arm_l, forearm_l, upper_arm_r, forearm_r") && has(e, "\"nodes\"") && !has(e, "thigh") && !has(e, "head"), "no_arms.glb: " + e);
  check(has(errorOf([&] { Rig::fromGlb(Glb{}, map); }), "pelvis"), "a file without nodes");

  RigMap wrong = map;
  wrong.nodes["head"] = "Nose";
  Glb glb = parseGlb(read(dir + "/mixamo.glb"));
  check(has(errorOf([&] { Rig::fromGlb(glb, wrong); }), "no such node"), "override with an unknown node");
  wrong.nodes = {{"shin_l", "mixamorig:LeftUpLeg"}};
  check(!errorOf([&] { Rig::fromGlb(glb, wrong); }).empty(), "override that contradicts the hierarchy");

  auto edited = [&](const std::string& from, const std::string& to) {
    std::string s = rigmap;
    size_t at = s.find(from);
    check(at != std::string::npos, "test edits " + from);
    s.replace(at, from.size(), to);
    return errorOf([&] { RigMap::parse(s.data(), s.size()); });
  };
  check(edited("openphoria.rigmap", "openphoria.rigmap").empty(), "RIGMAP is valid");
  for (auto [from, to] : {std::pair<const char*, const char*>{"openphoria.rigmap", "other"}, {"\"height\": 1.75", "\"height\": 0"}, {"\"nodes\": {}", "\"nodes\": {\"tail\": \"x\"}"},
                          {"\"nodes\": {}", "\"nodes\": {\"head\": 1}"}, {"\"name\": \"head\"", "\"name\": \"chest\""}, {"\"name\": \"head\"", "\"name\": \"tail\""},
                          {"\"parent\": \"abdomen\"", "\"parent\": \"pelvis\""}, {"[0.0, 1.49, 0.0]", "[0.0, 1.49]"}, {"[0.0, 1.49, 0.0]", "[0.0, 1.22, 0.0]"}, {"\"radius\": 0.09", "\"radius\": \"x\""}})
    check(!edited(from, to).empty(), std::string("RIGMAP accepts ") + to);
}

int main(int argc, char** argv) {
  if (argc != 3) { fprintf(stderr, "usage: rig_test <assets> <rigs>\n"); return 1; }
  const std::string assets = argv[1], dir = argv[2], rigmap = read(assets + "/RIGMAP.JSON");
  testJson();
  RigMap map = RigMap::parse(rigmap.data(), rigmap.size());

  Rig plain = Rig::fromMap(map);
  V3 pivot[NUM_BONES];
  Q4 rot[NUM_BONES];
  plain.fromNodes(nullptr, pivot, rot);
  for (int b = 0; b < NUM_BONES; b++) check(plain.nodeOf[b] < 0 && distance(pivot[b], map.skel.bones[b].pos) < 1e-12, "fromMap");

  testDefault(map, parseGlb(read(assets + "/DEFAULT.GLB")));
  const std::string text = read(dir + "/expected.json");
  const Json expected = Json::parse(text.data(), text.size());
  for (const Json& want : expected.array()) testVariant(map, dir, want);
  testErrors(map, rigmap, dir);
  testDamage(map, read(dir + "/mixamo.glb"));
  testDamage(map, read(dir + "/numbered.glb"));
  fprintf(stderr, failures ? "rig: %d failures\n" : "rig: ok\n", failures);
  return failures != 0;
}
