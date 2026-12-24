#include "openphoria.h"

#include <exception>
#include <string>

#include "ragdoll.hpp"

using namespace op;

struct op_model { std::shared_ptr<const Model> model; };
struct op_ragdoll { Ragdoll r; };

namespace {

thread_local std::string lastError;

template <class F> auto guarded(F f) -> decltype(f()) {
  try {
    lastError.clear();
    return f();
  } catch (const std::exception& e) {
    lastError = e.what();
  } catch (...) {
    lastError = "unknown error";
  }
  return nullptr;
}

V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
void put(float* o, V3 v) { o[0] = (float)v.x; o[1] = (float)v.y; o[2] = (float)v.z; }
bool isBone(int b) { return b >= 0 && b < NUM_BONES; }

std::vector<M4> matrices(const float* f, size_t n) {
  std::vector<M4> m(n);
  for (size_t i = 0; i < n * 16; i++) m[i / 16].m[i % 16] = f[i];
  return m;
}

}  // namespace

const char* op_last_error(void) { return lastError.c_str(); }

op_model* op_model_load(const void* bin, size_t size) {
  return guarded([&] {
    auto m = std::make_shared<Model>(Model::parse(static_cast<const uint8_t*>(bin), size));
    for (const auto& n : m->nets)
      if (n.second.sizes.front() != NUM_OBS || n.second.sizes.back() != NUM_ACTIONS)
        throw std::runtime_error("network '" + n.first + "' was trained for a different version of the runtime");
    return new op_model{m};
  });
}
void op_model_free(op_model* m) { delete m; }

op_ragdoll* op_ragdoll_create(const op_model* model, const char* json, size_t jsonSize, const void* glb, size_t glbSize) {
  return op_ragdoll_create_beside(nullptr, model, json, jsonSize, glb, glbSize);
}
op_ragdoll* op_ragdoll_create_beside(op_ragdoll* other, const op_model* model, const char* json, size_t jsonSize, const void* glb, size_t glbSize) {
  return guarded([&] {
    RigMap map = RigMap::parse(json, jsonSize);
    Rig rig = glb ? Rig::fromGlb(Glb::parse(static_cast<const uint8_t*>(glb), glbSize), map) : Rig::fromMap(map);
    return new op_ragdoll{Ragdoll(std::move(rig), model ? model->model : nullptr, other ? &other->r : nullptr)};
  });
}
void op_ragdoll_free(op_ragdoll* r) { delete r; }

void op_add_plane(op_ragdoll* r, const float n[3], float d, float friction) { r->r.world.addPlane(v3(n), d, friction); }
void op_add_box(op_ragdoll* r, const float c[3], const float q[4], const float h[3], float friction) {
  r->r.world.addBox(v3(c), {q[0], q[1], q[2], q[3]}, v3(h), friction);
}
void op_clear_statics(op_ragdoll* r) { r->r.world.clearStatics(); }

void op_reset(op_ragdoll* r, const float feet[3], float yaw) { r->r.reset(v3(feet), yaw); }
void op_set_pose(op_ragdoll* r, const float* now, const float* before, float dt) {
  size_t n = r->r.rig.bodyOf.size();
  std::vector<M4> a = matrices(now, n), b = before ? matrices(before, n) : std::vector<M4>();
  r->r.setPoseFromNodes(a.data(), before ? b.data() : nullptr, dt);
}

void op_step(op_ragdoll* r, float dt) { r->r.step(dt); }
void op_set_strength(op_ragdoll* r, float s) { r->r.strength = clamp(s, 0, 1); }
op_mode op_get_mode(const op_ragdoll* r) { return static_cast<op_mode>(r->r.mode); }

void op_hit(op_ragdoll* r, int bone, const float p[3], const float j[3]) { if (isBone(bone)) r->r.hit(bone, v3(p), v3(j)); }
int op_raycast(const op_ragdoll* r, const float o[3], const float d[3], float p[3], float* distance) {
  RayHit h = r->r.raycast(v3(o), v3(d));
  if (h.bone >= 0 && p) put(p, h.point);
  if (h.bone >= 0 && distance) *distance = (float)h.distance;
  return h.bone;
}
void op_grab(op_ragdoll* r, int bone, const float p[3]) { if (isBone(bone)) r->r.grab(bone, v3(p)); }
void op_move_grab(op_ragdoll* r, const float t[3]) { r->r.moveGrab(v3(t)); }
void op_release(op_ragdoll* r) { r->r.release(); }

int op_add_ball(op_ragdoll* r, const float p[3], const float v[3], float radius, float mass) {
  r->r.addBall(v3(p), v3(v), radius, mass);
  return (int)r->r.balls.size() - 1;
}
int op_get_ball(const op_ragdoll* r, int i, float p[3]) {
  if (i < 0 || i >= (int)r->r.balls.size()) return 0;
  put(p, r->r.balls[i].pos);
  return 1;
}
void op_remove_balls(op_ragdoll* r) { r->r.removeBalls(); }

int op_node_count(const op_ragdoll* r) { return (int)r->r.rig.bodyOf.size(); }
int op_node_of_bone(const op_ragdoll* r, int bone) { return isBone(bone) ? r->r.rig.nodeOf[bone] : -1; }
void op_get_nodes(const op_ragdoll* r, float* out) {
  std::vector<M4> m(r->r.rig.bodyOf.size());
  r->r.nodes(m.data());
  for (size_t i = 0; i < m.size() * 16; i++) out[i] = (float)m[i / 16].m[i % 16];
}
void op_get_model_to_world(const op_ragdoll* r, float m[16]) {
  for (int i = 0; i < 16; i++) m[i] = (float)r->r.rig.fromModel.m[i];
}
void op_get_bone(const op_ragdoll* r, int bone, float p[3], float q[4]) {
  if (!isBone(bone)) return;
  put(p, r->r.pivot(bone));
  Q4 o = r->r.world.rot(r->r.body(bone));
  q[0] = (float)o.x; q[1] = (float)o.y; q[2] = (float)o.z; q[3] = (float)o.w;
}
float op_get_contact_impulse(const op_ragdoll* r, int bone) { return isBone(bone) ? (float)r->r.world.impulse[r->r.body(bone)] : 0; }
