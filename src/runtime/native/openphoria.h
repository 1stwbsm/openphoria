/* openphoria: active ragdolls driven by a learned controller. C API.
 *
 * World space is metres with +Y up. Quaternions are x,y,z,w and matrices are
 * column-major. A character may be used from any thread, but only from one at a
 * time; a model may be shared by any number of characters. */
#ifndef OPENPHORIA_H
#define OPENPHORIA_H

#include <stddef.h>
#include <stdint.h>

#if defined(OPENPHORIA_STATIC)
#define OPENPHORIA_API
#elif defined(_WIN32)
#if defined(OPENPHORIA_BUILD)
#define OPENPHORIA_API __declspec(dllexport)
#else
#define OPENPHORIA_API __declspec(dllimport)
#endif
#else
#define OPENPHORIA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum { OP_NUM_BONES = 16 };

/* Bones, in RIGMAP.JSON order. */
enum {
  OP_PELVIS, OP_ABDOMEN, OP_CHEST, OP_HEAD,
  OP_UPPER_ARM_L, OP_FOREARM_L, OP_HAND_L, OP_UPPER_ARM_R, OP_FOREARM_R, OP_HAND_R,
  OP_THIGH_L, OP_SHIN_L, OP_FOOT_L, OP_THIGH_R, OP_SHIN_R, OP_FOOT_R
};

typedef enum { OP_MODE_BALANCE, OP_MODE_FALL, OP_MODE_DOWN, OP_MODE_RISE } op_mode;

typedef struct op_model op_model;       /* the networks of MODEL.BIN */
typedef struct op_ragdoll op_ragdoll;

/* The reason the last call on this thread failed. Never NULL. */
OPENPHORIA_API const char* op_last_error(void);

/* Returns NULL on failure. The data is copied. */
OPENPHORIA_API op_model* op_model_load(const void* bin, size_t size);
OPENPHORIA_API void op_model_free(op_model* model);

/* Creates a character from a RIGMAP.JSON and a rigged GLB. Without a GLB
 * (glb = NULL, glb_size = 0) it has the default proportions and no nodes: use
 * op_get_bone. Without a model only the joint springs act. The ragdoll keeps the model
 * alive, so either may be freed first. Returns NULL on failure. */
OPENPHORIA_API op_ragdoll* op_ragdoll_create(const op_model* model, const char* rigmap, size_t rigmap_size,
                                             const void* glb, size_t glb_size);
/* The same, in the world of another ragdoll: the two collide and share ground and boxes.
 * op_step on either advances both, so call it for one of them only. Add balls after the
 * last ragdoll, and free ragdolls that share a world together. */
OPENPHORIA_API op_ragdoll* op_ragdoll_create_beside(op_ragdoll* other, const op_model* model, const char* rigmap, size_t rigmap_size,
                                                    const void* glb, size_t glb_size);
OPENPHORIA_API void op_ragdoll_free(op_ragdoll* r);

/* Static collision geometry. The plane is dot(normal, p) = offset. */
OPENPHORIA_API void op_add_plane(op_ragdoll* r, const float normal[3], float offset, float friction);
OPENPHORIA_API void op_add_box(op_ragdoll* r, const float center[3], const float rotation[4], const float half_extents[3], float friction);
OPENPHORIA_API void op_clear_statics(op_ragdoll* r);

/* Puts the character at rest, standing with its feet at a point. */
OPENPHORIA_API void op_reset(op_ragdoll* r, const float feet[3], float yaw);
/* Takes over from animation: node world matrices (16 floats per GLB node) now
 * and dt seconds earlier. `before` may be NULL for a pose without motion. */
OPENPHORIA_API void op_set_pose(op_ragdoll* r, const float* now, const float* before, float dt);

/* Advances by dt seconds, in fixed 1/60 s ticks with interpolated output. */
OPENPHORIA_API void op_step(op_ragdoll* r, float dt);

/* 0 is limp, 1 is full strength. */
OPENPHORIA_API void op_set_strength(op_ragdoll* r, float strength);
OPENPHORIA_API op_mode op_get_mode(const op_ragdoll* r);

/* Applies an impulse in N s. A hard hit also makes a hand reach for the spot. */
OPENPHORIA_API void op_hit(op_ragdoll* r, int bone, const float point[3], const float impulse[3]);
/* Returns the bone hit first by a ray, or -1. `point` and `distance` may be NULL. */
OPENPHORIA_API int op_raycast(const op_ragdoll* r, const float origin[3], const float dir[3], float point[3], float* distance);
/* Pulls a point of the body towards a target until released. */
OPENPHORIA_API void op_grab(op_ragdoll* r, int bone, const float point[3]);
OPENPHORIA_API void op_move_grab(op_ragdoll* r, const float target[3]);
OPENPHORIA_API void op_release(op_ragdoll* r);

/* Dynamic balls that collide with the character. Returns the ball's index. */
OPENPHORIA_API int op_add_ball(op_ragdoll* r, const float position[3], const float velocity[3], float radius, float mass);
OPENPHORIA_API int op_get_ball(const op_ragdoll* r, int index, float position[3]); /* 0 if there is no such ball */
OPENPHORIA_API void op_remove_balls(op_ragdoll* r);

/* Output. Node matrices are world matrices in the model's own units and axes. */
OPENPHORIA_API int op_node_count(const op_ragdoll* r);
OPENPHORIA_API int op_node_of_bone(const op_ragdoll* r, int bone); /* -1 if the rig lacks it */
OPENPHORIA_API void op_get_nodes(const op_ragdoll* r, float* matrices); /* 16 floats per node */
/* The matrix that takes the model's units and axes to world space: draw a node
 * with this times its node matrix. */
OPENPHORIA_API void op_get_model_to_world(const op_ragdoll* r, float matrix[16]);
/* A bone's joint position and rotation relative to the reference pose. */
OPENPHORIA_API void op_get_bone(const op_ragdoll* r, int bone, float position[3], float rotation[4]);
/* Normal contact impulse on a bone during the last tick, N s: for sounds and damage. */
OPENPHORIA_API float op_get_contact_impulse(const op_ragdoll* r, int bone);

#ifdef __cplusplus
}
#endif
#endif
