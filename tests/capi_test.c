/* usage: capi_test <repo root>
 * Calls every function of the C API from C, including the ways they can fail. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/runtime/native/openphoria.h"

#define CHECK(ok) do { if (!(ok)) { fprintf(stderr, "FAILED: line %d: %s (last error: %s)\n", __LINE__, #ok, op_last_error()); exit(1); } } while (0)

static const float ZERO[3] = {0, 0, 0}, UP[3] = {0, 1, 0};
static const float DT = 1.0f / 60;

typedef struct { unsigned char* data; size_t size; } blob;

/* size is 0 if there is no such file */
static blob read_file(const char* root, const char* name) {
  char path[4096];
  blob b = {NULL, 0};
  long size;
  FILE* f;
  snprintf(path, sizeof path, "%s/%s", root, name);
  f = fopen(path, "rb");
  if (!f) return b;
  fseek(f, 0, SEEK_END);
  size = ftell(f);
  rewind(f);
  b.data = malloc((size_t)size + 1);
  CHECK(size > 0 && b.data && fread(b.data, 1, (size_t)size, f) == (size_t)size);
  b.data[size] = 0;
  b.size = (size_t)size;
  fclose(f);
  return b;
}

/* A MODEL.BIN with one network that has no hidden layer and all weights 0, so it always asks for the rest pose */
static blob zero_model(uint32_t in, uint32_t out) {
  const char name[] = "balance";
  size_t i, floats = 2 * in + out + (in + 1) * out, n = 0;
  uint32_t head[2] = {1, 1}, sizes[3], crc = ~0u;
  blob b;
  int k;
  sizes[0] = 2; sizes[1] = in; sizes[2] = out;
  b.size = 4 + 8 + 1 + 7 + 12 + 4 * floats + 4;
  b.data = calloc(b.size, 1);
  CHECK(b.data);
  memcpy(b.data, "OPHM", 4); n = 4;
  memcpy(b.data + n, head, 8); n += 8;       /* version, count; assumes a little-endian machine */
  b.data[n++] = 7;
  memcpy(b.data + n, name, 7); n += 7;
  memcpy(b.data + n, sizes, 12);
  for (i = 0; i < b.size - 4; i++)
    for (crc ^= b.data[i], k = 0; k < 8; k++) crc = (crc >> 1) ^ (crc & 1 ? 0xEDB88320u : 0);
  crc = ~crc;
  memcpy(b.data + b.size - 4, &crc, 4);
  return b;
}

static int all_finite(const float* f, size_t n) {
  size_t i;
  for (i = 0; i < n; i++) if (!isfinite(f[i])) return 0;
  return 1;
}

static float distance(const float a[3], const float b[3]) {
  float x = a[0] - b[0], y = a[1] - b[1], z = a[2] - b[2];
  return sqrtf(x * x + y * y + z * z);
}

static void test_errors(blob map, blob glb) {
  static const char junk[] = "this is not a file of any known kind, whatever it says";
  blob good = zero_model(138, 32), wrong = zero_model(137, 32);
  op_model* m;

  CHECK(!op_model_load(NULL, 0) && op_last_error()[0]);
  CHECK(!op_model_load(junk, sizeof junk) && op_last_error()[0]);
  CHECK(!op_model_load(good.data, good.size - 1) && op_last_error()[0]);
  good.data[60] ^= 1;
  CHECK(!op_model_load(good.data, good.size) && strstr(op_last_error(), "checksum"));
  good.data[60] ^= 1;
  CHECK(!op_model_load(wrong.data, wrong.size) && strstr(op_last_error(), "balance"));
  m = op_model_load(good.data, good.size);
  CHECK(m && !op_last_error()[0]);  /* a success clears the error */
  op_model_free(m);

  CHECK(!op_ragdoll_create(NULL, NULL, 0, NULL, 0) && op_last_error()[0]);
  CHECK(!op_ragdoll_create(NULL, junk, sizeof junk, NULL, 0) && op_last_error()[0]);
  CHECK(!op_ragdoll_create(NULL, "{}", 2, NULL, 0) && op_last_error()[0]);
  CHECK(!op_ragdoll_create(NULL, (const char*)map.data, map.size / 2, NULL, 0) && op_last_error()[0]);
  CHECK(!op_ragdoll_create(NULL, (const char*)map.data, map.size, junk, sizeof junk) && op_last_error()[0]);
  CHECK(!op_ragdoll_create(NULL, (const char*)map.data, map.size, glb.data, glb.size / 2) && op_last_error()[0]);
  op_model_free(NULL);
  op_ragdoll_free(NULL);
  free(good.data);
  free(wrong.data);
}

static void test_ragdoll(op_ragdoll* r, int has_nodes) {
  const float feet[3] = {1, 0, 2}, normal[3] = {0, 2, 0}, box[3] = {1, 0.1f, 6}, level[4] = {0, 0, 0, 1}, half[3] = {0.5f, 0.1f, 0.5f};
  const float push[3] = {0, 0, -90}, front[3] = {1, 1.2f, 7}, back[3] = {0, 0, -1}, sky[3] = {0, 9, 0};
  float p[3], p2[3], q[4], hit[3], d = -1, contact = 0, matrix[16];
  int i, b, n = op_node_count(r);
  float *now, *before;

  op_add_plane(r, normal, 0, 0.9f);  /* normalised by the runtime */
  op_add_box(r, box, level, half, 0.8f);
  op_reset(r, feet, 0);
  CHECK(op_get_mode(r) == OP_MODE_BALANCE);
  op_get_bone(r, OP_PELVIS, p, q);
  CHECK(fabsf(p[0] - 1) < 0.1f && fabsf(p[2] - 2) < 0.1f && p[1] > 0.5f && p[1] < 1.5f);
  CHECK(fabsf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3] - 1) < 1e-4f);

  /* nodes: every bone's node is where the bone is, once taken to metres */
  CHECK(has_nodes ? n > 0 : n == 0);
  now = calloc((size_t)n * 16 + 1, sizeof *now);
  before = calloc((size_t)n * 16 + 1, sizeof *before);
  CHECK(now && before);
  op_get_nodes(r, now);
  CHECK(all_finite(now, (size_t)n * 16));
  op_get_model_to_world(r, matrix);
  CHECK(all_finite(matrix, 16) && matrix[15] == 1);
  for (b = 0; b < OP_NUM_BONES; b++) {
    int node = op_node_of_bone(r, b), k;
    CHECK(node >= -1 && node < n && (!has_nodes || node >= 0));
    if (node < 0) continue;
    op_get_bone(r, b, p, q);
    for (k = 0; k < 3; k++)
      p2[k] = matrix[k] * now[node * 16 + 12] + matrix[4 + k] * now[node * 16 + 13] + matrix[8 + k] * now[node * 16 + 14] + matrix[12 + k];
    CHECK(distance(p, p2) < 0.03f);  /* the body's joint and the node may differ a little */
  }
  CHECK(op_node_of_bone(r, -1) == -1 && op_node_of_bone(r, OP_NUM_BONES) == -1);

  /* rays */
  b = op_raycast(r, front, back, hit, &d);
  CHECK(b >= 0 && b < OP_NUM_BONES && d > 4 && d < 5 && fabsf(hit[1] - 1.2f) < 0.01f);
  CHECK(op_raycast(r, front, back, NULL, NULL) == b);
  CHECK(op_raycast(r, sky, UP, hit, &d) == -1);

  /* a grab lifts the character off the ground */
  op_get_bone(r, OP_CHEST, p, q);
  op_grab(r, OP_CHEST, p);
  p[1] += 1;
  op_move_grab(r, p);
  for (i = 0; i < 120; i++) op_step(r, DT);
  op_get_bone(r, OP_CHEST, p2, q);
  CHECK(p2[1] > p[1] - 0.5f);
  op_release(r);

  /* contacts, once it is back down; a bone index out of range is ignored */
  for (i = 0; i < 90; i++) {
    op_step(r, DT);
    for (b = 0; b < OP_NUM_BONES; b++) contact += op_get_contact_impulse(r, b);
  }
  CHECK(contact > 0 && op_get_contact_impulse(r, 99) == 0);
  op_hit(r, 99, ZERO, push);
  op_grab(r, -1, ZERO);
  op_get_bone(r, 99, p, q);

  /* a shove */
  op_reset(r, feet, 0);
  op_get_nodes(r, before);
  op_get_bone(r, OP_CHEST, p, q);
  op_hit(r, OP_CHEST, p, push);
  for (i = 0; i < 6; i++) op_step(r, DT);
  op_get_nodes(r, now);
  op_get_bone(r, OP_CHEST, p2, q);
  CHECK(p2[2] < p[2] - 0.02f);

  /* the pose goes in as it came out, with and without motion */
  op_set_pose(r, now, before, 6 * DT);
  op_set_pose(r, now, NULL, 0);
  if (n) {
    op_get_nodes(r, before);
    for (i = 0; i < n; i++) CHECK(distance(now + i * 16 + 12, before + i * 16 + 12) < 0.05f);
  }

  /* limp: down after a while */
  op_reset(r, feet, 1);
  op_set_strength(r, 0);
  for (i = 0; i < 480; i++) op_step(r, DT);
  CHECK(op_get_mode(r) == OP_MODE_DOWN);
  op_set_strength(r, 5);  /* clamped */

  /* balls */
  CHECK(!op_get_ball(r, 0, p));
  p[0] = 5; p[1] = 2; p[2] = 5;
  CHECK(op_add_ball(r, p, ZERO, 0.1f, 1) == 0 && op_add_ball(r, sky, UP, 0.1f, 1) == 1);
  for (i = 0; i < 180; i++) op_step(r, DT);
  CHECK(op_get_ball(r, 0, p2) && fabsf(p2[1] - 0.1f) < 0.03f && op_get_ball(r, 1, p2));
  CHECK(!op_get_ball(r, 2, p2) && !op_get_ball(r, -1, p2));
  op_remove_balls(r);
  CHECK(!op_get_ball(r, 0, p2));

  /* without ground it falls */
  op_clear_statics(r);
  op_reset(r, feet, 0);
  for (i = 0; i < 60; i++) op_step(r, DT);
  op_get_bone(r, OP_PELVIS, p, q);
  CHECK(p[1] < -2);
  op_get_nodes(r, now);
  CHECK(all_finite(now, (size_t)n * 16));
  free(now);
  free(before);
}

int main(int argc, char** argv) {
  blob map, glb, trained, zero = zero_model(138, 32);
  op_model *model, *shared;
  op_ragdoll *bare, *a, *b;
  float p[3], p2[3], q[4];
  int i;

  if (argc < 2) { fprintf(stderr, "usage: capi_test <repo root>\n"); return 1; }
  map = read_file(argv[1], "assets/RIGMAP.JSON");
  glb = read_file(argv[1], "assets/DEFAULT.GLB");
  trained = read_file(argv[1], "build/MODEL.BIN");
  CHECK(map.size && glb.size);
  CHECK(op_last_error() && !op_last_error()[0]);
  test_errors(map, glb);

  bare = op_ragdoll_create(NULL, (const char*)map.data, map.size, NULL, 0);
  CHECK(bare);
  test_ragdoll(bare, 0);
  op_ragdoll_free(bare);

  model = op_model_load(zero.data, zero.size);
  CHECK(model);
  a = op_ragdoll_create(model, (const char*)map.data, map.size, glb.data, glb.size);
  CHECK(a);
  op_model_free(model);  /* the ragdoll keeps it alive */
  test_ragdoll(a, 1);
  op_ragdoll_free(a);

  if (trained.size) {  /* two characters share one model and stay in step */
    shared = op_model_load(trained.data, trained.size);
    CHECK(shared);
    a = op_ragdoll_create(shared, (const char*)map.data, map.size, glb.data, glb.size);
    b = op_ragdoll_create(shared, (const char*)map.data, map.size, glb.data, glb.size);
    CHECK(a && b);
    op_add_plane(a, UP, 0, 0.9f);
    op_add_plane(b, UP, 0, 0.9f);
    for (i = 0; i < 120; i++) { op_step(a, DT); op_step(b, DT); }
    op_get_bone(a, OP_HEAD, p, q);
    op_get_bone(b, OP_HEAD, p2, q);
    CHECK(memcmp(p, p2, sizeof p) == 0);
    op_ragdoll_free(a);
    op_ragdoll_free(b);
    op_model_free(shared);
  }
  free(map.data);
  free(glb.data);
  free(trained.data);
  free(zero.data);
  puts("the C API works");
  return 0;
}
