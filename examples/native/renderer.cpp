#include "renderer.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <thread>
#include "../../src/gp/json.hpp"
#include "stb_image.h"
#include <glad/gl.h>

namespace demo {
namespace {

constexpr int SHADOW_SIZE = 4096;
constexpr GLenum ANISOTROPY = 0x84FE, MAX_ANISOTROPY = 0x84FF;
constexpr double SHADOW_EXTENT = 11, FOV = 0.6;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

void append(std::vector<float>& list, V3 v) { for (double c : {v.x, v.y, v.z}) list.push_back(float(c)); }

// The inverse of a matrix whose bottom row is 0 0 0 1
M4 inverse(const M4& a) {
  const double* m = a.m;
  V3 x{m[0], m[1], m[2]}, y{m[4], m[5], m[6]}, z{m[8], m[9], m[10]}, t{m[12], m[13], m[14]};
  V3 r0 = cross(y, z), r1 = cross(z, x), r2 = cross(x, y);
  double d = 1 / dot(x, r0);
  r0 = mul(r0, d); r1 = mul(r1, d); r2 = mul(r2, d);
  M4 r;
  double v[16] = {r0.x, r1.x, r2.x, 0, r0.y, r1.y, r2.y, 0, r0.z, r1.z, r2.z, 0, -dot(r0, t), -dot(r1, t), -dot(r2, t), 1};
  std::copy(v, v + 16, r.m);
  return r;
}

M4 frame(V3 x, V3 y, V3 z, V3 t) {
  M4 r;
  double v[16] = {x.x, x.y, x.z, 0, y.x, y.y, y.z, 0, z.x, z.y, z.z, 0, t.x, t.y, t.z, 1};
  std::copy(v, v + 16, r.m);
  return r;
}

void sendMatrix(int at, const M4& m) {
  float f[16];
  for (int i = 0; i < 16; i++) f[i] = float(m.m[i]);
  glUniformMatrix4fv(at, 1, GL_FALSE, f);
}

// ---- reading a .glb, which may be anything the user dropped on the window ----

struct Source {
  Json json;
  const unsigned char* bin = nullptr;
  size_t binSize = 0;

  explicit Source(File file) {
    auto u32 = [&](size_t at) { uint32_t v; std::memcpy(&v, file.data + at, 4); return size_t(v); };
    if (file.size < 20 || u32(0) != 0x46546C67) fail("This is not a binary glTF (.glb) file.");
    size_t text = u32(12);
    if (text > file.size - 20) fail("The file is truncated.");
    json = Json::parse(reinterpret_cast<const char*>(file.data) + 20, text);
    size_t at = 20 + text;
    if (at + 8 <= file.size && u32(at + 4) == 0x004E4942) {
      binSize = u32(at);
      bin = file.data + at + 8;
      if (binSize > file.size - at - 8) fail("The file is truncated.");
    }
  }

  const Json* item(const char* list, const Json* index) const {
    const Json* all = json.find(list);
    if (!all || !index) return nullptr;
    return &all->items[size_t(index->index(all->array().size()))];
  }

  static size_t size(const Json& j, const char* key, size_t otherwise) {
    const Json* v = j.find(key);
    return v ? size_t(v->index(size_t(1) << 31)) : otherwise;
  }

  std::vector<unsigned char> view(const Json& bufferView) const {
    size_t from = size(bufferView, "byteOffset", 0), length = size(bufferView, "byteLength", 0);
    if (size(bufferView, "buffer", 0) != 0 || from + length > binSize) fail("A buffer view is out of bounds.");
    return {bin + from, bin + from + length};
  }

  std::vector<float> accessor(const Json* index, int* components = nullptr) const {
    const Json* a = item("accessors", index);
    if (!a) fail("An accessor is missing.");
    if (a->find("sparse")) fail("Sparse accessors are not supported.");
    const Json* v = item("bufferViews", a->find("bufferView"));
    if (!v) fail("A buffer view is missing.");
    static const std::map<std::string, int> SIZES = {{"SCALAR", 1}, {"VEC2", 2}, {"VEC3", 3}, {"VEC4", 4}, {"MAT4", 16}};
    auto found = SIZES.find(a->at("type").string());
    if (found == SIZES.end()) fail("An accessor has a type that is not supported.");
    size_t n = size_t(found->second), type = size(*a, "componentType", 0), count = size(*a, "count", 0), bytes = type == 5126 || type == 5125 ? 4 : type == 5122 || type == 5123 ? 2 : 1;
    if (type < 5120 || type > 5126 || type == 5124) fail("An accessor has a bad component type.");
    size_t from = size(*v, "byteOffset", 0), at = size(*a, "byteOffset", 0), length = size(*v, "byteLength", 0), stride = size(*v, "byteStride", n * bytes);
    if (size(*v, "buffer", 0) != 0 || stride < n * bytes || from + length > binSize || (count > 0 && at + (count - 1) * stride + n * bytes > length))
      fail("An accessor is out of bounds.");
    const Json* flag = a->find("normalized");
    bool normalized = flag && flag->boolean;
    std::vector<float> out(count * n);
    for (size_t i = 0; i < count; i++)
      for (size_t c = 0; c < n; c++) {
        const unsigned char* p = bin + from + at + i * stride + c * bytes;
        double x = 0, most = 1;
        if (type == 5126) { float f; std::memcpy(&f, p, 4); x = double(f); }
        else if (type == 5125) { uint32_t u; std::memcpy(&u, p, 4); x = u; }
        else if (type == 5123) { uint16_t u; std::memcpy(&u, p, 2); x = u; most = 65535; }
        else if (type == 5122) { int16_t s; std::memcpy(&s, p, 2); x = s; most = 32767; }
        else if (type == 5121) { x = *p; most = 255; }
        else { x = static_cast<signed char>(*p); most = 127; }
        out[i * n + c] = float(normalized ? std::max(x / most, -1.0) : x);
      }
    if (components) *components = int(n);
    return out;
  }

  // Through integers, as floats cannot hold large ones
  std::vector<unsigned> indices(const Json* index, size_t vertices) const {
    const Json* a = item("accessors", index);
    const Json* v = a ? item("bufferViews", a->find("bufferView")) : nullptr;
    if (!v || a->find("sparse")) fail("The indices of a mesh cannot be read.");
    size_t type = size(*a, "componentType", 0), count = size(*a, "count", 0), bytes = type == 5125 ? 4 : type == 5123 ? 2 : 1;
    size_t from = size(*v, "byteOffset", 0), at = size(*a, "byteOffset", 0), length = size(*v, "byteLength", 0);
    if (from + length > binSize || at + count * bytes > length) fail("The indices of a mesh are out of bounds.");
    std::vector<unsigned> out(count);
    for (size_t i = 0; i < count; i++) {
      const unsigned char* p = bin + from + at + i * bytes;
      if (bytes == 4) { uint32_t u; std::memcpy(&u, p, 4); out[i] = u; }
      else if (bytes == 2) { uint16_t u; std::memcpy(&u, p, 2); out[i] = u; }
      else out[i] = *p;
      if (out[i] >= vertices) fail("A mesh refers to vertices that it does not have.");
    }
    return out;
  }
};

void factors(const Json* list, float* out, size_t n) {
  if (list && list->array().size() == n)
    for (size_t i = 0; i < n; i++) out[i] = float(list->items[i].number());
}

struct Picture { std::vector<unsigned char> file; unsigned char* pixels = nullptr; int width = 0, height = 0; };

}  // namespace

// ---- camera ----

Camera Camera::look(V3 target, double yaw, double pitch, double distance, double room, double width, double height) {
  Camera c;
  c.aspect = width / std::max(height, 1.0);
  c.tan = std::tan(FOV / 2);
  c.target = target;
  c.back = {std::sin(yaw) * std::cos(pitch), std::sin(pitch), std::cos(yaw) * std::cos(pitch)};
  c.eye = mad(target, c.back, std::min(distance * std::max(1.0, 0.72 / c.aspect), room));
  c.right = norm(cross({0, 1, 0}, c.back));
  c.up = cross(c.back, c.right);
  return c;
}

V3 Camera::ray(double x, double y, double width, double height) const {
  V3 side = mul(right, (2 * x / width - 1) * tan * aspect), rise = mul(up, (1 - 2 * y / height) * tan);
  return norm(add(mul(back, -1), add(side, rise)));
}

// ---- shapes ----

Renderer::Shape Renderer::cube() {
  Shape s;
  for (int axis = 0; axis < 3; axis++)
    for (int side : {-1, 1}) {
      unsigned first = unsigned(s.positions.size() / 3);
      const int corners[4][2] = {{-1, -1}, {side, -side}, {1, 1}, {-side, side}};
      for (auto& corner : corners) {
        float v[3], n[3] = {0, 0, 0};
        v[axis] = float(side); v[(axis + 1) % 3] = float(corner[0]); v[(axis + 2) % 3] = float(corner[1]);
        n[axis] = float(side);
        s.positions.insert(s.positions.end(), v, v + 3);
        s.normals.insert(s.normals.end(), n, n + 3);
      }
      for (unsigned i : {0, 1, 2, 0, 2, 3}) s.indices.push_back(first + i);
    }
  return s;
}

// Radius 1 around the Y axis, from -1 to 1
Renderer::Shape Renderer::cylinder(int sides) {
  Shape s;
  for (double y : {-1.0, 1.0})
    for (bool flat : {false, true})
      for (int i = 0; i <= sides; i++) {
        double a = 2 * PI * (i % sides) / sides;
        append(s.positions, {std::sin(a), y, std::cos(a)});
        append(s.normals, flat ? V3{0, y, 0} : V3{std::sin(a), 0, std::cos(a)});
      }
  unsigned row = unsigned(sides) + 1;  // rows: lower side, lower cap, upper side, upper cap
  for (unsigned i = 0; i < unsigned(sides); i++) {
    for (unsigned k : {i, i + 1, 2 * row + i, i + 1, 2 * row + i + 1, 2 * row + i}) s.indices.push_back(k);
    if (i > 0 && i + 1 < unsigned(sides)) for (unsigned k : {row, row + i + 1, row + i, 3 * row, 3 * row + i, 3 * row + i + 1}) s.indices.push_back(k);
  }
  return s;
}

Renderer::Shape Renderer::sphere(int columns, int rows) {
  Shape s;
  for (int r = 0; r <= rows; r++)
    for (int c = 0; c <= columns; c++) {
      double a = PI * r / rows, b = 2 * PI * (c % columns) / columns;
      append(s.positions, {std::sin(a) * std::sin(b), std::cos(a), std::sin(a) * std::cos(b)});
      unsigned i = unsigned(r * (columns + 1) + c), n = unsigned(columns);
      if (c == columns) continue;
      if (r > 0 && r < rows) for (unsigned k : {i, i + n + 1, i + 1}) s.indices.push_back(k);
      if (r < rows - 1) for (unsigned k : {i + 1, i + n + 1, i + n + 2}) s.indices.push_back(k);
    }
  s.normals = s.positions;
  return s;
}

// Rings around the axis, the outside, the inside and the rims, in bands of colour
Renderer::Shape Renderer::tube(const Pipe& pipe) {
  const int sides = 24;
  const size_t band = 6, every = 2, length = 8;  // points for each colour, points for each ring, rings for each chunk
  struct Ring { V3 p, u, v, way; };
  std::vector<Ring> rings;
  Shape s;
  s.starts.clear();
  size_t last = pipe.points.size() - 1;
  V3 side;
  for (size_t i = 0; i <= last; i++) {  // turned along without twisting
    V3 way = norm(sub(pipe.points[std::min(i + 1, last)], pipe.points[i ? i - 1 : 0]));
    side = norm(i ? mad(side, way, -dot(side, way)) : cross({0, 1, 0}, way));
    rings.push_back({pipe.points[i], side, cross(way, side), way});
  }
  auto ring = [&](const Ring& r, double radius, double sign, const V3* normal, Color color) {
    for (int k = 0; k <= sides; k++) {
      double a = 2 * PI * (k % sides) / sides;
      V3 out = add(mul(r.u, std::cos(a)), mul(r.v, std::sin(a)));
      append(s.positions, mad(r.p, out, radius));
      append(s.normals, normal ? *normal : mul(out, sign));
      for (float c : {color.r, color.g, color.b, color.a}) s.colors.push_back(c);
    }
  };
  auto join = [&](unsigned first) {
    const unsigned n = sides;
    for (unsigned k = first; k < first + n; k++) for (unsigned i : {k, k + 1, k + n + 1, k + 1, k + n + 2, k + n + 1}) s.indices.push_back(i);
  };
  for (double sign : {1.0, -1.0})
    for (size_t i = 0; i < last; i += every) {
      if (i / every % length == 0) s.starts.push_back(unsigned(s.indices.size()));
      Color color = pipe.colors[(i / band) % pipe.colors.size()];
      unsigned first = unsigned(s.positions.size() / 3);
      for (size_t k : {i, std::min(i + every, last)}) ring(rings[k], sign > 0 ? pipe.radius + pipe.thick : pipe.radius, sign, nullptr, color);
      join(first);
    }
  for (bool end : {false, true}) {
    unsigned first = unsigned(s.positions.size() / 3);
    s.starts.push_back(unsigned(s.indices.size()));
    const Ring& r = rings[end ? last : 0];
    V3 normal = mul(r.way, end ? 1 : -1);
    for (double radius : {pipe.radius, pipe.radius + pipe.thick}) ring(r, radius, 1, &normal, pipe.colors[0]);
    join(first);
  }
  return s;
}

// ---- OpenGL objects ----

int Renderer::Program::operator[](const char* name) const {
  auto found = at.find(name);
  return found == at.end() ? -1 : found->second;
}

Renderer::Program Renderer::program(File vertex, const char* fragment, size_t size) {
  Program p;
  p.id = glCreateProgram();
  auto attach = [&](GLenum kind, const char* text, size_t length) {
    GLuint shader = glCreateShader(kind);
    GLint n = GLint(length), good = 0;
    glShaderSource(shader, 1, &text, &n);
    glCompileShader(shader);
    glGetShaderiv(shader, GL_COMPILE_STATUS, &good);
    char log[2000] = "";
    if (!good) { glGetShaderInfoLog(shader, sizeof log, nullptr, log); fail(std::string("Shader: ") + log); }
    glAttachShader(p.id, shader);
    glDeleteShader(shader);
  };
  attach(GL_VERTEX_SHADER, reinterpret_cast<const char*>(vertex.data), vertex.size);
  attach(GL_FRAGMENT_SHADER, fragment, size);
  glLinkProgram(p.id);
  GLint good = 0, count = 0;
  glGetProgramiv(p.id, GL_LINK_STATUS, &good);
  char log[2000] = "";
  if (!good) { glGetProgramInfoLog(p.id, sizeof log, nullptr, log); fail(std::string("Shader: ") + log); }
  glGetProgramiv(p.id, GL_ACTIVE_UNIFORMS, &count);
  for (GLint i = 0; i < count; i++) {
    char name[100];
    GLint size1;
    GLenum type;
    glGetActiveUniform(p.id, GLuint(i), sizeof name, nullptr, &size1, &type, name);
    p.at[std::string(name).substr(0, std::string(name).find('['))] = glGetUniformLocation(p.id, name);
  }
  return p;
}

// arrays: by attribute location, null or empty where the mesh lacks one
Renderer::Mesh Renderer::mesh(const std::vector<float>* const arrays[7], const std::vector<unsigned>* indices, unsigned mode, int colorSize, Model* owner) {
  const int sizes[7] = {3, 3, colorSize, 4, 4, 4, 2};
  Mesh m;
  glGenVertexArrays(1, &m.array);
  glBindVertexArray(m.array);
  if (owner) owner->arrays.push_back(m.array);
  auto upload = [&](GLenum target, const void* data, size_t bytes) {
    GLuint buffer;
    glGenBuffers(1, &buffer);
    glBindBuffer(target, buffer);
    glBufferData(target, GLsizeiptr(bytes), data, GL_STATIC_DRAW);
    if (owner) owner->buffers.push_back(buffer);
  };
  for (GLuint i = 0; i < 7; i++) {
    if (!arrays[i] || arrays[i]->empty()) continue;
    upload(GL_ARRAY_BUFFER, arrays[i]->data(), arrays[i]->size() * 4);
    glEnableVertexAttribArray(i);
    glVertexAttribPointer(i, sizes[i], GL_FLOAT, GL_FALSE, 0, nullptr);
  }
  if (indices) upload(GL_ELEMENT_ARRAY_BUFFER, indices->data(), indices->size() * 4);
  glBindVertexArray(0);
  m.mode = mode;
  m.indexed = indices != nullptr;
  m.count = int(indices ? indices->size() : arrays[0]->size() / 3);
  m.flat = !arrays[1] || arrays[1]->empty();
  return m;
}

Renderer::Mesh Renderer::mesh(const Shape& s) {
  const std::vector<float>* arrays[7] = {&s.positions, &s.normals, &s.colors};
  return mesh(arrays, &s.indices, GL_TRIANGLES, 4, nullptr);
}

Renderer::Mesh Renderer::refined(const std::vector<float>* const arrays[7], const std::vector<unsigned>& order, const std::vector<unsigned>& starts, int colorSize, bool dense, Model* owner) {
  Detail d = prepare(arrays, order, colorSize, starts);
  std::vector<unsigned> all = order;
  auto detail = std::make_shared<Refined>();
  if (dense) detail->coarse = coarser(arrays, all);
  Mesh m = mesh(arrays, &all, GL_TRIANGLES, colorSize, owner);
  m.count = int(order.size());
  GLint most = 0;
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &most);
  if (std::max(d.vertices.size(), d.triangles.size()) / 4096 >= size_t(most)) return m;
  send(d.vertices, d.triangles, detail->data);
  if (owner) owner->textures.insert(owner->textures.end(), detail->data, detail->data + 2);
  detail->stride = d.stride;
  detail->chunks = std::move(d.chunks);
  detail->bulge = d.bulge;
  m.detail = detail;
  return m;
}

Renderer::Mesh Renderer::refined(const Shape& s) {
  const std::vector<float>* arrays[7] = {&s.positions, &s.normals, &s.colors};
  return refined(arrays, s.indices, s.starts, 4, false, nullptr);
}

// Numbers for the vertex shader, four in a texel
void Renderer::send(const std::vector<float>& vertices, const std::vector<unsigned>& triangles, unsigned out[2]) {
  glActiveTexture(GL_TEXTURE6);
  glGenTextures(2, out);
  auto fill = [](unsigned id, auto list, GLint format, GLenum order, GLenum type) {
    size_t rows = (list.size() + 4095) / 4096;
    list.resize(rows * 4096);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, format, 1024, GLsizei(rows), 0, order, type, list.data());
    for (GLenum filter : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER}) glTexParameteri(GL_TEXTURE_2D, filter, GL_NEAREST);
  };
  fill(out[0], vertices, GL_RGBA32F, GL_RGBA, GL_FLOAT);
  fill(out[1], triangles, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT);
}

void Renderer::bind(const unsigned data[2]) {
  for (GLenum i = 0; i < 2; i++) {
    glActiveTexture(GL_TEXTURE6 + i);
    glBindTexture(GL_TEXTURE_2D, data[i]);
  }
}

unsigned Renderer::texture(const unsigned char* pixels, int width, int height, unsigned wrapS, unsigned wrapT, bool srgb) {
  GLuint id;
  glGenTextures(1, &id);
  glActiveTexture(GL_TEXTURE2);
  glBindTexture(GL_TEXTURE_2D, id);
  glTexImage2D(GL_TEXTURE_2D, 0, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
  glGenerateMipmap(GL_TEXTURE_2D);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GLint(wrapS));
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GLint(wrapT));
  static const float sharp = [] {  // an extension that every desktop driver has
    GLint count = 0;
    float most = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++)
      if (std::strstr(reinterpret_cast<const char*>(glGetStringi(GL_EXTENSIONS, GLuint(i))), "texture_filter_anisotropic")) glGetFloatv(MAX_ANISOTROPY, &most);
    return std::min(most, 8.0f);
  }();
  if (sharp > 1) glTexParameterf(GL_TEXTURE_2D, ANISOTROPY, sharp);
  return id;
}

Renderer::Renderer(File vertex, File fragment, const Map& map) : paving_(map.paving), light_(map.light) {
  const char* nothing = "#version 330 core\nvoid main() {}\n";
  main_ = program(vertex, reinterpret_cast<const char*>(fragment.data), fragment.size);
  depth_ = program(vertex, nothing, std::strlen(nothing));
  // Constant values for attributes that a mesh lacks: white, and fully on the first matrix.
  glVertexAttrib4f(2, 1, 1, 1, 1);
  glVertexAttrib4f(4, 1, 0, 0, 0);
  glVertexAttrib4f(5, 0, 0, 0, 1);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  const unsigned char pixel[4] = {255, 255, 255, 255};
  white_ = texture(pixel, 1, 1, GL_REPEAT, GL_REPEAT, true);

  send(std::vector<float>(4), std::vector<unsigned>(4), nothing_);
  glGenTextures(1, &matrices_);
  glGenTextures(1, &shadowMap_);
  glBindTexture(GL_TEXTURE_2D, shadowMap_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
  for (GLenum side : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T}) glTexParameteri(GL_TEXTURE_2D, side, GL_CLAMP_TO_EDGE);
  for (GLenum filter : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER}) glTexParameteri(GL_TEXTURE_2D, filter, GL_LINEAR);
  glGenFramebuffers(1, &shadowTarget_);
  glBindFramebuffer(GL_FRAMEBUFFER, shadowTarget_);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowMap_, 0);
  glDrawBuffer(GL_NONE);
  glReadBuffer(GL_NONE);
  if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("The graphics driver cannot draw shadows.");
  glBindFramebuffer(GL_FRAMEBUFFER, 0);

  shapes_["ball"] = refined(sphere(36, 18));
  shapes_["box"] = mesh(cube());
  shapes_["cylinder"] = refined(cylinder(24));
  Shape plane;
  plane.positions = {-1500, 0, -1500, -1500, 0, 1500, 1500, 0, 1500, 1500, 0, -1500};
  plane.indices = {0, 1, 2, 0, 2, 3};
  ground_ = mesh(plane);

  // The things that never move, as two meshes
  Shape flat, round;
  flat.starts.clear();
  round.starts.clear();
  std::map<std::string, Shape> parts = {{"box", cube()}, {"cylinder", cylinder(8)}, {"ball", sphere(24, 12)}, {"leaves", sphere(10, 5)}};
  for (const Object& object : map.objects) {
    const Shape& s = parts.at(object.mesh);
    Shape& all = object.mesh == "box" ? flat : round;
    all.starts.push_back(unsigned(all.indices.size()));
    const double* m = object.matrix.m;
    unsigned first = unsigned(all.positions.size() / 3);
    V3 axes[3] = {{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}};
    for (size_t i = 0; i < s.positions.size(); i += 3) {
      append(all.positions, mpoint(object.matrix, {double(s.positions[i]), double(s.positions[i + 1]), double(s.positions[i + 2])}));
      V3 n;
      for (size_t k = 0; k < 3; k++) n = mad(n, axes[k], double(s.normals[i + k]) / dot(axes[k], axes[k]));
      append(all.normals, norm(n));
      for (float c : {object.color.r, object.color.g, object.color.b, object.color.a}) all.colors.push_back(c);
    }
    for (unsigned i : s.indices) all.indices.push_back(first + i);
  }
  for (const Pipe& pipe : map.tubes) tubes_.push_back(refined(tube(pipe)));
  flatMap_ = mesh(flat);
  roundMap_ = refined(round);
  water_ = mtrs({map.pool.x, map.pool.level, map.pool.z}, {0, 0, 0, 1}, {map.pool.w, 0.001, map.pool.d});
}

// ---- the character ----

void Renderer::setModel(File glb) {
  Model model;
  try {
    read(glb, model);
  } catch (...) {
    release(model);
    throw;
  }
  release(model_);
  model_ = std::move(model);
}

void Renderer::release(Model& model) {
  glDeleteVertexArrays(GLsizei(model.arrays.size()), model.arrays.data());
  glDeleteBuffers(GLsizei(model.buffers.size()), model.buffers.data());
  glDeleteTextures(GLsizei(model.textures.size()), model.textures.data());
  model = {};
}

void Renderer::read(File file, Model& model) {
  Source glb(file);
  const Json& json = glb.json;
  if (const Json* needed = json.find("extensionsRequired"))
    for (const Json& name : needed->array())
      for (const char* packed : {"draco", "meshopt", "basisu", "webp"})
        if (name.string().find(packed) != std::string::npos)
          fail("This file needs " + name.string() + ". Export it again without mesh or texture compression.");
  auto list = [&](const char* key) -> const std::vector<Json>& { static const std::vector<Json> none; const Json* j = json.find(key); return j ? j->array() : none; };
  size_t nodeCount = list("nodes").size();

  int matrix = 0;
  std::vector<int> skinBase;
  for (const Json& in : list("skins")) {
    Skin skin;
    for (const Json& joint : in.at("joints").array()) skin.joints.push_back(joint.index(nodeCount));
    if (const Json* bind = in.find("inverseBindMatrices")) {
      int size = 0;
      skin.inverse = glb.accessor(bind, &size);
      if (size != 16 || skin.inverse.size() < skin.joints.size() * 16) fail("A skin has too few bind matrices.");
    }
    skinBase.push_back(matrix);
    matrix += int(skin.joints.size());
    model.skins.push_back(std::move(skin));
  }

  // Large pictures take a while to unpack: each on a thread of its own
  std::vector<Picture> pictures(list("images").size());
  struct Clean { std::vector<Picture>& all; ~Clean() { for (Picture& p : all) stbi_image_free(p.pixels); } } clean{pictures};
  for (size_t i = 0; i < pictures.size(); i++)
    if (const Json* view = glb.item("bufferViews", list("images")[i].find("bufferView"))) pictures[i].file = glb.view(*view);
  std::vector<std::thread> threads;
  for (Picture& p : pictures)
    if (!p.file.empty()) threads.emplace_back([&p] { int n; p.pixels = stbi_load_from_memory(p.file.data(), int(p.file.size()), &p.width, &p.height, &n, 4); });
  for (std::thread& t : threads) t.join();

  GLint most = 0;
  glGetIntegerv(GL_MAX_TEXTURE_SIZE, &most);
  std::map<std::string, unsigned> textures;
  auto picture = [&](const Json* info, bool srgb) -> unsigned {
    const Json* t = info ? glb.item("textures", info->find("index")) : nullptr;
    const Json* source = t ? t->find("source") : nullptr;
    if (!source) return white_;
    size_t index = size_t(source->index(pictures.size()));
    const Picture& p = pictures[index];
    if (!p.pixels || p.width > most || p.height > most) return white_;  // an external or unknown kind of file
    std::string key = std::to_string(info->at("index").number()) + (srgb ? "s" : "l");
    if (textures.count(key)) return textures[key];
    const Json* sampler = glb.item("samplers", t->find("sampler"));
    auto wrap = [&](const char* side) -> unsigned {
      size_t mode = sampler ? Source::size(*sampler, side, GL_REPEAT) : GL_REPEAT;
      return mode == GL_CLAMP_TO_EDGE || mode == GL_MIRRORED_REPEAT ? unsigned(mode) : GL_REPEAT;
    };
    unsigned id = texture(p.pixels, p.width, p.height, wrap("wrapS"), wrap("wrapT"), srgb);
    model.textures.push_back(id);
    return textures[key] = id;
  };

  struct Material { Look look; std::string uv = "TEXCOORD_0"; };
  Material plain;
  plain.look.texture = plain.look.normal = plain.look.surfaceMap = white_;
  std::vector<Material> materials;
  auto number = [](const Json* j, const char* key, double otherwise) { const Json* v = j ? j->find(key) : nullptr; return v ? v->number() : otherwise; };
  for (const Json& in : list("materials")) {
    Material m = plain;
    const Json *pbr = in.find("pbrMetallicRoughness"), *base = pbr ? pbr->find("baseColorTexture") : nullptr;
    // One set of UVs for all maps, and occlusion only where it shares the roughness map, as is usual.
    double uv = number(base, "texCoord", 0);
    auto usable = [&](const Json* info) { return info && number(info, "texCoord", 0) == uv ? info : nullptr; };
    const Json *surface = pbr ? pbr->find("metallicRoughnessTexture") : nullptr, *normal = usable(in.find("normalTexture")), *occlusion = in.find("occlusionTexture");
    m.uv = "TEXCOORD_" + std::to_string(int(uv));
    m.look.texture = picture(base, true);
    m.look.normal = picture(normal, false);
    m.look.surfaceMap = picture(usable(surface), false);
    if (pbr) factors(pbr->find("baseColorFactor"), m.look.color, 4);
    m.look.surface[0] = surface && occlusion && number(occlusion, "index", -1) == number(surface, "index", -2) ? float(number(occlusion, "strength", 1)) : 0;
    m.look.surface[1] = float(number(pbr, "roughnessFactor", 1));
    m.look.surface[2] = float(number(pbr, "metallicFactor", 1));
    m.look.surface[3] = m.look.normal == white_ ? 0 : float(number(normal, "scale", 1));
    const Json* alpha = in.find("alphaMode");
    m.look.cutoff = !alpha || alpha->string() == "OPAQUE" ? -1 : float(number(&in, "alphaCutoff", 0.5));
    materials.push_back(m);
  }

  std::vector<std::vector<Draw>> meshes;
  for (const Json& in : list("meshes")) {
    meshes.emplace_back();
    for (const Json& primitive : in.at("primitives").array()) {
      const Json& attributes = primitive.at("attributes");
      size_t mode = Source::size(primitive, "mode", GL_TRIANGLES);
      if (mode < 4 || mode > 6 || !attributes.find("POSITION")) continue;
      const Json* index = primitive.find("material");
      const Material& material = index ? materials.at(size_t(index->index(materials.size()))) : plain;
      const std::string names[7] = {"POSITION", "NORMAL", "COLOR_0", "JOINTS_0", "WEIGHTS_0", "TANGENT", material.uv};
      const int expected[7] = {3, 3, 0, 4, 4, 4, 2};
      std::vector<float> data[7];
      const std::vector<float>* arrays[7];
      int colorSize = 4;
      for (int i = 0; i < 7; i++) {
        arrays[i] = &data[i];
        const Json* a = attributes.find(names[i]);
        if (!a) continue;
        int size = 0;
        data[i] = glb.accessor(a, &size);
        if (i == 2) colorSize = size;
        if (expected[i] ? size != expected[i] : size < 3 || size > 4) fail("The " + names[i] + " of a mesh has the wrong type.");
        if (data[i].size() / size_t(size) != data[0].size() / 3) fail("A mesh has attributes of different lengths.");
      }
      std::vector<unsigned> order;
      const Json* indices = primitive.find("indices");
      if (indices) order = glb.indices(indices, data[0].size() / 3);
      Draw draw;
      draw.mesh = indices && !data[1].empty() && mode == GL_TRIANGLES ? refined(arrays, order, {0}, colorSize, true, &model)
                                                                     : mesh(arrays, indices ? &order : nullptr, unsigned(mode), colorSize, &model);
      draw.look = material.look;
      // so that a bad joint cannot read past the skin's matrices
      float highest = data[3].empty() ? 0 : *std::max_element(data[3].begin(), data[3].end());
      draw.base = int(highest);
      meshes.back().push_back(draw);
    }
  }
  for (size_t i = 0; i < nodeCount; i++) {
    const Json& node = list("nodes")[i];
    const Json* index = node.find("mesh");
    if (!index) continue;
    const Json* skin = node.find("skin");
    int base, joints = 1;
    if (skin) {
      size_t k = size_t(skin->index(skinBase.size()));
      base = skinBase[k];
      joints = int(model.skins[k].joints.size());
    } else {
      model.nodes.push_back(int(i));
      base = matrix + int(model.nodes.size()) - 1;
    }
    for (Draw draw : meshes[size_t(index->index(meshes.size()))]) {
      if (skin && draw.base >= joints) fail("A mesh refers to joints that its skin does not have.");
      draw.base = base;
      model.draws.push_back(draw);
    }
  }
  if (model.draws.empty()) fail("This file has no triangle meshes to draw.");
}

// ---- a frame ----

M4 Renderer::shadowMatrix(V3 center) const {
  V3 x = norm(cross({0, 1, 0}, light_)), y = cross(light_, x);
  // Moving in whole texels keeps the shadow edges still while the camera follows.
  double texel = 2 * SHADOW_EXTENT / SHADOW_SIZE;
  auto snap = [&](V3 axis) { return std::floor(dot(axis, center) / texel + 0.5) * texel; };
  V3 origin = add(add(mul(x, snap(x)), mul(y, snap(y))), mul(light_, dot(light_, center)));
  M4 scale;
  scale.m[0] = scale.m[5] = 1 / SHADOW_EXTENT;
  scale.m[10] = -1.0 / 60;
  return mmul(scale, inverse(frame(x, y, light_, origin)));
}

namespace {
void push(std::vector<float>& matrices, const M4& m) { for (double v : m.m) matrices.push_back(float(v)); }

M4 viewMatrix(const Camera& c) {
  const double near = 0.1, far = 1600;
  M4 lens;
  double v[16] = {1 / (c.tan * c.aspect), 0, 0, 0, 0, 1 / c.tan, 0, 0, 0, 0, (near + far) / (near - far), -1, 0, 0, 2 * near * far / (near - far), 0};
  std::copy(v, v + 16, lens.m);
  return mmul(lens, inverse(frame(c.right, c.up, c.back, c.eye)));
}
}  // namespace

void Renderer::pose(const std::vector<Figure>& figures, const M4& toWorld, std::vector<float>& matrices, std::vector<Draw>& draws) {
  sight_.places.clear();
  for (const Figure& figure : figures) {
    int first = int(matrices.size() / 16);  // then in the order of the bases handed out in read()
    for (const Skin& skin : model_.skins)
      for (size_t i = 0; i < skin.joints.size(); i++) {
        M4 m = mmul(toWorld, figure.nodes[size_t(skin.joints[i])]);
        if (!skin.inverse.empty()) {
          M4 bind;
          for (size_t k = 0; k < 16; k++) bind.m[k] = double(skin.inverse[i * 16 + k]);
          m = mmul(m, bind);
        }
        push(matrices, m);
      }
    for (int node : model_.nodes) push(matrices, mmul(toWorld, figure.nodes[size_t(node)]));
    // about where it is: the joints, without how far they are from the skin
    std::vector<V3> places;
    auto place = [&](int node) { places.push_back(mpoint(toWorld, mpoint(figure.nodes[size_t(node)], {0, 0, 0}))); };
    for (const Skin& skin : model_.skins) for (int node : skin.joints) place(node);
    for (int node : model_.nodes) place(node);
    sight_.places.push_back(std::move(places));
    const float tint[3] = {figure.tint.r, figure.tint.g, figure.tint.b};
    for (Draw d : model_.draws) {
      d.base += first;
      d.figure = int(sight_.places.size()) - 1;
      for (int i = 0; i < 3; i++) d.look.color[i] *= tint[i];
      draws.push_back(d);
    }
  }
}

void Renderer::shade(const Camera& camera, std::vector<float>& matrices, const std::vector<Draw>& draws, double pixels) {
  int rows = int((matrices.size() / 16 + 63) / 64);
  matrices.resize(size_t(rows) * 1024);
  sight_.eye = camera.eye;
  sight_.pixels = pixels;
  sight_.matrices = matrices;
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, matrices_);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 256, rows, 0, GL_RGBA, GL_FLOAT, matrices.data());
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  glEnable(GL_DEPTH_TEST);
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);
  glDisable(GL_CULL_FACE);
  glDisable(GL_SCISSOR_TEST);
  M4 shadow = shadowMatrix(camera.target);
  glBindFramebuffer(GL_FRAMEBUFFER, shadowTarget_);
  glViewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
  glClear(GL_DEPTH_BUFFER_BIT);
  glEnable(GL_POLYGON_OFFSET_FILL);
  glPolygonOffset(2, 4);
  draw(depth_, shadow, draws, true);
  glDisable(GL_POLYGON_OFFSET_FILL);

  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, shadowMap_);
  glUseProgram(main_.id);
  const char* samplers[5] = {"uShadowMap", "uTexture", "uNormalMap", "uSurfaceMap", "uBehind"};
  for (int i = 0; i < 5; i++) glUniform1i(main_[samplers[i]], i + 1);
  sendMatrix(main_["uShadow"], shadow);
  glUniform3f(main_["uEye"], float(camera.eye.x), float(camera.eye.y), float(camera.eye.z));
  glUniform3f(main_["uLight"], float(light_.x), float(light_.y), float(light_.z));
}

unsigned Renderer::portrait(const Figure& figure, const M4& toWorld, V3 top, V3 bottom, double yaw, int size) {
  Camera camera = Camera::look(lerp(bottom, top, 0.52), yaw + 0.35, 0.06, 0.62 * len(sub(top, bottom)) / std::tan(FOV / 2), 1e9, 1, 1);
  std::vector<float> matrices;
  std::vector<Draw> draws;
  pose({figure}, toWorld, matrices, draws);
  shade(camera, matrices, draws, size / 2.0 / camera.tan);

  GLuint picture, target, depth;
  glActiveTexture(GL_TEXTURE8);  // one that nothing else uses
  glGenTextures(1, &picture);
  glBindTexture(GL_TEXTURE_2D, picture);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  glGenRenderbuffers(1, &depth);
  glBindRenderbuffer(GL_RENDERBUFFER, depth);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, size, size);
  glGenFramebuffers(1, &target);
  glBindFramebuffer(GL_FRAMEBUFFER, target);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, picture, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
  glViewport(0, 0, size, size);
  glClearColor(0.62f, 0.68f, 0.74f, 1);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  draw(main_, viewMatrix(camera), draws);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glDeleteFramebuffers(1, &target);
  glDeleteRenderbuffers(1, &depth);
  glActiveTexture(GL_TEXTURE8);
  glBindTexture(GL_TEXTURE_2D, picture);
  glGenerateMipmap(GL_TEXTURE_2D);
  return picture;
}

void Renderer::render(const Camera& camera, const std::vector<Figure>& figures, const M4& toWorld, const std::vector<Object>& objects,
                      const std::vector<float>& bodies, int width, int height) {
  std::vector<float> data;
  std::vector<Draw> draws;
  pose(figures, toWorld, data, draws);
  auto put = [&](const M4& m) { push(data, m); return int(data.size() / 16) - 1; };
  auto simple = [&](const Mesh& mesh, const M4& matrix, Color color) {
    Draw d;
    d.mesh = mesh;
    d.look.texture = d.look.normal = d.look.surfaceMap = white_;
    d.look.color[0] = color.r; d.look.color[1] = color.g; d.look.color[2] = color.b; d.look.color[3] = color.a;
    d.base = put(matrix);
    return d;
  };
  for (const Object& object : objects) draws.push_back(simple(shapes_.at(object.mesh), object.matrix, object.color));
  for (const Mesh& part : {flatMap_, roundMap_}) draws.push_back(simple(part, {}, {}));
  std::vector<Draw> rest = {simple(ground_, {}, {}), simple(shapes_.at("box"), mtrs(camera.eye, {0, 0, 0, 1}, {900, 900, 900}), {})};
  rest[0].ground = true;
  rest[1].sky = true;
  Draw water = simple(shapes_.at("box"), water_, {0.05f, 0.32f, 0.42f, 0.62f});
  water.look.surface[1] = 0.34f;

  shade(camera, data, draws, height / 2.0 / camera.tan);
  begin(width, height);
  glUniform3f(main_["uPaving"], float(paving_.x), float(paving_.y), float(paving_.z));
  glUniform4fv(main_["uBodies"], GLsizei(bodies.size() / 4), bodies.data());
  M4 view = viewMatrix(camera);
  draws.insert(draws.end(), rest.begin(), rest.end());
  draw(main_, view, draws);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glDepthMask(GL_FALSE);
  draw(main_, view, {water});
  glDepthMask(GL_TRUE);
  glDisable(GL_BLEND);
  // the glass last, as it shows a blurred picture of everything else
  flatten();
  glActiveTexture(GL_TEXTURE5);
  glBindTexture(GL_TEXTURE_2D, picture_);
  glGenerateMipmap(GL_TEXTURE_2D);
  glBindFramebuffer(GL_FRAMEBUFFER, smooth_);
  glUniform3f(main_["uScreen"], 1 / float(width), 1 / float(height), float(height / 2 / camera.tan));
  std::vector<Draw> glass;
  for (const Mesh& tube : tubes_) {
    Draw d = rest[0];
    d.mesh = tube;
    d.ground = false;
    d.glass = true;
    glass.push_back(d);
  }
  draw(main_, view, glass);
  flatten();
  glBindFramebuffer(GL_READ_FRAMEBUFFER, flat_);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
  glBlitFramebuffer(0, 0, width, height, 0, 0, width, height, GL_COLOR_BUFFER_BIT, GL_NEAREST);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// Its buffers follow the size of the window
void Renderer::begin(int width, int height) {
  if (width != width_ || height != height_) {
    width_ = width;
    height_ = height;
    if (!smooth_) {
      glGenFramebuffers(1, &smooth_);
      glGenFramebuffers(1, &flat_);
      glGenRenderbuffers(1, &smoothColor_);
      glGenRenderbuffers(1, &smoothDepth_);
      glGenTextures(1, &picture_);
    }
    GLint samples = 0;
    glGetIntegerv(GL_MAX_SAMPLES, &samples);
    samples = std::min(samples, 4);
    glBindFramebuffer(GL_FRAMEBUFFER, smooth_);
    glBindRenderbuffer(GL_RENDERBUFFER, smoothColor_);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_RGBA8, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, smoothColor_);
    glBindRenderbuffer(GL_RENDERBUFFER, smoothDepth_);
    glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, GL_DEPTH_COMPONENT24, width, height);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, smoothDepth_);
    glActiveTexture(GL_TEXTURE5);
    glBindTexture(GL_TEXTURE_2D, picture_);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    for (GLenum side : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T}) glTexParameteri(GL_TEXTURE_2D, side, GL_CLAMP_TO_EDGE);
    glBindFramebuffer(GL_FRAMEBUFFER, flat_);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, picture_, 0);
  }
  glBindFramebuffer(GL_FRAMEBUFFER, smooth_);
  glViewport(0, 0, width, height);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
}

void Renderer::flatten() {
  glBindFramebuffer(GL_READ_FRAMEBUFFER, smooth_);
  glBindFramebuffer(GL_DRAW_FRAMEBUFFER, flat_);
  glBlitFramebuffer(0, 0, width_, height_, 0, 0, width_, height_, GL_COLOR_BUFFER_BIT, GL_NEAREST);
}

// What to draw of a mesh, for the distance that it is seen from
std::vector<Piece> Renderer::choose(const Draw& d, const Planes& planes, bool shadow) const {
  if (!d.mesh.detail) return {{1, 0, d.mesh.count}};
  const Refined& detail = *d.mesh.detail;
  const float* m = sight_.matrices.data() + d.base * 16;
  if (d.figure < 0) return pieces(detail.chunks, m, sight_.eye, sight_.pixels, planes);  // the same shape as in the picture, or it would shade itself
  double far = 1e300;
  bool seen = shadow;
  for (V3 p : sight_.places[size_t(d.figure)]) {
    far = std::min(far, len(sub(p, sight_.eye)));
    seen = seen || inView(planes, p, 0.5);
  }
  if (!seen) return {};
  return {figurePiece(d.mesh.count, detail.coarse, detail.bulge, std::max(far - 0.3, 0.2), sight_.pixels, len({double(m[0]), double(m[1]), double(m[2])}), shadow)};
}

void Renderer::draw(const Program& program, const M4& view, const std::vector<Draw>& draws, bool shadow) {
  Planes planes = sides(view);
  glUseProgram(program.id);
  glUniform1i(program["uMatrices"], 0);
  glUniform1i(program["uVertices"], 6);
  glUniform1i(program["uTriangles"], 7);
  glUniform3f(program["uEye"], float(sight_.eye.x), float(sight_.eye.y), float(sight_.eye.z));
  glUniform1f(program["uDetail"], float(sight_.pixels / TOLERANCE));
  bind(nothing_);
  sendMatrix(program["uViewProj"], view);
  bool colored = program["uColor"] >= 0;
  for (const Draw& d : draws) {
    glUniform1i(program["uBase"], d.base);
    if (colored) {
      glUniform4fv(program["uColor"], 1, d.look.color);
      glUniform1f(program["uCutoff"], d.look.cutoff);
      glUniform1i(program["uFlat"], d.mesh.flat);
      glUniform1i(program["uGround"], d.ground);
      glUniform1i(program["uSky"], d.sky);
      glUniform1i(program["uGlass"], d.glass);
      glUniform4fv(program["uSurface"], 1, d.look.surface);
      const unsigned maps[3] = {d.look.texture, d.look.normal, d.look.surfaceMap};
      for (GLenum i = 0; i < 3; i++) {
        glActiveTexture(GL_TEXTURE2 + i);
        glBindTexture(GL_TEXTURE_2D, maps[i]);
      }
    }
    bool bound = false;
    for (const Piece& piece : choose(d, planes, shadow)) {
      glUniform1i(program["uLevel"], piece.level);
      if (piece.level > 1) {  // the same patch for each triangle
        if (!bound) bind(d.mesh.detail->data);
        bound = true;
        glUniform1i(program["uStride"], d.mesh.detail->stride);
        glUniform1i(program["uFirst"], piece.first / 3);
        Mesh& grid = patches_[piece.level];
        if (!grid.array) {
          Shape s;
          patch(piece.level, s.positions, s.indices);
          grid = mesh(s);
        }
        glBindVertexArray(grid.array);
        glDrawElementsInstanced(GL_TRIANGLES, grid.count, GL_UNSIGNED_INT, nullptr, piece.count / 3);
        continue;
      }
      glBindVertexArray(d.mesh.array);
      if (d.mesh.indexed) glDrawElements(d.mesh.mode, piece.count, GL_UNSIGNED_INT, reinterpret_cast<const void*>(size_t(piece.first) * 4));
      else glDrawArrays(d.mesh.mode, piece.first, piece.count);
    }
  }
  glBindVertexArray(0);
}

}  // namespace demo
