// The web demo's renderer in OpenGL 3.3, with the same shaders: see examples/web/renderer.js.
#pragma once
#include <cmath>
#include <map>
#include <memory>
#include "detail.hpp"
#include "player.hpp"

namespace demo {

struct Camera {
  V3 eye, target, right, up, back;
  double aspect = 1, tan = 1;
  static Camera look(V3 target, double yaw, double pitch, double distance, double room, double width, double height);
  V3 ray(double x, double y, double width, double height) const;  // through a point of the window
};

struct File { const unsigned char* data; size_t size; };

// A character: its node matrices, in the model's own units and axes, and its colour
struct Figure { std::vector<M4> nodes; Color tint; };

class Renderer {
 public:
  Renderer(File vertex, File fragment, const Map& map);  // needs a current OpenGL context; throws

  // Replaces the character. If this throws, the previous one stays.
  void setModel(File glb);
  // `toWorld` takes the nodes to metres with Y up; `bodies` are the position and radius of each bone of one of the figures
  void render(const Camera& camera, const std::vector<Figure>& figures, const M4& toWorld, const std::vector<Object>& objects,
              const std::vector<float>& bodies, int width, int height);
  // Head and shoulders of a figure as a new texture for the caller to delete. top and bottom: points on the body to
  // fit in, yaw: where it looks
  unsigned portrait(const Figure& figure, const M4& toWorld, V3 top, V3 bottom, double yaw, int size);

 private:
  struct Refined { unsigned data[2] = {0, 0}; int stride = 3; std::vector<Chunk> chunks; std::vector<Coarse> coarse; double bulge = 0; };
  struct Mesh { unsigned array = 0, mode = 4; int count = 0; bool indexed = false, flat = false; std::shared_ptr<const Refined> detail; };
  struct Look { unsigned texture = 0, normal = 0, surfaceMap = 0; float color[4] = {1, 1, 1, 1}, surface[4] = {0, 0.55f, 0, 0}, cutoff = -1; };
  struct Draw { Mesh mesh; Look look; int base = 0, figure = -1; bool ground = false, sky = false, glass = false; };
  struct Skin { std::vector<int> joints; std::vector<float> inverse; };
  struct Model { std::vector<Draw> draws; std::vector<Skin> skins; std::vector<int> nodes; std::vector<unsigned> arrays, buffers, textures; };
  struct Program { unsigned id = 0; std::map<std::string, int> at; int operator[](const char* name) const; };
  struct Shape { std::vector<float> positions, normals, colors; std::vector<unsigned> indices, starts = {0}; };
  // Where the picture is seen from, and the joints of each figure
  struct Sight { V3 eye; double pixels = 1; std::vector<float> matrices; std::vector<std::vector<V3>> places; };

  Program main_, depth_;
  unsigned white_ = 0, matrices_ = 0, shadowMap_ = 0, shadowTarget_ = 0;
  unsigned smooth_ = 0, smoothColor_ = 0, smoothDepth_ = 0, flat_ = 0, picture_ = 0;  // see begin()
  int width_ = 0, height_ = 0;
  std::map<std::string, Mesh> shapes_;
  Mesh ground_, flatMap_, roundMap_;
  std::map<int, Mesh> patches_;  // by level, made when first used
  unsigned nothing_[2] = {0, 0};
  Sight sight_;
  std::vector<Mesh> tubes_;
  Model model_;
  M4 water_;
  V3 paving_, light_;

  static Shape cube(), cylinder(int sides), sphere(int columns, int rows), tube(const Pipe& pipe);
  static Program program(File vertex, const char* fragment, size_t size);
  Mesh mesh(const std::vector<float>* const arrays[7], const std::vector<unsigned>* indices, unsigned mode, int colorSize, Model* owner);
  Mesh mesh(const Shape& shape);
  // A mesh of triangles whose level of detail follows the distance. dense: also with fewer triangles
  Mesh refined(const std::vector<float>* const arrays[7], const std::vector<unsigned>& order, const std::vector<unsigned>& starts, int colorSize, bool dense, Model* owner);
  Mesh refined(const Shape& shape);
  static void send(const std::vector<float>& vertices, const std::vector<unsigned>& triangles, unsigned out[2]);
  static void bind(const unsigned data[2]);
  std::vector<Piece> choose(const Draw& draw, const Planes& planes, bool shadow) const;
  unsigned texture(const unsigned char* pixels, int width, int height, unsigned wrapS, unsigned wrapT, bool srgb);
  void read(File glb, Model& model);
  void release(Model& model);
  // The matrices and draws of the characters
  void pose(const std::vector<Figure>& figures, const M4& toWorld, std::vector<float>& matrices, std::vector<Draw>& draws);
  // Uploads the matrices, draws the shadow map and gets the main program ready
  void shade(const Camera& camera, std::vector<float>& matrices, const std::vector<Draw>& draws, double pixels);
  void draw(const Program& program, const M4& view, const std::vector<Draw>& draws, bool shadow = false);
  M4 shadowMatrix(V3 center) const;
  void begin(int width, int height);  // a picture with smooth edges
  void flatten();                     // copies it to one that the glass can look at, or that can go to the window
};

}  // namespace demo
