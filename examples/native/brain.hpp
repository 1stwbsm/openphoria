// A drawing of the network that is in control: what it sees, what its layers make of it, and what it decides.
// A port of examples/web/brain.js.
#pragma once
#include <array>
#include <string>
#include <vector>
#include "player.hpp"

namespace demo {

struct Trace {
  struct Edge { int from, to; double part; };
  std::vector<std::vector<double>> layers;     // every layer of the network, the last one from -1 to 1
  std::vector<std::vector<Edge>> strongest;    // the strongest contributions between each two, strongest first
};
Trace trace(const Net& net, const double* input, size_t edges = 26);

class Brain {
 public:
  float height = 0;  // of the window, pixels
  void draw(const Player& player, double elapsed, float bottom);  // as a window whose lower left corner is that far down

 private:
  double age_ = 1e9;
  Trace shown_;
  std::vector<std::vector<std::array<float, 2>>> at_;  // where the cells are
};

}  // namespace demo
