#include "brain.hpp"
#include <algorithm>
#include <cmath>
#include "imgui.h"

namespace demo {
namespace {

struct Group { const char* name; int count; };
// What the inputs and outputs are, in the order of Ragdoll::observe() and Ragdoll::act()
const Group SEES[] = {{"Tilt, height, slope", 7}, {"Speed, spin, chest", 9}, {"Feet", 14}, {"Hands", 8}, {"Joint angles", 29}, {"Joint speeds", 29},
                      {"Last decision", 32}, {"Strength, hits, build", 10}};
const Group DECIDES[] = {{"Torso", 6}, {"Head", 3}, {"Left arm", 4}, {"Right arm", 4}, {"Left leg", 6}, {"Right leg", 6}, {"Muscle tone", 3}};
constexpr float WIDTH = 452, HEIGHT = 190, TOP = 20, CELL = 5;
constexpr double PERIOD = 1.0 / 15;  // seconds between looks

double act(double x) { return x <= -3 ? -1 : x >= 3 ? 1 : x * (27 + x * x) / (27 + 9 * x * x); }
float groupTop(int row) { return TOP + 10 + float(row) * 23; }

std::vector<std::vector<std::array<float, 2>>> places(const std::vector<int>& sizes) {
  std::vector<std::vector<std::array<float, 2>>> at(sizes.size());
  float y = TOP;
  for (const Group& g : SEES) {
    for (int i = 0; i < g.count; i++) at[0].push_back({106 + float(i % 16) * CELL, y + float(i / 16) * CELL});
    y += float((g.count + 15) / 16) * CELL + 8;
  }
  int hidden = int(sizes.size()) - 2;
  for (int l = 0; l < hidden; l++)
    for (int i = 0; i < sizes[size_t(l) + 1]; i++)
      at[size_t(l) + 1].push_back({216 + float(l) * 90 / float(std::max(hidden - 1, 1)) + float(i / 32) * CELL, TOP + float(i % 32) * CELL});
  int row = 0;
  for (const Group& g : DECIDES) {
    for (int i = 0; i < g.count; i++) at.back().push_back({348 + float(i) * 6, groupTop(row)});
    row++;
  }
  return at;
}

}  // namespace

Trace trace(const Net& net, const double* input, size_t edges) {
  Trace out;
  std::vector<double> x;
  for (size_t i = 0; i < size_t(net.sizes[0]); i++) x.push_back(clamp((input[i] - double(net.mean[i])) * double(net.invStd[i]), -5, 5));
  out.layers.push_back(x);
  const float* w = net.weights.data();
  for (size_t l = 1; l < net.sizes.size(); l++) {
    int n = net.sizes[l - 1], m = net.sizes[l];
    std::vector<double> y;
    std::vector<Trace::Edge> best;
    for (int o = 0; o < m; o++) {
      double sum = double(w[n * m + o]);
      for (int i = 0; i < n; i++) {
        double part = double(w[o * n + i]) * x[size_t(i)], size = std::fabs(part);
        sum += part;
        if (best.size() == edges && size <= std::fabs(best.back().part)) continue;
        auto place = std::find_if(best.begin(), best.end(), [&](const Trace::Edge& e) { return std::fabs(e.part) < size; });
        best.insert(place, {i, o, part});
        if (best.size() > edges) best.pop_back();
      }
      y.push_back(l + 1 < net.sizes.size() ? act(sum) : clamp(sum, -1, 1));
    }
    out.layers.push_back(y);
    out.strongest.push_back(best);
    x = y;
    w += (n + 1) * m;
  }
  return out;
}

void Brain::draw(const Player& player, double elapsed, float bottom) {
  const char* modes[] = {"balance", "fall", "none, it rests", "get up"};
  const char* names[] = {"balance", "fall", "", "rise"};
  int mode = int(player.mode);
  const Net* net = player.model && player.mode != Mode::Down ? player.model->find(names[mode]) : nullptr;
  age_ += elapsed;
  if (net && (age_ >= PERIOD || at_.empty())) {
    age_ = 0;
    double obs[NUM_OBS];
    player.observe(obs);
    shown_ = trace(*net, obs);
    if (at_.empty()) at_ = places(net->sizes);
  }

  const float unit = ImGui::GetFontSize(), scale = unit / 14;
  ImGui::SetNextWindowPos({unit * 0.8f, bottom - unit * 0.8f}, ImGuiCond_Always, {0, 1});
  // the part after ### keeps it the same window while the title changes
  std::string title = std::string("Network: ") + (player.walking() ? "balance, with planned footsteps" : modes[mode]) + "###network";
  if (ImGui::Begin(title.c_str(), nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoNav | ImGuiWindowFlags_NoFocusOnAppearing) && !at_.empty()) {
    ImVec2 o = ImGui::GetCursorScreenPos();
    ImDrawList* list = ImGui::GetWindowDrawList();
    ImGui::Dummy({(WIDTH + 26) * scale, HEIGHT * scale});
    o.x += 26 * scale;  // the font is wider than the browser's
    const double strength = net ? 1 : 0.25;
    auto point = [&](float x, float y) { return ImVec2(o.x + x * scale, o.y + y * scale); };
    auto ink = [&](double value, double alpha) { return value > 0 ? IM_COL32(184, 71, 11, int(255 * alpha)) : IM_COL32(31, 111, 176, int(255 * alpha)); };
    auto cell = [&](float x, float y, float w, float h, ImU32 color) { list->AddRectFilled(point(x, y), point(x + w, y + h), color); };
    const ImU32 muted = IM_COL32(93, 98, 102, 255), empty = IM_COL32(212, 214, 215, int(255 * strength));
    const float small = 11 * scale;
    auto text = [&](const char* s, float x, float y, bool right = false) {
      ImVec2 p = point(x, y);
      if (right) p.x -= ImGui::GetFont()->CalcTextSizeA(small, 1e9f, 0, s).x;
      list->AddText(ImGui::GetFont(), small, p, muted, s);
    };
    text("Sees", 106, 3);
    text("Thinks", 216, 3);
    text("Decides", 348, 3);
    float y = TOP;
    for (const Group& g : SEES) {
      text(g.name, 101, y - 3, true);
      y += float((g.count + 15) / 16) * CELL + 8;
    }
    int row = 0;
    for (const Group& g : DECIDES) text(g.name, 386, groupTop(row++) - 5);

    for (size_t l = 0; l < shown_.strongest.size(); l++) {
      const auto& edges = shown_.strongest[l];
      double most = edges.empty() || edges[0].part == 0 ? 1 : std::fabs(edges[0].part);
      bool last = l + 1 == shown_.strongest.size();
      for (const Trace::Edge& e : edges) {
        auto a = at_[l][size_t(e.from)], b = at_[l + 1][size_t(e.to)];
        ImVec2 from = point(a[0] + CELL / 2, a[1] + 2), to = last ? point(b[0], b[1]) : point(b[0] + CELL / 2, b[1] + 2);
        float bend = (to.x - from.x) / 2;
        list->AddBezierCubic(from, {from.x + bend, from.y}, {to.x - bend, to.y}, to, ink(e.part, strength * (0.12 + 0.55 * std::fabs(e.part) / most)), scale);
      }
    }
    for (size_t l = 0; l < shown_.layers.size(); l++) {
      bool last = l + 1 == shown_.layers.size();
      for (size_t i = 0; i < shown_.layers[l].size(); i++) {
        double v = shown_.layers[l][i];
        auto [x, top] = at_[l][i];
        if (last) {  // bars up and down
          cell(x, top - 0.5f, 5, 1, empty);
          float end = top - float(v) * 10;
          cell(x, std::min(top, end), 5, std::fabs(end - top), ink(v, strength));
          continue;
        }
        cell(x, top, CELL - 1, CELL - 1, empty);
        cell(x, top, CELL - 1, CELL - 1, ink(v, strength * std::min(std::fabs(v) / (l ? 1 : 2.5), 1.0)));
      }
    }
  }
  height = ImGui::GetWindowHeight();
  ImGui::End();
}

}  // namespace demo
