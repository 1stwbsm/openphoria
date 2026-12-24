// The openphoria demo as one native program with everything it needs inside. Options, mostly for tests:
//   --at <place>       start there: slide, bricks, stairs, giant, spiral, drop or pool
//   --t <seconds>      simulate that long before the first frame
//   --walk <x>,<z>     walk that way, in m/s, during that time
//   --use              then press the button that is in reach
//   --spawn <count>    that many more ragdolls
//   --shot <file.ppm>  save the first frame and quit
//   <file.glb>         play as this character
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <optional>
#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "brain.hpp"
#include "renderer.hpp"
#include <glad/gl.h>
#include <GLFW/glfw3.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#undef near
#elif defined(__linux__)
#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>
#endif

#define EMBEDDED(name) extern "C" const unsigned char name[], name##_end[]
EMBEDDED(demo_model);
EMBEDDED(demo_character);
EMBEDDED(demo_rigmap);
EMBEDDED(demo_map);
EMBEDDED(demo_vertex);
EMBEDDED(demo_fragment);
#define FILE_OF(name) File{name, size_t(name##_end - name)}

namespace demo {
namespace {

constexpr double TICK = 1.0 / 60, WALK = 1.4, RUN = 2.4, CLICK_PIXELS = 6;
constexpr double FLY = 8, HURRY = 5;  // m/s for the free camera, and how much faster with Shift
constexpr int PORTRAIT = 256;  // pixels
const Color ORANGE{0.80f, 0.21f, 0.035f, 1}, CHARCOAL{0.055f, 0.06f, 0.066f, 1};


class Demo {
 public:
  explicit Demo(GLFWwindow* window)
      : window_(window), map_(Map::parse(reinterpret_cast<const char*>(demo_map), size_t(demo_map_end - demo_map))),
        renderer_(FILE_OF(demo_vertex), FILE_OF(demo_fragment), map_),
        rigmap_(RigMap::parse(reinterpret_cast<const char*>(demo_rigmap), size_t(demo_rigmap_end - demo_rigmap))),
        model_(std::make_shared<const Model>(Model::parse(demo_model, size_t(demo_model_end - demo_model)))) {
    places_ = map_.places;
    places_.push_back(START);
    setCharacter(FILE_OF(demo_character));
  }

  void loadFile(const std::string& path) {
    try {
      std::ifstream in(path, std::ios::binary);
      std::vector<unsigned char> bytes{std::istreambuf_iterator<char>(in), {}};
      if (bytes.empty()) throw std::runtime_error("The file could not be read.");
      setCharacter({bytes.data(), bytes.size()});
      message_.clear();
    } catch (const std::exception& error) {
      message_ = path + ":\n" + error.what();
    }
  }

  bool teleport(const std::string& id) {
    for (const Place& place : places_)
      if (place.id == id) { teleport(place); return true; }
    return false;
  }

  void simulate(double seconds, double walkX, double walkZ) {
    player_->commandX = walkX;
    player_->commandZ = walkZ;
    for (int i = 0; i < int(seconds / TICK + 0.5); i++) crew_->step(TICK);
    player_->commandX = player_->commandZ = 0;
  }

  void use() {
    const Button* button = map_.buttonNear(player_->pivot(PELVIS));
    if (!button) return;
    release();
    if (button->act == "go") teleport(button->place);
    else crew_->press(*button, *player_);
  }

  void spawn() {
    release();
    if (Player* player = crew_->spawn(*player_)) takePortrait(*player);
  }

  void frame(double elapsed) {
    double real = std::min(elapsed, 0.1), dt = paused_ ? 0 : real * (slow_ ? 0.25 : 1);
    int width, height;
    glfwGetWindowSize(window_, &width, &height);
    width_ = std::max(width, 1);
    height_ = std::max(height, 1);
    keyboard(real);
    mouse();
    if (dt > 0) {
      auto start = std::chrono::steady_clock::now();
      crew_->step(dt, rescue_, gesture_ == Gesture::Grab ? press_.player : nullptr);
      stepSeconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      ticks_ += dt / TICK;
    }
    enterGate();
    if (markAge_ >= 0 && (markAge_ += real) >= 0.35) markAge_ = -1;
    for (auto& player : crew_->list) {
      if (player->landed) { mark_ = player->mark; markAge_ = 0; }
      player->landed = false;
    }
    follow(1 - std::exp(-(4 + 2 * len(player_->world.vel(player_->body(PELVIS)))) * real));
    draw();
    panel(elapsed);
    brain_.draw(*player_, elapsed, float(height_));
  }

  void settle() { follow(1); }

 private:
  enum class Gesture { None, Orbit, Press, Grab };

  GLFWwindow* window_;
  Map map_;
  Renderer renderer_;
  RigMap rigmap_;
  std::shared_ptr<const Model> model_;
  std::vector<Place> places_;       // with the start
  std::unique_ptr<Crew> crew_;
  Player* player_ = nullptr;        // the one that the camera follows and the controls are for
  unsigned portraits_[Crew::MOST + 1] = {};  // by id
  Brain brain_;
  size_t carded_ = 1;
  std::string message_;
  int width_ = 1, height_ = 1;

  V3 target_{0, 1.6, 0};
  double yaw_ = 0.5, pitch_ = 0.16, distance_ = 5.6, lift_ = 0, room_ = 60;  // lift, room: to see past obstacles
  bool paused_ = false, slow_ = false, rescue_ = true;
  bool free_ = false;               // whether the camera is detached from the ragdoll
  V3 eye_;                          // and where it is then
  double haste_ = 1;                // how fast it flies, from the wheel
  float impulse_ = 90;
  double markAge_ = -1;
  V3 mark_;
  Gesture gesture_ = Gesture::None;
  Crew::Pick press_;
  bool click_ = false;  // whether the pressed button may still become one
  double pressX_ = 0, pressY_ = 0, lastX_ = 0, lastY_ = 0, depth_ = 0;
  int frames_ = 0;
  double seconds_ = 0, stepSeconds_ = 0, ticks_ = 0;
  std::string status_ = "loading";

  // Swaps the character once every step that can fail has worked.
  void setCharacter(File file) {
    Rig rig = Rig::fromGlb(Glb::parse(file.data, file.size), rigmap_);
    renderer_.setModel(file);
    release();
    size_t count = crew_ ? crew_->list.size() : 1;  // as many as before, all at the start
    crew_ = std::make_unique<Crew>(std::move(rig), model_, map_);
    while (crew_->list.size() < count) crew_->spawn(*crew_->list[0]);
    crew_->reset();
    for (auto& player : crew_->list) takePortrait(*player);
    select(*crew_->list[0]);
  }

  // Right after it was put somewhere, while it still has its reference pose
  void takePortrait(Player& player) {
    unsigned& picture = portraits_[player.id];
    if (picture) glDeleteTextures(1, &picture);
    V3 bottom = player.pivot(CHEST), neck = player.pivot(HEAD), up = sub(player.head(), neck);
    picture = renderer_.portrait(figure(player), player.rig.fromModel, mad(player.head(), up, 1.15), bottom, player.heading(), PORTRAIT);
  }

  static Figure figure(const Player& player) {
    Figure f{std::vector<M4>(player.rig.bodyOf.size()), player.tint};
    player.nodes(f.nodes.data());
    return f;
  }

  // Follows and controls another one
  void select(Player& player) {
    release();
    if (player_) player_->commandX = player_->commandZ = 0;
    player_ = &player;
    setFree(false);
  }

  void remove(Player& player) {
    release();
    bool followed = &player == player_;
    if (crew_->list.size() < 2) return;
    if (followed) player_ = nullptr;
    crew_->remove(player);
    if (followed) select(*crew_->list[0]);
  }

  void reset() {
    release();
    crew_->reset();
    markAge_ = -1;
  }

  // To the top of a tower or slide; what happens there is up to the user
  void teleport(const Place& place) {
    release();
    crew_->place(*player_, place);
    markAge_ = -1;
    if (free_) return;
    yaw_ = place.yaw + PI;
    pitch_ = 0.3;
    lift_ = 0;
    distance_ = std::max(distance_, 5.6);
    follow(1);
  }

  void enterGate() {
    if (player_->mode != Mode::Balance) return;
    V3 p = player_->pivot(PELVIS);
    for (const Place& place : map_.places)
      if (p.y < 2 && std::fabs(p.x - place.gateX) < 0.8 && std::fabs(p.z - place.gateZ) < 0.35) { teleport(place); return; }
  }

  // ---- actions ----

  Camera camera() const {
    if (!free_) return Camera::look(target_, yaw_, pitch_ + lift_, distance_, room_, width_, height_);
    Camera c = Camera::look(eye_, yaw_, pitch_, 0, 0, width_, height_);
    c.target = player_->head();  // the shadows stay with the ragdoll
    return c;
  }

  // Lets go of the ragdoll, from where the camera is, or goes back to it
  void setFree(bool value) {
    if (value && !free_) {
      eye_ = camera().eye;
      pitch_ += lift_;
    } else if (!value && free_) {
      pitch_ = clamp(pitch_, -0.05, 1.5);
    }
    free_ = value;
    lift_ = 0;
    follow(1);
  }

  void shove(Player& player, int bone, V3 point, V3 direction) {
    player.push(bone, point, mul(direction, double(impulse_)));
    mark_ = point;
    markAge_ = 0;
  }

  void shoveChest() {
    V3 back = camera().back;
    shove(*player_, CHEST, player_->pivot(CHEST), norm({-back.x, 0, -back.z}));
  }

  void throwBall() {
    Camera c = camera();
    if (free_) { crew_->throwBall(mad(c.eye, c.back, -0.5), mul(c.back, -24), 0.11, 3); return; }  // where one looks
    V3 from = mad(c.eye, c.up, -0.35), way = sub(lerp(player_->pivot(PELVIS), player_->pivot(CHEST), 0.7), from);
    double time = len(way) / 12;
    crew_->throwBall(from, add(mul(way, 1 / time), {0, player_->world.gravity * time / 2, 0}), 0.11, 3);
  }

  // ---- input ----

  void orbit(double dx, double dy) {
    yaw_ -= dx * 0.006;
    pitch_ = clamp(pitch_ + dy * 0.006, free_ ? -1.5 : -0.05, 1.5);
  }

  void zoom(double factor) {
    if (free_) haste_ = clamp(haste_ / factor, 0.1, 10);
    else distance_ = clamp(distance_ * factor, 1.2, 60);
  }

  void keyboard(double seconds) {
    const ImGuiIO& io = ImGui::GetIO();
    if (io.WantTextInput) return;
    auto pressed = [](ImGuiKey key) { return ImGui::IsKeyPressed(key, false); };
    if (pressed(ImGuiKey_Space)) player_->jump();
    if (pressed(ImGuiKey_B)) throwBall();
    if (pressed(ImGuiKey_R)) crew_->limp(*player_, !player_->limp);
    if (pressed(ImGuiKey_E) && !free_) use();
    if (pressed(ImGuiKey_V)) setFree(!free_);
    if (pressed(ImGuiKey_N)) spawn();
    if (pressed(ImGuiKey_Backspace)) reset();
    if (pressed(ImGuiKey_G)) slow_ = !slow_;
    if (pressed(ImGuiKey_P)) paused_ = !paused_;
    if (pressed(ImGuiKey_F)) shoveChest();
    if (pressed(ImGuiKey_F11)) toggleFullscreen();
    for (const Place& place : places_) {
      char c = place.key[0];
      if (pressed(c >= '0' && c <= '9' ? ImGuiKey(ImGuiKey_0 + (c - '0')) : ImGuiKey(ImGuiKey_A + (c - 'a')))) { teleport(place); break; }
    }
    double step = 160 * double(io.DeltaTime);
    if (ImGui::IsKeyDown(ImGuiKey_LeftArrow)) orbit(-step, 0);
    if (ImGui::IsKeyDown(ImGuiKey_RightArrow)) orbit(step, 0);
    if (ImGui::IsKeyDown(ImGuiKey_UpArrow)) orbit(0, step);
    if (ImGui::IsKeyDown(ImGuiKey_DownArrow)) orbit(0, -step);

    // By place on the keyboard rather than by letter; away from the camera for W
    auto held = [&](int key) { return glfwGetKey(window_, key) == GLFW_PRESS ? 1 : 0; };
    double side = held(GLFW_KEY_D) - held(GLFW_KEY_A), ahead = held(GLFW_KEY_W) - held(GLFW_KEY_S);
    bool shift = held(GLFW_KEY_LEFT_SHIFT) || held(GLFW_KEY_RIGHT_SHIFT);
    if (free_) {  // ahead is where it looks
      Camera c = camera();
      V3 way = add(mad(mul(c.right, side), c.back, -ahead), {0, double(held(GLFW_KEY_E) - held(GLFW_KEY_Q)), 0});
      if (dot(way, way) > 0.01) eye_ = mad(eye_, norm(way), FLY * haste_ * (shift ? HURRY : 1) * seconds);
      eye_.y = std::max(eye_.y, 0.1);
      player_->commandX = player_->commandZ = 0;
      return;
    }
    double awayX = -std::sin(yaw_), awayZ = -std::cos(yaw_), x = awayX * ahead - awayZ * side, z = awayZ * ahead + awayX * side, size = std::hypot(x, z);
    double speed = (shift ? RUN : WALK) * std::sqrt(player_->rig.skel.bones[PELVIS].pos.y);
    player_->commandX = size > 0.1 ? x / size * speed : 0;
    player_->commandZ = size > 0.1 ? z / size * speed : 0;
  }

  void toggleFullscreen() {
    static int x = 0, y = 0, w = 1280, h = 800;
    if (glfwGetWindowMonitor(window_)) { glfwSetWindowMonitor(window_, nullptr, x, y, w, h, 0); return; }
    GLFWmonitor* monitor = glfwGetPrimaryMonitor();
    if (!monitor) return;
    glfwGetWindowPos(window_, &x, &y);
    glfwGetWindowSize(window_, &w, &h);
    const GLFWvidmode* mode = glfwGetVideoMode(monitor);
    glfwSetWindowMonitor(window_, monitor, 0, 0, mode->width, mode->height, mode->refreshRate);
  }

  void release() {
    if (gesture_ == Gesture::Grab) crew_->list[0]->release();
    if (gesture_ != Gesture::Orbit) gesture_ = Gesture::None;
  }

  // Where the pointer drags to: on the plane through the grabbed point that faces the camera.
  V3 grabTarget(const Camera& c) const {
    V3 direction = c.ray(lastX_, lastY_, width_, height_);
    return mad(c.eye, direction, depth_ / -dot(direction, c.back));
  }

  // A click punches, a drag on a character or a thing pulls, any other drag turns the camera
  void mouse() {
    const ImGuiIO& io = ImGui::GetIO();
    double x = double(io.MousePos.x), y = double(io.MousePos.y);
    Camera c = camera();
    if (!io.WantCaptureMouse) {
      if (io.MouseWheel != 0) zoom(std::exp(-0.12 * double(io.MouseWheel)));
      bool left = ImGui::IsMouseClicked(0);
      if (left || ImGui::IsMouseClicked(1) || ImGui::IsMouseClicked(2)) {
        release();
        gesture_ = Gesture::Orbit;
        click_ = left;
        if (left) {
          press_ = crew_->pick(c.eye, c.ray(x, y, width_, height_));
          if (press_.body >= 0) gesture_ = Gesture::Press;
          pressX_ = x;
          pressY_ = y;
          depth_ = -dot(sub(press_.point, c.eye), c.back);
        }
        lastX_ = x;
        lastY_ = y;
      }
    }
    if (click_ && std::hypot(x - pressX_, y - pressY_) > CLICK_PIXELS) click_ = false;
    if (gesture_ == Gesture::Orbit && !click_) orbit(x - lastX_, y - lastY_);
    lastX_ = x;
    lastY_ = y;
    if (gesture_ == Gesture::Press && !click_) {
      gesture_ = Gesture::Grab;
      player_->grab(press_.body - player_->body(0), press_.point);  // anything in the world, counted from its own bones
    }
    if (gesture_ == Gesture::Grab) player_->moveGrab(grabTarget(c));
    if (gesture_ == Gesture::None || ImGui::IsMouseDown(0) || ImGui::IsMouseDown(1) || ImGui::IsMouseDown(2)) return;
    if (click_) crew_->punch(*player_, c.eye, c.ray(pressX_, pressY_, width_, height_), double(impulse_));
    click_ = false;
    release();
    gesture_ = Gesture::None;
  }

  // ---- drawing ----

  void follow(double blend) {
    if (free_) return;
    V3 p = player_->head(), behind;
    if (map_.tubeView(p, behind)) {  // nothing to see from outside a tube
      target_ = lerp(target_, p, std::max(blend, 0.5));
      V3 way = sub(behind, target_);
      yaw_ = std::atan2(way.x, way.z);
      room_ = std::max(len(way), 0.1);
      pitch_ = std::asin(clamp(way.y / room_, -1, 1));
      lift_ = 0;
      return;
    }
    target_ = lerp(target_, p, blend);
    // Look ahead in a long flight, unless the user looks around
    V3 v = player_->comVelocity();
    double ahead = std::hypot(v.x, v.z);
    if (ahead > 14 && gesture_ != Gesture::Orbit) {
      double turn = std::atan2(-v.x, -v.z) - yaw_;
      yaw_ += std::atan2(std::sin(turn), std::cos(turn)) * blend * 0.4;
      pitch_ += (clamp(std::atan2(-v.y, ahead) + 0.12, 0.12, 1.2) - pitch_) * blend * 0.4;
    }
    // Look over what is in the way, from closer by where that does not help.
    auto room = [&](double lift) {
      double pitch = std::min(pitch_ + lift, 1.5);
      return map_.clearance(target_, {std::sin(yaw_) * std::cos(pitch), std::sin(pitch), std::cos(yaw_) * std::cos(pitch)}, distance_);
    };
    double lift = 0;
    while (lift < 0.9 && room(lift) < distance_) lift += 0.1;
    if (room(lift) < distance_) lift = 0;
    lift_ += (std::min(lift, 1.5 - pitch_) - lift_) * blend;
    double free = room(lift_);
    room_ = std::max(free < room_ ? free : room_ + (free - room_) * blend, 0.8);
  }

  void draw() {
    std::vector<Object> objects = player_->propObjects();
    auto ball = [&](V3 center, double radius, Color color) { objects.push_back({"ball", mtrs(center, {0, 0, 0, 1}, {radius, radius, radius}), color}); };
    for (auto& player : crew_->list) for (const Ball& b : player->balls) ball(b.pos, b.radius, CHARCOAL);
    Camera c = camera();
    if (gesture_ == Gesture::Grab) ball(grabTarget(c), 0.03, ORANGE);
    if (markAge_ >= 0) ball(mark_, 0.04 * (1 - markAge_ / 0.35), ORANGE);
    std::vector<float> bodies;
    for (int b = 0; b < NUM_BONES; b++) {
      V3 p = player_->pivot(b);
      for (double v : {p.x, p.y, p.z, player_->rig.skel.bones[b].radius}) bodies.push_back(float(v));
    }
    std::vector<Figure> figures;
    for (auto& player : crew_->list) figures.push_back(figure(*player));
    int width, height;
    glfwGetFramebufferSize(window_, &width, &height);
    if (width > 0 && height > 0) renderer_.render(c, figures, player_->rig.fromModel, objects, bodies, width, height);
  }

  void panel(double elapsed) {
    frames_++;
    seconds_ += elapsed;
    if (seconds_ >= 0.5) {
      const char* modes[] = {"balance", "fall", "down", "rise"};
      char text[100];
      std::snprintf(text, sizeof text, "%s  %d fps  %.2f ms/step", player_->walking() ? "walk" : modes[int(player_->mode)], int(frames_ / seconds_ + 0.5),
                    ticks_ > 0 ? 1000 * stepSeconds_ / ticks_ : 0.0);
      status_ = text;
      frames_ = 0;
      seconds_ = stepSeconds_ = ticks_ = 0;
    }
    float unit = ImGui::GetFontSize(), full = unit * 23, half = (full - ImGui::GetStyle().ItemSpacing.x) / 2;
    ImGui::SetNextWindowPos({unit * 0.8f, unit * 0.8f}, ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints({0, unit * 10}, {1e9f, std::max(float(height_) - brain_.height - unit * 2.2f, unit * 10)});  // above the network
    ImGui::Begin("openphoria", nullptr, ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoNavInputs | ImGuiWindowFlags_NoFocusOnAppearing);
    ImGui::TextDisabled("%s", status_.c_str());
    int column = 0;
    auto button = [&](const std::string& label, bool on = false) {
      if (column++ % 2) ImGui::SameLine();
      if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
      bool clicked = ImGui::Button(label.c_str(), {half, 0});
      if (on) ImGui::PopStyleColor();
      return clicked;
    };
    if (button("Jump  [Space]")) player_->jump();
    if (button("Ball  [B]")) throwBall();
    if (button("Reset  [Backspace]")) reset();
    if (button("Slow  [G]", slow_)) slow_ = !slow_;
    if (button("Pause  [P]", paused_)) paused_ = !paused_;
    if (button("Shove  [F]")) shoveChest();
    if (button("Go limp  [R]", player_->limp)) crew_->limp(*player_, !player_->limp);
    if (button("Free camera  [V]", free_)) setFree(!free_);
    ImGui::BeginDisabled(crew_->list.size() >= Crew::MOST);
    if (ImGui::Button("Spawn another ragdoll  [N]", {full, 0})) spawn();
    ImGui::EndDisabled();
    ImGui::SeparatorText("Teleport");
    column = 0;
    for (const Place& place : places_)
      if (button(place.name + "  [" + char(std::toupper(place.key[0])) + "]")) teleport(place);
    if (ImGui::CollapsingHeader("Help")) {
      ImGui::PushTextWrapPos(full);
      ImGui::TextUnformatted("W A S D walk, with Shift run. Space jumps, B throws a ball. E presses the button you stand at. R lets the ragdoll go limp and back, Backspace puts everything and everyone back. The coloured gates lead "
                             "to the same places as the Teleport buttons.\n\nClick to punch: a ragdoll or an object that is close, or the air. Drag them to pull. Drag the background to "
                             "turn the camera, scroll to zoom. F11 fills the screen.\n\nV detaches the camera: then W A S D fly it, E and Q move it up and down, Shift makes it faster, dragging looks around "
                             "and scrolling changes the speed. V again goes back to the ragdoll.\n\nDrop a rigged .glb file on the window to play as another character.");
      ImGui::PopTextWrapPos();
    }
    ImGui::SeparatorText("Settings");
    ImGui::SetNextItemWidth(half);
    ImGui::SliderFloat("Punch, shove (N s)", &impulse_, 20, 250, "%.0f");
    ImGui::SetNextItemWidth(half);
    float percent = float(player_->power * 100);
    if (ImGui::SliderFloat("Strength", &percent, 0, 100, player_->limp ? "limp" : "%.0f%%")) { player_->power = double(percent) / 100; crew_->limp(*player_, false); }
    ImGui::Checkbox("Help up who is stuck", &rescue_);
    if (crew_->list.size() > 1) cards(full);
    if (crew_->list.size() != carded_) ImGui::SetScrollHereY(1);  // so that new cards are in view
    carded_ = crew_->list.size();
    ImGui::End();

    const ImVec2 middle{float(width_) / 2, float(height_)};
    const ImGuiWindowFlags bare = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoNav;
    if (const Button* near = free_ ? nullptr : map_.buttonNear(player_->pivot(PELVIS))) {
      ImGui::SetNextWindowPos({middle.x, middle.y - unit * 3}, ImGuiCond_Always, {0.5f, 1});
      ImGui::Begin("##prompt", nullptr, bare);
      if (ImGui::Button(("[E]  " + near->label).c_str())) use();
      ImGui::End();
    }
    if (!message_.empty()) {
      ImGui::SetNextWindowPos({middle.x, middle.y / 2}, ImGuiCond_Always, {0.5f, 0.5f});
      ImGui::Begin("##message", nullptr, bare);
      ImGui::PushTextWrapPos(unit * 30);
      ImGui::TextUnformatted(message_.c_str());
      ImGui::PopTextWrapPos();
      if (ImGui::Button("Dismiss")) message_.clear();
      ImGui::End();
    }
  }

  // One for each ragdoll with its portrait: a click follows it, the cross removes it
  void cards(float full) {
    ImGui::SeparatorText("Ragdolls");
    const float gap = ImGui::GetStyle().ItemSpacing.x, unit = ImGui::GetFontSize(), side = (full - 3 * gap) / 4, pad = unit * 0.25f;
    Player *chosen = nullptr, *gone = nullptr;
    int column = 0;
    for (auto& player : crew_->list) {
      if (column++ % 4) ImGui::SameLine();
      ImGui::PushID(player->id);
      ImGui::BeginGroup();
      ImVec2 at = ImGui::GetCursorPos();
      bool followed = player.get() == player_;
      ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {pad, pad});
      ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(followed ? ImGuiCol_CheckMark : ImGuiCol_Button));
      ImGui::SetNextItemAllowOverlap();
      if (ImGui::ImageButton("card", ImTextureRef(ImTextureID(portraits_[player->id])), {side - 2 * pad, side - 2 * pad}, {0, 1}, {1, 0})) chosen = player.get();
      ImGui::PopStyleColor();
      ImGui::PopStyleVar();
      ImVec2 after = ImGui::GetCursorPos();
      ImGui::SetCursorPos({at.x + side - unit * 1.35f, at.y + pad});
      if (ImGui::SmallButton("x")) gone = player.get();
      ImGui::SetCursorPos({at.x + side / 2 - unit * 0.3f, after.y - gap * 0.4f});
      ImGui::Text("%d", player->id);
      ImGui::EndGroup();
      ImGui::PopID();
    }
    if (gone) remove(*gone);
    else if (chosen) select(*chosen);
  }
};

// NixOS keeps libraries where no program looks. The system's own are in the store, as its desktop uses them.
void findLibraries() {
#ifdef __linux__
  if (access("/etc/NIXOS", F_OK) != 0 || dlopen("libX11.so.6", RTLD_LAZY | RTLD_GLOBAL)) return;
  const struct { const char *package, *file; } WANTED[] = {
      {"-libx11-", "libX11.so.6"}, {"-libxext-", "libXext.so.6"}, {"-libxrender-", "libXrender.so.1"}, {"-libxfixes-", "libXfixes.so.3"},
      {"-libxcursor-", "libXcursor.so.1"}, {"-libxi-", "libXi.so.6"}, {"-libxrandr-", "libXrandr.so.2"}, {"-libxinerama-", "libXinerama.so.1"},
      {"-libglvnd-", "libGLX.so.0"}, {"-libglvnd-", "libGL.so.1"}};
  std::vector<std::string> names;
  if (DIR* store = opendir("/nix/store")) {
    while (const dirent* entry = readdir(store)) names.push_back(entry->d_name);
    closedir(store);
  }
  for (const auto& wanted : WANTED) {
    bool found = false;
    for (size_t i = 0; i < names.size() && !found; i++) {
      std::string lower = names[i];
      for (char& c : lower) c = char(std::tolower(c));
      if (lower.find(wanted.package) == std::string::npos) continue;
      std::string path = "/nix/store/" + names[i] + "/lib/" + wanted.file;
      found = access(path.c_str(), R_OK) == 0 && dlopen(path.c_str(), RTLD_LAZY | RTLD_GLOBAL);
    }
  }
#endif
}

void savePicture(GLFWwindow* window, const std::string& path) {
  int width, height;
  glfwGetFramebufferSize(window, &width, &height);
  std::vector<unsigned char> pixels(size_t(width) * size_t(height) * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  std::ofstream out(path, std::ios::binary);
  out << "P6\n" << width << " " << height << "\n255\n";
  for (int y = height; y-- > 0;) out.write(reinterpret_cast<const char*>(&pixels[size_t(y) * size_t(width) * 3]), width * 3);
  if (!out) throw std::runtime_error("Could not write " + path);
}

void look(float scale) {
  ImGui::StyleColorsLight();
  ImGuiStyle& style = ImGui::GetStyle();
  style.WindowRounding = 8;
  style.FrameRounding = 4;
  style.WindowPadding = {12, 12};
  style.FramePadding = {7, 5};
  style.FrameBorderSize = 1;
  style.Colors[ImGuiCol_WindowBg] = {0.98f, 0.98f, 0.98f, 0.95f};
  for (ImGuiCol color : {ImGuiCol_TitleBg, ImGuiCol_TitleBgActive, ImGuiCol_TitleBgCollapsed}) style.Colors[color] = {0.93f, 0.93f, 0.93f, 1};
  for (ImGuiCol color : {ImGuiCol_Button, ImGuiCol_Header, ImGuiCol_FrameBg}) style.Colors[color] = {0.92f, 0.925f, 0.93f, 1};
  for (ImGuiCol color : {ImGuiCol_ButtonHovered, ImGuiCol_HeaderHovered, ImGuiCol_FrameBgHovered, ImGuiCol_FrameBgActive}) style.Colors[color] = {0.86f, 0.87f, 0.88f, 1};
  for (ImGuiCol color : {ImGuiCol_ButtonActive, ImGuiCol_HeaderActive}) style.Colors[color] = {1.0f, 0.72f, 0.52f, 1};
  for (ImGuiCol color : {ImGuiCol_SliderGrab, ImGuiCol_SliderGrabActive, ImGuiCol_CheckMark}) style.Colors[color] = {0.72f, 0.28f, 0.04f, 1};
  style.ScaleAllSizes(scale);
  style.FontSizeBase = 14;
  style.FontScaleDpi = scale;
  ImGui::GetIO().Fonts->AddFontDefaultVector();
}

int run(int argc, char** argv) {
  std::string at, shot, character;
  double seconds = 0, walkX = 0, walkZ = 0;
  int spawn = 0;
  bool use = false;
  for (int i = 1; i < argc; i++) {
    std::string option = argv[i];
    auto value = [&] { if (i + 1 >= argc) throw std::runtime_error(option + " needs a value."); return std::string(argv[++i]); };
    if (option == "--at") at = value();
    else if (option == "--t") seconds = clamp(std::atof(value().c_str()), 0, 600);
    else if (option == "--walk") { if (std::sscanf(value().c_str(), "%lf,%lf", &walkX, &walkZ) != 2) throw std::runtime_error("--walk needs <x>,<z>."); }
    else if (option == "--use") use = true;
    else if (option == "--spawn") spawn = std::atoi(value().c_str());
    else if (option == "--shot") shot = value();
    else if (option[0] == '-') throw std::runtime_error("Unknown option " + option + ". There are --at, --t, --walk, --use, --spawn and --shot.");
    else character = option;
  }

  static std::string problem;
  glfwSetErrorCallback([](int, const char* text) { problem = text; });
  findLibraries();
#ifdef __linux__
  glfwInitHint(GLFW_PLATFORM, GLFW_PLATFORM_X11);  // under Wayland through XWayland
#endif
  if (!glfwInit()) throw std::runtime_error("Could not open a window: " + problem);
  struct Quit { ~Quit() { glfwTerminate(); } } quit;
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
  glfwWindowHint(GLFW_SAMPLES, 0);  // the renderer smooths edges itself
  glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
  if (!shot.empty()) glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
  GLFWwindow* window = glfwCreateWindow(1280, 800, "openphoria", nullptr, nullptr);
  if (!window) throw std::runtime_error("Could not open a window with OpenGL 3.3: " + problem);
  glfwMakeContextCurrent(window);
  glfwSwapInterval(shot.empty() ? 1 : 0);
  if (!gladLoadGL(glfwGetProcAddress)) throw std::runtime_error("The graphics driver does not provide OpenGL 3.3.");

  static Demo* demo = nullptr;
  glfwSetDropCallback(window, [](GLFWwindow*, int count, const char** paths) { if (demo && count > 0) demo->loadFile(paths[0]); });
  IMGUI_CHECKVERSION();
  ImGui::CreateContext();
  ImGui::GetIO().IniFilename = nullptr;  // leaves no files behind
  float scale = 1, scaleY = 1;
  glfwGetWindowContentScale(window, &scale, &scaleY);
  look(scale);
  ImGui_ImplGlfw_InitForOpenGL(window, true);
  ImGui_ImplOpenGL3_Init("#version 330 core");
  struct Close { ~Close() { ImGui_ImplOpenGL3_Shutdown(); ImGui_ImplGlfw_Shutdown(); ImGui::DestroyContext(); } } close;

  Demo it(window);
  demo = &it;
  struct Forget { ~Forget() { demo = nullptr; } } forget;
  if (!character.empty()) it.loadFile(character);
  for (int i = 0; i < std::min(spawn, int(Crew::MOST)); i++) it.spawn();
  if (!at.empty() && !it.teleport(at)) throw std::runtime_error("There is no place called " + at + ".");
  it.simulate(seconds, walkX, walkZ);
  if (use) { it.use(); it.simulate(1, 0, 0); }
  it.settle();

  double last = glfwGetTime();
  for (int count = 0; !glfwWindowShouldClose(window); count++) {
    glfwPollEvents();
    double now = glfwGetTime(), elapsed = shot.empty() ? now - last : 1e-6;
    last = now;
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    it.frame(elapsed);
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
    if (!shot.empty() && count == 3) { savePicture(window, shot); break; }
    glfwSwapBuffers(window);
  }
  return 0;
}

}  // namespace
}  // namespace demo

int main(int argc, char** argv) {
  try {
    return demo::run(argc, argv);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "openphoria: %s\n", error.what());
#ifdef _WIN32
    if (argc < 2) MessageBoxA(nullptr, error.what(), "openphoria", MB_ICONERROR);
#endif
    return 1;
  }
}
