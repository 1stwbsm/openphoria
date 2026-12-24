// The demo's world and the characters in it: a port of examples/web/walker.js, scenes.js and crew.js.
#pragma once
#include <string>
#include "../../src/runtime/native/ragdoll.hpp"

namespace demo {
using namespace op;

struct Color { float r = 1, g = 1, b = 1, a = 1; };
struct Object { std::string mesh; M4 matrix; Color color; };

struct Place { std::string id, name, key; double gateX, gateZ; V3 feet; double yaw; };
struct Button { V3 at; std::string label, act, place, group; };
struct Pool { double x, z, w, d, level; };  // the middle, half sizes, the height of the water
struct Pipe { std::vector<V3> points; double radius, thick, calm, jet; int jetFrom; std::vector<Color> colors; };  // the air: see scenes.js
struct Stairs { double x, z, r, w, d; };  // round if r > 0, else w and d are half sizes
struct Prop { std::string kind; V3 at, size; double mass; Color color; double lift; std::string group; int body = -1; };
struct Box { V3 center, half; Q4 turn; bool solid; double grip; };

struct Map {
  V3 paving, light;
  std::vector<Place> places;
  std::vector<Stairs> stairs;
  Pool pool;
  V3 cannon;
  std::vector<Button> buttons;
  std::vector<Pipe> tubes;
  std::vector<Prop> props;
  std::vector<Box> boxes;
  std::vector<Object> objects;  // what never moves, for the renderer

  static Map parse(const char* json, size_t size);
  // How far one can see from a point along a direction before something large is in the way
  double clearance(V3 from, V3 way, double most) const;
  // For someone inside a tube: a point behind them on its axis to look from
  bool tubeView(V3 from, V3& eye, double away = 5) const;
  const Button* buttonNear(V3 hips) const;  // null if none is within reach
};

class Player : public Ragdoll {
 public:
  double commandX = 0, commandZ = 0;  // the wanted velocity over the ground, m/s
  int id = 1;                         // from 1
  Color tint;
  bool limp = false;
  double power = 1;                   // the strength when not limp
  double stuck = 0;                   // seconds since it last stood, while not falling either

  // The first one gets a world with the map and the props in it, the others join that.
  Player(Rig rig, std::shared_ptr<const Model> model, const Map& map, std::vector<Prop>& props);
  Player(Player& other);

  bool walking() const { return gait_ > 0.5; }
  double heading() const { return heading_; }
  void place(V3 feet, double yaw);            // instead of reset()
  void push(int bone, V3 point, V3 impulse);  // instead of hit()
  // Hits what is at a point of a body of the world, or with body -1 at a point in the world, after turning and stepping
  // up to it if need be. force: N s
  void punch(int body, V3 point, double force);
  void jump() { eager_ = 0.7; }               // as soon as it stands on its feet; it needs two thirds of its strength
  bool jumping() const { return leap_ != Leap::None; }
  void calmDown() { punching_ = false; }      // forgets the punch
  bool landed = false;                        // a punch hit something at `mark`; for whoever wants to show it
  V3 mark;
  // The nearest prop under a ray: its body, or -1
  int pickProp(V3 origin, V3 direction, V3& point, double& distance) const;
  void leave();                               // the world, before it is destroyed; see Walker.leave() in walker.js
  std::vector<Object> propObjects() const;    // between the last two ticks, like the character
  V3 head() const { return world.pos(first_ + HEAD); }  // the middle of it

 protected:
  void drive() override;

 private:
  const Map& map_;
  const std::vector<Prop>& props_;
  double heading_ = 0, speed_ = 0, pace_ = 0, phase_ = 0, gait_ = 0, help_ = 0, stun_ = 0, floor_ = 0, react_ = 0, rough_ = 0, veer_ = 0, course_ = 0;
  std::vector<double> mu_;
  V3 from_[2], balance_;
  bool punching_ = false;
  struct { int body, arm; V3 point; double force, wait, time; bool done; } punch_{};
  int fist_ = 1;
  enum class Leap { None, Crouch, Thrust, Air, Land } leap_ = Leap::None;
  double leapTime_ = 0, eager_ = 0;   // seconds in that phase, and for which a jump asked for too early is remembered

  int addProp(const Prop& prop);
  V3 punchGoal() const { return punch_.body < 0 ? punch_.point : add(world.pos(punch_.body), qrot(world.rot(punch_.body), punch_.point)); }
  double turnTo(V3 goal) const;
  bool closeIn(double& x, double& z);
  void strike();
  void blow();
  void swim();
  void soak(int body, double lift);
  bool onStairs() const;
  bool stepsAhead() const;
  void aim(int bone, V3 goal, double gain, const V3* effort, double weight);
  void aim(int bone, V3 goal, double gain, const V3* effort = nullptr) { aim(bone, goal, gain, effort, gait_); }
  void stride();
  bool onFeet() const { return world.touching[size_t(first_ + FOOT_L)] || world.touching[size_t(first_ + FOOT_R)]; }
  bool readyToJump() const;
  void leap();
  void steady();
};

// Everyone and everything in the world
class Crew {
 public:
  static constexpr size_t MOST = 8, MAX_BALLS = 20;
  std::vector<std::unique_ptr<Player>> list;  // by id, never empty
  std::vector<Prop> props;

  Crew(Rig rig, std::shared_ptr<const Model> model, const Map& map);  // the map has to outlive it
  World& world() { return list[0]->world; }

  Player* spawn(Player& beside);  // null when there are enough; thrown balls disappear
  void remove(Player& player);
  void place(Player& player, const Place& place);  // or next to it if somebody is there already
  void reset();                                    // everything, and everyone at the start
  void resetProps(const std::string& group = "");  // a group, or all
  void limp(Player& player, bool limp);
  // With `rescue`, whoever cannot get up is put back on their feet where they lie
  void step(double dt, bool rescue = false, const Player* held = nullptr);
  void throwBall(V3 from, V3 velocity, double radius, double mass);
  void press(const Button& button, Player& player);  // apart from 'go'
  // The nearest character or prop under a ray; player is null for a prop
  struct Pick { Player* player = nullptr; int bone = -1, body = -1; V3 point; double distance = 0; };
  Pick pick(V3 origin, V3 direction, const Player* except = nullptr) const;
  // Lets someone punch what a ray points at if that is in reach or a step away, else whoever is that way, else the air
  void punch(Player& player, V3 origin, V3 direction, double force);

 private:
  const Map& map_;
  Player& join(std::unique_ptr<Player> player);
  bool room(V3 feet, double yaw, const Player* except, V3& spot) const;
};

extern const Place START;

}  // namespace demo
