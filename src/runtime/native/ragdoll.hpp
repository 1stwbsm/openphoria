// An active ragdoll: a Rig simulated in a World and driven by the networks of a Model.
#pragma once
#include <memory>
#include "model.hpp"
#include "rig.hpp"
#include "world.hpp"

namespace op {

constexpr int NUM_DOFS = 29;                // joint axes the policy drives
constexpr int NUM_ACTIONS = NUM_DOFS + 3;   // plus muscle tone of torso, arms, legs
constexpr int NUM_OBS = 138;
extern const int DOF_BONE[NUM_DOFS], DOF_AXIS[NUM_DOFS];

enum class Mode { Balance, Fall, Down, Rise };

struct RayHit { int bone = -1; V3 point; double distance = 0; };
struct Ball { V3 pos; double radius; int body; };

class Ragdoll {
 public:
  static constexpr double DT = 1.0 / 60;

  Rig rig;
  std::shared_ptr<const Model> model;       // may be null: joint springs only
  World& world;                             // the bones come first, balls follow; see body()
  double strength = 1;                      // 0 limp .. 1 full
  Mode mode = Mode::Balance;

  // With `other`, joins the world of that ragdoll: the two collide, and step() of either advances
  // both. Add balls only after the last ragdoll, and destroy ragdolls that share a world together.
  Ragdoll(Rig rig, std::shared_ptr<const Model> model, Ragdoll* other = nullptr);
  virtual ~Ragdoll();
  Ragdoll(const Ragdoll&) = delete;
  Ragdoll& operator=(const Ragdoll&) = delete;

  int body(int bone) const { return first_ + bone; }  // in the world

  void reset(V3 feet, double yaw);          // standing at rest
  void setPose(const V3* pivot, const Q4* rot, const V3* vel, const V3* ang);  // per bone; vel/ang may be null
  void setPoseFromNodes(const M4* now, const M4* before, double dt);           // animation -> ragdoll
  void step(double dt);
  void hit(int bone, V3 point, V3 impulse);
  RayHit raycast(V3 origin, V3 dir) const;
  void grab(int bone, V3 point);
  void moveGrab(V3 target) { world.grabTarget = target; }
  void release() { world.grabBody = -1; }
  int addBall(V3 pos, V3 vel, double radius, double mass);
  void removeBalls();

  V3 pivot(int bone) const { return sub(world.pos(first_ + bone), qrot(world.rot(first_ + bone), com_[bone])); }
  void nodes(M4* out) const;                // node world matrices, interpolated between ticks
  std::vector<Ball> balls;

  // Building blocks, public for training.
  void observe(double* obs) const;
  void act(const double* action);           // radians from rest per dof, then tone offsets
  void tick();                              // one 60 Hz step without policy, for a ragdoll alone in its world
  V3 jointAngles(int bone) const;           // rotation vector in the joint frame
  V3 centerOfMass() const;
  V3 comVelocity() const;
  double totalMass() const { return mass_; }
  double standHeight() const { return stand_; }   // pelvis above ground at rest
  double pelvisHeight() const;                    // above ground now
  const Skeleton& skel() const { return rig.skel; }

 protected:                                 // for controllers built on top, like the demo's
  struct Shared {                           // by the ragdolls in one world
    World world;
    std::vector<Ragdoll*> crew;
    int bodies = 0, probes = 0, pairs = 0;  // without balls
    double time = 0;
    long ticks = 0;
  };
  Ragdoll(Rig rig, std::shared_ptr<const Model> model, std::shared_ptr<Shared> shared);
  std::shared_ptr<Shared> shared_;
  int first_ = 0, joint0_ = 0;              // where this one's bodies and joints start
  int pair0_ = 0, pair1_ = 0;               // the pairs of its own parts
  V3 com_[NUM_BONES];                       // centre of mass from the pivot, body space
  double mass_ = 0, stand_ = 1, headStand_ = 1.5, leg_ = 1, vscale_ = 1, tscale_ = 1;
  double shape_[4];
  double tone_ = 1, calm_ = 0, wait_ = 0;   // wait_: seconds spent down or rising
  double action_[NUM_ACTIONS];
  V3 goal_[NUM_BONES], target_[NUM_BONES];
  V3 hitDir_;
  int guardBone_ = -1, guardArm_ = 0;       // arm 0 left, 1 right
  V3 guardPoint_;
  double guardTime_ = 0, guardWeight_ = 0;
  std::vector<double> prevX_, prevQ_;

  void restPose(V3* pivot, Q4* rot) const;
  void control();
  virtual void drive();                     // sets the motors for the next tick
  void settle();                            // after it
  void tangle(bool caught);
  void updateMode();
  // The joint targets of an upper arm and its forearm that take the hand to a point
  void reach(int upperArm, V3 goal, V3& turn, V3& fold) const;
  void guard(V3* target);           // the free hand to the place that was hit
  void remember();
};

}  // namespace op
