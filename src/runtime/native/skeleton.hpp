// The canonical 16-body skeleton that every rig is reduced to.
#pragma once
#include <string>
#include <vector>
#include "../../gp/math.hpp"

namespace op {

enum Bone {
  PELVIS, ABDOMEN, CHEST, HEAD,
  UPPER_ARM_L, FOREARM_L, HAND_L, UPPER_ARM_R, FOREARM_R, HAND_R,
  THIGH_L, SHIN_L, FOOT_L, THIGH_R, SHIN_R, FOOT_R,
  NUM_BONES
};

struct BoneDef {
  std::string name;
  int parent = -1;
  V3 pos, tip;           // reference pose, metres, +Y up, +Z forward, +X left
  double radius = 0;     // metres
  double mass = 0;       // fraction of the total
  V3 min, max, rest;     // rotation vectors in the joint frame, radians
  double stiffness = 0;  // N m / rad
  double torque = 0;     // N m
  std::vector<std::string> aliases;
};

// In a Skeleton the pose is always the RIGMAP reference pose (arms 45 degrees
// out, feet flat on y = 0): only lengths and sizes differ between characters.
struct Skeleton {
  BoneDef bones[NUM_BONES];
  double height = 1.75;
  double mass = 75;
};

}  // namespace op
