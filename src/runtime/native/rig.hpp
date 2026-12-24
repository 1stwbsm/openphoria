// Fits the canonical skeleton to any rigged humanoid, and converts poses between the two.
#pragma once
#include <map>
#include "../../gp/glb.hpp"
#include "skeleton.hpp"

namespace op {

extern const char* const BONE_NAMES[NUM_BONES];  // in enum order

struct RigMap {
  Skeleton skel;
  std::map<std::string, std::string> nodes;  // canonical bone -> node name overrides
  static RigMap parse(const char* json, size_t size);
};

struct Rig {
  Skeleton skel;            // proportions of this character in the reference pose, metres
  int nodeOf[NUM_BONES];    // -1 when the rig has no such bone and it was synthesised
  std::vector<int> bodyOf;  // per node: the body that carries it, -1 for nodes above the pelvis

  // The model's own rest pose (T-pose, A-pose, ...) in canonical axes and metres:
  Q4 align[NUM_BONES];      // body rotations
  V3 restPivot[NUM_BONES];  // joint positions

  static Rig fromGlb(const Glb&, const RigMap&);  // throws, naming the bones it could not find
  static Rig fromMap(const RigMap&);              // no model: just the default skeleton

  // pivot = world position of the joint at the bone's head (not the centre of mass)
  void toNodes(const V3* pivot, const Q4* rot, M4* nodeWorld) const;  // in the model's own units and axes
  void fromNodes(const M4* nodeWorld, V3* pivot, Q4* rot) const;      // inverse, for animation -> ragdoll

  M4 toModel, fromModel;    // canonical metres <-> model units and axes

 private:
  std::vector<M4> rest;     // node world matrices in the rest pose
  std::vector<M4> offset;   // per carried node: its rest matrix relative to its body
  void build(const Glb&, const RigMap&);
};

}  // namespace op
