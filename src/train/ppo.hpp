// Proximal policy optimisation on many environments and all CPU cores.
//
// This header is the interface only. ppo.cpp is built with -O3 -march=native -ffast-math, everything
// else without. Do not pass -ffast-math when linking: it would make GCC switch the whole process to
// flush-to-zero, and the physics in the environments would no longer match the JS runtime.
#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "../runtime/native/model.hpp"

namespace op {

struct Env {
  virtual ~Env() = default;
  virtual void reset() = 0;               // starts a new episode
  virtual void observe(float* obs) = 0;
  struct Step { float reward; bool terminal, timeout; };
  virtual Step step(const float* action) = 0;  // action already clamped to [-1, 1]
};

// mirrored[i] = sign[i] * x[index[i]]. Empty means no mirroring.
struct Mirror { std::vector<int> index; std::vector<float> sign; };

struct PpoConfig {
  std::vector<int> policyHidden{256, 128}, valueHidden{256, 128};
  int numEnvs = 1024, horizon = 24;       // samples per iteration = numEnvs * horizon
  int epochs = 5, minibatch = 6144;
  float gamma = 0.98f, lambda = 0.95f, clip = 0.2f;
  float lr = 3e-4f;                       // policy; adapted after each iteration to keep its KL near targetKl
  float valueLr = 1e-3f;                  // value network, constant
  float targetKl = 0.012f;                // 0: keep lr as it is
  float entropyCoef = 0.002f;
  float meanPenalty = 0.1f;               // on the squared excess of action means outside [-1, 1]
  float maxGradNorm = 1;                  // per network
  float initLogStd = -0.7f, minLogStd = -2.5f;  // the log std never exceeds 0
  int threads = 0;                        // 0: one per hardware thread
  uint64_t seed = 1;
};

struct PpoStats {
  int iteration = 0;
  double reward = 0;                      // mean per step
  int episodes = 0;                       // finished in this iteration
  double episodeLength = 0, episodeReturn = 0;  // their means; the last known ones if none finished
  double kl = 0, valueLoss = 0;           // over the last epoch; the loss is for normalised returns
  double entropy = 0, explainedVariance = 0;
  double lr = 0, std = 0;                 // policy learning rate for the next iteration, mean action std
  int badSteps = 0;                       // NaN, infinite or absurd (> 1e6) observations or rewards
  int skippedUpdates = 0;                 // minibatches dropped because the gradient was not finite
  double sampleFps = 0, learnFps = 0;     // samples of the iteration / seconds spent in each phase
};

class Ppo {
 public:
  // makeEnv is called numEnvs times, from the calling thread. Later each env is used by one thread at a
  // time, but not always the same one. Exceptions thrown by an env come out of iterate().
  Ppo(const PpoConfig& config, int obsDim, int actDim, const std::function<std::unique_ptr<Env>(int envIndex)>& makeEnv,
      Mirror obsMirror = {}, Mirror actMirror = {});
  ~Ppo();

  PpoStats iterate();

  Net exportPolicy(const std::vector<float>& outScale = {}) const;  // empty: all 1
  // Starts from the weights and normaliser of a Net with the same sizes. The value network starts fresh.
  void loadPolicy(const Net& net);

  // Everything except the state of the envs. Loading needs the same network sizes, or it throws.
  void save(const std::string& path) const;
  void load(const std::string& path);

  void setLr(float lr);                   // policy
  void setLogStd(float logStd);           // for all actions
  void setEntropyCoef(float c);
  void setTargetKl(float kl);
  int iteration() const;

  struct Impl;                            // opaque, only the tests look inside
  std::unique_ptr<Impl> impl;
};

}  // namespace op
