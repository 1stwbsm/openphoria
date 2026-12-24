// op_train balance|fall|rise [options]: trains one network and stores it in MODEL.BIN.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>

#include "env.hpp"
#include "files.hpp"

using namespace op;

static const char* USAGE =
    "usage: op_train balance|fall|rise [options]\n"
    "  --minutes N      how long to train (default 30)\n"
    "  --model FILE     read and updated (default build/MODEL.BIN)\n"
    "  --rigmap FILE    (default assets/RIGMAP.JSON)\n"
    "  --checkpoint F   resume from and save to this file\n"
    "  --finetune       start from the network already in the model\n"
    "  --noise X        starting exploration, natural log of the standard deviation\n"
    "  --push X         starting disturbance level, 0 to 1 (default 0.1)\n"
    "  --envs N --seed N --threads N\n"
    "Train balance first: falls start where that network fails, and rising ends where it can take over.\n";

int main(int argc, char** argv) try {
  std::string stage = argc > 1 ? argv[1] : "";
  if (stage != "balance" && stage != "fall" && stage != "rise") { fputs(USAGE, stderr); return 2; }
  std::map<std::string, std::string> o = {{"minutes", "30"}, {"model", "build/MODEL.BIN"}, {"rigmap", "assets/RIGMAP.JSON"}, {"checkpoint", ""},
                                          {"finetune", ""}, {"push", "0.1"}, {"noise", ""}, {"envs", "1024"}, {"seed", "1"}, {"threads", "0"}};
  for (int i = 2; i < argc; i++) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || !o.count(k = k.substr(2)) || (k != "finetune" && i + 1 >= argc)) { fputs(USAGE, stderr); return 2; }
    o[k] = k == "finetune" ? "1" : argv[++i];
  }

  Model model;
  if (std::ifstream(o["model"])) { auto d = readFile(o["model"]); model = Model::parse(d.data(), d.size()); }
  auto json = readFile(o["rigmap"]);
  RigMap map = RigMap::parse(reinterpret_cast<const char*>(json.data()), json.size());

  auto opt = std::make_shared<EnvOptions>();
  opt->stage = stage == "fall" ? Stage::Fall : stage == "rise" ? Stage::Rise : Stage::Balance;
  opt->push = atof(o["push"].c_str());
  if (opt->stage != Stage::Balance) {
    opt->push = 1;
    if (!model.find("balance")) throw std::runtime_error("train the balance network first");
    opt->balance = std::make_shared<Model>(model);
  }

  PpoConfig c;
  c.numEnvs = atoi(o["envs"].c_str());
  c.seed = strtoull(o["seed"].c_str(), nullptr, 10);
  c.threads = atoi(o["threads"].c_str());
  c.initLogStd = -1.3f;    // more noise than this makes standing itself impossible
  c.entropyCoef = 0.0005f;
  c.targetKl = 0.016f;
  if (opt->stage == Stage::Rise) { c.gamma = 0.99f; c.initLogStd = -0.7f; c.entropyCoef = 0.001f; }  // it takes seconds, and much trying
  if (!o["noise"].empty()) c.initLogStd = (float)atof(o["noise"].c_str());
  unsigned seed = (unsigned)c.seed * 100003u;
  Ppo ppo(c, NUM_OBS, NUM_ACTIONS, [&](int i) { return std::make_unique<RagdollEnv>(map, opt, seed + i); }, observationMirror(), actionMirror());
  if (!o["checkpoint"].empty() && std::ifstream(o["checkpoint"])) ppo.load(o["checkpoint"]);
  else if (!o["finetune"].empty()) {
    if (!model.find(stage)) throw std::runtime_error("no " + stage + " network to finetune");
    ppo.loadPolicy(*model.find(stage));
    ppo.setLogStd(c.initLogStd);
  }

  auto save = [&] {
    Net n = ppo.exportPolicy(actionScale(opt->stage));
    bool found = false;
    for (auto& p : model.nets) if (p.first == stage) { p.second = n; found = true; }
    if (!found) model.nets.push_back({stage, n});
    writeFile(o["model"], model.serialize());
    if (!o["checkpoint"].empty()) ppo.save(o["checkpoint"]);
  };

  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  double limit = atof(o["minutes"].c_str()) * 60, saved = 0;
  long samples = 0;
  for (int i = 0;; i++) {
    PpoStats s = ppo.iterate();
    samples += (long)c.numEnvs * c.horizon;
    // push harder once most episodes survive
    if (opt->stage == Stage::Balance) opt->push = clamp(opt->push + (s.episodeLength > 240 ? 0.005 : s.episodeLength < 170 ? -0.005 : 0), 0.05, 1.4);
    double t = std::chrono::duration<double>(Clock::now() - start).count();
    bool last = t >= limit;
    if (i % 20 == 0 || last) {
      printf("%5.1f min %6.1fM  reward %6.3f  length %5.1f  push %.2f  kl %.4f  std %.3f  ev %.2f  lr %.1e  fps %.0f/%.0f  bad %d\n", t / 60, samples / 1e6, s.reward,
             s.episodeLength, opt->push, s.kl, s.std, s.explainedVariance, s.lr, s.sampleFps, s.learnFps, s.badSteps);
      fflush(stdout);
    }
    if (last || t - saved > 120) { save(); saved = t; }
    if (last) break;
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "op_train: %s\n", e.what());
  return 1;
}
