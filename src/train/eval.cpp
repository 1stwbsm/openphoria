// op_eval [MODEL.BIN] [RIGMAP.JSON [--rise]]: measures the controller against plain joint
// springs and a limp body, on bodies and pushes from a fixed seed.
#include <array>
#include <cstdio>
#include <cstring>
#include <thread>

#include "env.hpp"
#include "files.hpp"

using namespace op;

namespace {

constexpr int TRIALS = 400;

struct Result { double stood = 0, head = 0, headMax = 0, falls = 0, handsFirst = 0; };

enum Kind { LIMP, SPRINGS, NETWORK };

// Pushed at the chest from a random side, half a second after standing still.
Result run(const RigMap& map, std::shared_ptr<const Model> model, Kind kind, double push, bool variety, bool chest) {
  int threads = (int)std::thread::hardware_concurrency();
  if (threads < 1) threads = 1;
  std::vector<Result> part(threads);
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([&, t] {
    Result& r = part[t];
    for (int i = t; i < TRIALS; i += threads) {
      Rng rng(1000 + i * 7919);
      RigMap m = map;
      if (variety) m.skel = randomBody(map.skel, rng, 1);
      Ragdoll rd(Rig::fromMap(m), kind == NETWORK ? model : nullptr);
      rd.world.addPlane({0, 1, 0}, 0, 0.9);
      rd.reset({0, 0, 0}, 0);
      double a = rng.range(-PI, PI), s, c, worst = 0;
      sincos(a, s, c);
      bool fell = false, hands = false, headHit = false;
      for (int k = 0; k < 360; k++) {
        if (k == 30 && kind == LIMP) rd.strength = 0;
        int b = chest ? CHEST : PELVIS;
        if (k >= 30 && k < 36) rd.hit(b, rd.world.pos(b), mul(V3{s, 0, c}, push * rd.totalMass() / 75 / 6));
        rd.step(Ragdoll::DT);
        fell |= rd.mode != Mode::Balance;
        if (!headHit && (rd.world.touching[HAND_L] || rd.world.touching[HAND_R] || rd.world.touching[FOREARM_L] || rd.world.touching[FOREARM_R])) hands = true;
        double j = rd.world.impulse[HEAD] * 75 / rd.totalMass();
        if (j > 0) headHit = true;
        if (j > worst) worst = j;
      }
      if (!fell) r.stood++;
      else { r.falls++; r.head += worst; if (worst > r.headMax) r.headMax = worst; r.handsFirst += hands; }
    }
  });
  for (auto& t : pool) t.join();
  Result r;
  for (auto& p : part) { r.stood += p.stood; r.falls += p.falls; r.head += p.head; r.headMax = std::fmax(r.headMax, p.headMax); r.handsFirst += p.handsFirst; }
  if (r.falls > 0) { r.head /= r.falls; r.handsFirst *= 100 / r.falls; }
  r.stood *= 100.0 / TRIALS;
  return r;
}

// Knocked down and left alone: the share that stands again after so many seconds, in %.
void rising(const RigMap& map, std::shared_ptr<const Model> model, bool variety) {
  const int at[] = {5, 10, 15, 20, 30};
  int threads = (int)std::thread::hardware_concurrency();
  if (threads < 1) threads = 1;
  std::vector<std::array<int, 6>> part(threads, std::array<int, 6>{});
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++) pool.emplace_back([&, t] {
    for (int i = t; i < TRIALS / 2; i += threads) {
      Rng rng(5000 + i * 7919);
      RigMap m = map;
      if (variety) m.skel = randomBody(map.skel, rng, 1);
      Ragdoll rd(Rig::fromMap(m), model);
      rd.world.addPlane({0, 1, 0}, 0, 0.9);
      double a = rng.range(-PI, PI), s, c;
      sincos(a, s, c);
      bool fell = false;
      for (int k = 0; k < 1801; k++) {
        if (k >= 30 && k < 36) rd.hit(CHEST, rd.world.pos(CHEST), mul(V3{s, 0, c}, 350 * rd.totalMass() / 75 / 6));
        rd.step(Ragdoll::DT);
        fell |= rd.mode != Mode::Balance;
        for (int j = 0; j < 5; j++) if (k == at[j] * 60) part[t][j] += fell && rd.mode == Mode::Balance;
      }
      part[t][5] += fell;
    }
  });
  for (auto& t : pool) t.join();
  std::array<int, 6> sum{};
  for (auto& p : part) for (int j = 0; j < 6; j++) sum[j] += p[j];
  printf("%-16s", variety ? "random bodies" : "default body");
  for (int j = 0; j < 5; j++) printf("%6.0f", sum[5] ? 100.0 * sum[j] / sum[5] : 0.0);
  printf("   of %d falls\n", sum[5]);
}

}  // namespace

int main(int argc, char** argv) try {
  auto bin = readFile(argc > 1 ? argv[1] : "build/MODEL.BIN");
  auto json = readFile(argc > 2 ? argv[2] : "assets/RIGMAP.JSON");
  auto model = std::make_shared<Model>(Model::parse(bin.data(), bin.size()));
  RigMap map = RigMap::parse(reinterpret_cast<const char*>(json.data()), json.size());

  if (model->find("rise")) {
    printf("Back on its feet so many seconds after a 350 N s shove, %%\n%-16s     5    10    15    20    30\n", "");
    rising(map, model, false);
    rising(map, model, true);
    if (argc > 3 && !std::strcmp(argv[3], "--rise")) return 0;
    printf("\n");
  }
  printf("Still standing 5.5 s after a 0.1 s shove, %% of %d trials (impulse for a 75 kg body)\n", TRIALS);
  printf("%-34s", "N s");
  for (int p : {0, 40, 80, 120, 160, 200, 250}) printf("%6d", p);
  struct Row { const char* name; Kind kind; bool variety, chest; };
  for (Row r : {Row{"springs, default body", SPRINGS, false, true}, Row{"network, default body", NETWORK, false, true},
                Row{"network, random bodies", NETWORK, true, true}, Row{"network, random, shoved at hips", NETWORK, true, false}}) {
    printf("\n%-34s", r.name);
    for (int p : {0, 40, 80, 120, 160, 200, 250}) { printf("%6.0f", run(map, model, r.kind, p, r.variety, r.chest).stood); fflush(stdout); }
  }
  printf("\n\nFalls after a 350 N s shove, random bodies\n%-12s%8s%26s%14s%20s\n", "", "falls", "peak head impulse, N s", "worst", "arms land first %");
  struct Fall { const char* name; Kind kind; };
  for (Fall f : {Fall{"limp", LIMP}, Fall{"springs", SPRINGS}, Fall{"network", NETWORK}}) {
    Result r = run(map, model, f.kind, 350, true, true);
    printf("%-12s%8.0f%26.2f%14.2f%20.0f\n", f.name, r.falls, r.head, r.headMax, r.handsFirst);
  }
} catch (const std::exception& e) {
  fprintf(stderr, "op_eval: %s\n", e.what());
  return 1;
}
