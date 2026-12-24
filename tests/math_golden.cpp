// Prints a hash of many math results; tests/math.test.mjs compares it with math.js.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "../src/gp/math.hpp"
using namespace op;
static uint32_t h = 2166136261u;
static void put(double d) { unsigned char b[8]; memcpy(b, &d, 8); for (int i = 0; i < 8; i++) { h ^= b[i]; h *= 16777619u; } }
static void put(V3 v) { put(v.x); put(v.y); put(v.z); }
static void put(Q4 q) { put(q.x); put(q.y); put(q.z); put(q.w); }
int main() {
  Rng r(1234);
  double worst = 0;
  for (int i = 0; i < 20000; i++) {
    V3 a{r.range(-3, 3), r.range(-3, 3), r.range(-3, 3)}, b{r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)};
    Q4 q = qexp(a), p = qarc(norm(a), norm(b));
    double s, c, t = r.range(-50, 50);
    sincos(t, s, c);
    worst = std::fmax(worst, std::fmax(std::fabs(s - std::sin(t)), std::fabs(c - std::cos(t))));
    worst = std::fmax(worst, std::fabs(atan2d(a.x, a.y) - std::atan2(a.x, a.y)));
    put(q); put(p); put(qlog(qmul(q, p))); put(qrot(q, b)); put(s); put(c); put(qyaw(p)); put(acosd(b.x));
    M4 m = mmul(mtrs(a, q, {1, 2, .5}), mrigid(p, b));
    put(mpoint(minv(m), a)); put(mrot(m));
  }
  fprintf(stderr, "worst trig error %.3g\n", worst);
  if (worst > 1e-10) return 1;
  printf("%08x\n", h);
}
