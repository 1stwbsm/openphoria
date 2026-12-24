// usage: node math.test.mjs <hash printed by math_golden>
import * as M from '../src/gp/math.js';
let h = 2166136261;
const f = new Float64Array(1), b8 = new Uint8Array(f.buffer);
const put = (v) => { for (const d of typeof v === 'number' ? [v] : v) { f[0] = d; for (let i = 0; i < 8; i++) h = Math.imul(h ^ b8[i], 16777619) >>> 0; } };
const r = new M.Rng(1234);
for (let i = 0; i < 20000; i++) {
  const a = [r.range(-3, 3), r.range(-3, 3), r.range(-3, 3)], b = [r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)];
  const q = M.qexp(a), p = M.qarc(M.norm(a), M.norm(b)), t = r.range(-50, 50), [s, c] = M.sincos(t);
  put(q); put(p); put(M.qlog(M.qmul(q, p))); put(M.qrot(q, b)); put(s); put(c); put(M.qyaw(p)); put(M.acosd(b[0]));
  const m = M.mmul(M.mtrs(a, q, [1, 2, .5]), M.mrigid(p, b));
  put(M.mpoint(M.minv(m), a)); put(M.mrot(m));
}
const got = h.toString(16).padStart(8, '0');
if (got !== process.argv[2]) { console.error(`math mismatch: js ${got}, native ${process.argv[2]}`); process.exit(1); }
console.log('math: bit-identical', got);
