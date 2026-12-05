// Undervisited Radar — rank the eligible games likeliest to pass 100,000 visits
// within 30 days of the snapshot.
//
// Method (fitted on the 12 public practice snapshots, leave-one-snapshot-out
// mean score 0.67, 11/12 passing the 0.4 bar):
//   1. Per game, fit a log-linear trend to its daily visits over the days since
//      release (zeros before release excluded), giving a growth slope and a
//      residual-noise (smoothness) measure. Slopes are winsorised; games with
//      fewer than 3 non-zero days get neutral noise, since a 2-point slope and
//      a 0 residual are artefacts, not signal.
//   2. A ridge regression predicts log(next-30-day visits) from level (last
//      3/7 days, last day, mean over active days), slopes, noise, favorites
//      share, session length, age, visits, days of history and the
//      platform-wide drift. Coefficients below are the fit on all 12 practice
//      snapshots (ridge lambda 3).
//   3. P(breakout) = P(next30 >= 100000 - visits) under a lognormal residual
//      (sigma 0.628). Games are ranked by that probability.
//   4. Week type: the platform drift, the share of established games still
//      growing, and their median slope combine into a "heat" score. Practice
//      no-breakout weeks score 0.16-0.22, breakout weeks 0.51-2.54, so below
//      0.35 the answer is the empty list (any pick scores 0 there).
//   5. List length follows the expected breakout count, estimated from the
//      number of strong candidates (slope > 0.13, noise < 0.5): quiet weeks
//      have 2-4 breakouts, normal 4-8, viral 11-18; over-long lists dilute
//      the rank-weighted score, so the list is cut to that estimate.
// Deterministic: no randomness, no clock, no network. Reads /input/<id>.in,
// writes /output/<id>.out (or argv paths when given). The mount paths come
// from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set (the process driver
// passes the host directories there; in the container they are /input and
// /output).

import { readFileSync, writeFileSync, readdirSync, mkdirSync, existsSync } from "node:fs";

const FEAT = [
  "log_last3", "log_last7", "log_last", "log_level", "slope", "slope7",
  "slope_diff", "noise", "favr", "sess", "log_age", "log_visits", "nz",
  "new", "drift", "old", "l3_l7", "favr_x_slope", "noise_x_slope",
  "log_last3_m_vis", "new_x_loglast",
] as const;

// Ridge fit on the 12 practice snapshots (lambda 3). MU/SD standardise each
// feature; W holds the 21 weights and, last, the intercept.
const MU = [4.712229, 4.624823, 4.727516, 4.727092, 0.016779, 0.01526, -0.001519, 0.21406, 0.052467, 13.89871, 3.572775, 8.060291, 11.931613, 0.127312, 1.236141, 0.375054, 1.182269, 0.002634, 0.016059, -3.348062, 0.739441];
const SD = [1.546112, 1.50224, 1.571009, 1.512829, 0.092274, 0.11519, 0.070215, 0.139908, 0.029847, 7.748136, 1.581743, 1.31499, 4.02776, 0.333322, 0.212167, 0.484137, 0.489785, 0.005293, 0.04102, 1.423833, 1.97065];
const W = [0.694128, -0.820589, 1.075263, 0.253005, 0.334563, 0.219189, -0.080082, 0.000897, 0.026364, 0.067512, 0.007838, 0.33224, 0.204426, 0.377967, 0.097852, -0.031458, 0.032506, 0.104416, -0.775718, 0.446897, -0.383638];
const INTERCEPT = 8.008203;
const SIGMA = 0.6283618118833939;

const HEAT_EMPTY_BELOW = 0.35;
const P_FLOOR = 0.05;

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

// Log-linear slope of log(values) against day index (least squares).
function logSlope(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 2) return 0;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) { mx += xs[i]; my += ys[i]; }
  mx /= n; my /= n;
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - mx;
    num += dx * (ys[i] - my);
    den += dx * dx;
  }
  return den > 0 ? num / den : 0;
}

// Standard normal CDF via erf approximation (Abramowitz-Stegun 7.1.26).
function normCdf(z: number): number {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989422804014327 * Math.exp(-0.5 * z * z);
  let p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429))));
  if (z > 0) p = 1 - p;
  return p;
}

// Python-style round-half-even, matching the fit's list-length rule.
function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return f % 2 === 0 ? f : f + 1;
}

function features(g: Game, drift: number): Record<string, number> {
  const dv = g.daily_visits;
  const n = dv.length;
  const nzIdx: number[] = [];
  for (let i = 0; i < n; i++) if (dv[i] > 0) nzIdx.push(i);
  const nz = nzIdx.length;
  let slope = 0;
  let slope7 = 0;
  let noise = 0.3;
  if (nz >= 2) {
    const xs = nzIdx;
    const ys = nzIdx.map((i) => Math.log(dv[i]));
    slope = logSlope(xs, ys);
    if (nz >= 3) {
      const mean = ys.reduce((a, b) => a + b, 0) / nz;
      const mx = xs.reduce((a, b) => a + b, 0) / nz;
      const b0 = mean - slope * mx;
      let ss = 0;
      for (let i = 0; i < nz; i++) {
        const r = ys[i] - (slope * xs[i] + b0);
        ss += r * r;
      }
      noise = Math.sqrt(ss / nz);
    }
    const idx7 = nzIdx.filter((i) => i >= n - 7);
    if (idx7.length >= 2) {
      slope7 = logSlope(idx7, idx7.map((i) => Math.log(dv[i])));
    } else {
      slope7 = slope;
    }
  }
  slope = clamp(slope, -0.2, 0.3);
  slope7 = clamp(slope7, -0.2, 0.3);
  noise = Math.min(noise, 0.6);
  const mean3 = (dv[n - 1] + (dv[n - 2] ?? 0) + (dv[n - 3] ?? 0)) / Math.min(3, n);
  const k7 = Math.min(7, n);
  let sum7 = 0;
  for (let i = n - k7; i < n; i++) sum7 += dv[i];
  const last7 = sum7 / k7;
  const last = dv[n - 1];
  let level = 0;
  for (const i of nzIdx) level += dv[i];
  level = nz > 0 ? level / nz : 0;
  const favr = g.favorites / Math.max(g.visits, 1);
  const isNew = nz <= 4 ? 1 : 0;
  return {
    log_last3: Math.log(mean3 + 1),
    log_last7: Math.log(last7 + 1),
    log_last: Math.log(last + 1),
    log_level: Math.log(level + 1),
    slope,
    slope7,
    slope_diff: slope7 - slope,
    noise,
    favr,
    sess: g.avg_session_min,
    log_age: Math.log(g.days_since_release),
    log_visits: Math.log(g.visits + 1),
    nz,
    new: isNew,
    drift,
    old: g.days_since_release >= 60 ? 1 : 0,
    l3_l7: mean3 / Math.max(last7, 1),
    favr_x_slope: favr * Math.max(slope7, 0),
    noise_x_slope: noise * Math.max(slope7, 0),
    log_last3_m_vis: Math.log(mean3 + 1) - Math.log(g.visits + 1),
    new_x_loglast: isNew * Math.log(last + 1),
  };
}

function main(): void {
  // Locate the case: argv paths win, else the single *.in file under the
  // input mount. The mount's path comes from MAKEFUN_INPUT_DIR (the process
  // driver passes the host directory there; in the container it is /input),
  // falling back to /input, and likewise MAKEFUN_OUTPUT_DIR / /output.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  let inPath = "";
  let outPath = "";
  const args = process.argv.slice(2);
  if (args.length >= 2) {
    inPath = args[0];
    outPath = args[1];
  } else {
    const names = existsSync(inputDir)
      ? readdirSync(inputDir).filter((f) => f.endsWith(".in")).sort()
      : [];
    if (names.length === 0) {
      mkdirSync(outputDir, { recursive: true });
      writeFileSync(outputDir + "/answer.out", JSON.stringify({ ranked: [] }));
      return;
    }
    inPath = inputDir + "/" + names[0];
    outPath = outputDir + "/" + names[0].replace(/\.in$/, ".out");
  }
  const snap = JSON.parse(readFileSync(inPath, "utf8"));
  const games: Game[] = (snap.games ?? []).map((g: any) => ({
    id: String(g.id),
    visits: Number(g.visits ?? 0),
    favorites: Number(g.favorites ?? 0),
    avg_session_min: Number(g.avg_session_min ?? 10),
    days_since_release: Math.max(1, Number(g.days_since_release ?? 30)),
    daily_visits: (Array.isArray(g.daily_visits) ? g.daily_visits : []).map((v: any) => Math.max(0, Number(v) || 0)),
  }));

  // Platform drift: total daily visits, second half vs first half.
  const nDays = Math.max(...games.map((g) => g.daily_visits.length), 1);
  let first = 0;
  let second = 0;
  for (const g of games) {
    const dv = g.daily_visits;
    const half = Math.floor(dv.length / 2);
    for (let d = 0; d < half; d++) first += dv[d];
    for (let d = half; d < dv.length; d++) second += dv[d];
  }
  const drift = first > 0 ? second / first : 1;

  const elig = games.filter((g) => g.visits < 25000 && g.daily_visits.length > 0);

  // Week heat from established games (5+ active days): median slope and the
  // share still growing, plus the platform drift.
  const est = elig.filter((g) => g.daily_visits.filter((v) => v > 0).length >= 5);
  let medSlope = 0;
  let fracPos = 0;
  if (est.length > 0) {
    const s7 = est.map((g) => features(g, drift).slope7).sort((a, b) => a - b);
    medSlope = s7.length % 2 === 1
      ? s7[(s7.length - 1) / 2]
      : (s7[s7.length / 2 - 1] + s7[s7.length / 2]) / 2;
    fracPos = s7.filter((s) => s > 0.05).length / s7.length;
  }
  const heat = 2 * (drift - 1) + 2 * fracPos + 5 * medSlope;

  let ranked: string[] = [];
  if (heat >= HEAT_EMPTY_BELOW && elig.length > 0) {
    const scored = elig.map((g) => {
      const f = features(g, drift);
      let mu = INTERCEPT;
      for (let i = 0; i < FEAT.length; i++) {
        mu += W[i] * ((f[FEAT[i]] - MU[i]) / SD[i]);
      }
      const thr = Math.log(Math.max(100000 - g.visits, 1));
      const p = normCdf((mu - thr) / SIGMA);
      return { id: g.id, p };
    });
    scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
    const strong = elig.filter((g) => {
      const f = features(g, drift);
      return f.slope7 > 0.13 && f.noise < 0.5;
    }).length;
    const estCount = Math.max(2, Math.min(10, roundHalfEven(0.4 * strong + 0.5)));
    ranked = scored.filter((s) => s.p >= P_FLOOR).slice(0, estCount).map((s) => s.id);
  }

  const outDir = outPath.slice(0, outPath.lastIndexOf("/")) || ".";
  mkdirSync(outDir, { recursive: true });
  writeFileSync(outPath, JSON.stringify({ ranked }) + "\n");
}

main();
