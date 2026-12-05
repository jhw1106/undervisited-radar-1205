# Undervisited Radar — Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jhw1106/undervisited-radar-1205/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/jhw1106/undervisited-radar-1205/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A forecaster that reads one snapshot of Roblox game records (`/input/<id>.in`)
and writes the ranked shortlist of eligible games (under 25,000 visits) most
likely to pass 100,000 visits within the next 30 days (`/output/<id>.out`).
Node 22, no dependencies, no network, deterministic.

## The model

Fitted on the 12 public practice snapshots. Leave-one-snapshot-out: mean
score 0.67, 11 of 12 passing the 0.4 bar; the fitted model scores 12 of 13
public examples (the one miss, p02, scores 0.39 against the 0.4 bar).

1. **Per-game trend.** A log-linear fit to daily visits over the days since
   release (pre-release zeros excluded) gives a growth slope and a residual
   noise (smoothness) measure. Slopes are winsorised to [-0.2, 0.3]; games
   with fewer than 3 non-zero days get neutral noise, because a two-point
   slope and a zero residual are artefacts of the release ramp, not signal —
   new games with 3–4 days of history dominated naive slope rankings and
   almost never broke out.
2. **Next-30-day forecast.** A ridge regression predicts log(next-30-day
   visits) from level (last 3/7 days, last day, mean over active days),
   slopes, noise, favorites share, session length, age, visits, days of
   history and the platform-wide drift. P(breakout) is then
   P(next30 ≥ 100000 − visits) under a lognormal residual (σ = 0.628), and
   games are ranked by that probability. What the data showed: steady
   growers keep growing (low noise is the strongest single predictor of
   sustained growth), favorites share and session length signal staying
   power, and games 60+ days old never broke out in any practice snapshot
   (0 of 872).
3. **Week type.** Platform drift, the share of established games still
   growing, and their median slope combine into a "heat" score. Practice
   no-breakout weeks score 0.16–0.22, breakout weeks 0.51–2.54, so below
   0.35 the answer is the empty list — any pick scores 0 on a no-breakout
   week, and an empty list scores 0 if anything broke out.
4. **List length.** The expected breakout count is estimated from the number
   of strong candidates (slope > 0.13, noise < 0.5): quiet weeks have 2–4
   breakouts, normal 4–8, viral 11–18. Over-long lists dilute the
   rank-weighted score, so the list is cut to that estimate (2–10 picks).

## Run

```sh
node main.ts /input/<id>.in /output/<id>.out
# or, with no arguments, the single *.in file under /input is used
node main.ts
```

## Files

- `main.ts` — the whole entry (fitted weights inline, no other files read)
- `LICENSE` — MIT
