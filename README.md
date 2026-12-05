# Undervisited Radar v2

An offline, deterministic program for the make.fun bounty **"Undervisited
Radar: Rank the Next Roblox Breakout"**. For each snapshot it ranks the
under-25,000-visit games most likely to pass 100,000 total visits within
30 days, surest first — at most 10 ids, and an empty list when the week
itself looks dead.

## How it runs

`main.py` (Python 3.13, standard library only) reads every `/input/<id>.in`
snapshot and writes `/output/<id>.out` as `{"ranked": [...]}`. It uses no
network, no clocks and no randomness; two runs over the same inputs produce
byte-identical outputs. Per-case runtime is ~0.15 s including interpreter
startup, far inside the 2-second cap. Fitted model weights ship as the
text data file `weights.json`, as the competition rules allow.

## What changed from v1

v1 (a single regularised logistic regression over 23 features) scored
84/100 on the public dev cases, missing the two quiet weeks p01 and p03
entirely. A data study of those weeks found two separate problems, and
v2 addresses both:

1. **Ranking.** In v1, p03's breakouts sat at ranks 1 and 4 yet the week
   was answered empty, and p01's breakouts sat at ranks 7 and 9. v2 adds
   28 late-riser features and a second model (below), which moves the
   full-fit ensemble ranks of the p01 breakouts to 1 and 3 and p03's to
   1, 2 and 4.
2. **Week calibration.** v1's λ (expected breakout count) estimate for
   the quiet weeks was ~1.0, so the expected-score decision preferred
   the empty list. The practice set shows a clean drift gap between
   no-breakout weeks (established-game drift ≤ 0.88) and the quietest
   breakout week (0.98); v2 uses a richer λ regression and floors λ at
   1.5 whenever that drift is ≥ 0.93, which is what lets quiet weeks
   spend picks while no-breakout weeks still answer `[]`.

## The model

The snapshots are simulated, so the model is built from the simulator's
own structure, fitted on the kit's 12 labelled practice snapshots
(~2,300 eligible games, 68 breakouts):

- **Per-game breakout probability** — an equal-weight ensemble of two
  models over 51 features (the 23 v1 growth-shape features plus 28 new
  ones), with the two platform-drift aggregates appended per snapshot:
  - a regularised **logistic regression** (L2 = 5) over segment slopes
    of the 14 daily counts, the steady-growth floor `min(s1, s2)`, a
    30-day projection against the remaining gap to 100,000 visits,
    favorites ratio and session length as persistence terms, spike
    share / peak decay, age and young-launch interactions;
  - a **gradient-boosted tree ensemble** (250 depth-2 trees, logistic
    loss, learning rate 0.06, serialised into `weights.json`), which
    captures the non-linear archetype boundaries (fresh launches,
    near-cap growers, fading spikes) that a linear model blurs;
  - the new features target late risers specifically: last-3-day vs
    prior-4-day acceleration, consecutive 3-day window growth ratios
    and their acceleration, recency-weighted slope, log-series
    curvature, last-5/last-3-day slopes, launch span (days since the
    first non-zero day), favorites/session engagement interacted with
    recency and level, second-half and recency-weighted projections,
    and proximity to the 25,000-visit eligibility cap (a game at
    24,686 visits needs far less growth to break out).
- **Week-type calibration** — platform drift (aggregate daily trend of
  established games, and of all games), the logistic model's own
  probability mass (total, top-5, top-10, counts above 0.05/0.10) and
  the fraction of steady growers estimate the week's expected breakout
  count λ via a ridge regression on log(count + 0.4), with the drift
  floor described above. All probabilities are then shifted in logit
  space so they sum to λ. This is what makes a no-breakout week answer
  `[]` — worth real points, since any pick scores zero in such a week.
- **List length as a decision** — given the calibrated probabilities,
  the program picks the list length (0–10) that maximises the expected
  score under the checker's DCG-like formula, using the
  Poisson-binomial distribution of the total breakout count for the
  expected denominator. Over-listing is priced by the formula, so quiet
  weeks get short lists and viral weeks get long ones.
- **Self-validation** — before writing, every answer is re-checked
  against its snapshot: ids must exist, be eligible (< 25,000 visits),
  be unique and number at most 10. A single malformed answer would zero
  a whole test, so the program guarantees its own output is well-formed.

## Validation on the public examples

Leave-one-week-out cross-validation on the 12 practice snapshots
(each week's models fitted without that week; the honest
generalisation estimate):

| week | kind | breakouts | v1 CV | v2 CV |
|------|------|-----------|-------|-------|
| p01 | quiet | 2 | 0.000 | 0.00 |
| p02 | quiet | 2 | 0.469 | 0.61 |
| p03 | quiet | 3 | 0.000 | 0.00 |
| p04 | normal | 5 | 0.509 | 0.65 |
| p05 | normal | 4 | 0.637 | 0.83 |
| p06 | normal | 7 | 0.311 | 0.43 |
| p07 | viral | 15 | 0.415 | 0.63 |
| p08 | viral | 14 | 0.801 | 0.80 |
| p09 | viral | 16 | 0.580 | 0.65 |
| p10 | none | 0 | 1.000 (empty list) | 1.000 (empty list) |
| p11 | none | 0 | 1.000 (empty list) | 1.000 (empty list) |
| p12 | none | 0 | 1.000 (empty list) | 1.000 (empty list) |

Mean **0.634**, up from v1's 0.560, against the competition's per-test
bars of 0.2 / 0.4 / 0.6. The two zero quiet weeks remain the honest
hard cases in cross-validation: held out, their breakouts are
near-flat or 3-day-old launches whose twins mostly plateau (the
simulator deliberately includes late risers), so no snapshot model
ranks them top-2 out of sample. All three no-breakout weeks stay
perfect in both CV and the full fit.

Scored on all 13 public examples with the shipped model (the fitted
weights see the practice weeks in-sample here, so this is a dev-phase
figure, not a generalisation estimate): **13 of 13 cases pass, 100 of
100 dev points** — the brief's example is answered exactly
(`["g114"]`), all three no-breakout weeks are answered with the empty
list, and the previously missed quiet weeks now score 0.61 (p01) and
0.77 (p03). Two runs over all 13 inputs produce byte-identical
outputs; the slowest case takes ~0.17 s of the 2 s cap.

One scope note: the week-type calibration is a full-week model, fitted
on snapshots of 240–340 games. On a tiny snapshot (fewer than 30
eligible games, like the brief's short example format) there is no week
to type, so the program answers from the raw per-game probabilities
instead and only returns the empty list when every probability is
negligible.

## Files

- `main.py` — the entrypoint (all logic, stdlib only)
- `weights.json` — fitted logistic weights, the boosted-tree ensemble
  (bin edges + trees), feature normalisation and the week-calibration
  coefficients (text data file)
- `LICENSE` — MIT
