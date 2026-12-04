# Undervisited Radar v1

An offline, deterministic program for the make.fun bounty **"Undervisited
Radar: Rank the Next Roblox Breakout"**. For each snapshot it ranks the
under-25,000-visit games most likely to pass 100,000 total visits within
30 days, surest first — at most 10 ids, and an empty list when the week
itself looks dead.

## How it runs

`main.py` (Python 3.13, standard library only) reads every `/input/<id>.in`
snapshot and writes `/output/<id>.out` as `{"ranked": [...]}`. It uses no
network, no clocks and no randomness; two runs over the same inputs produce
byte-identical outputs. Per-case runtime is a few tens of milliseconds,
far inside the 2-second cap. Fitted model weights ship as the text data
file `weights.json`, as the competition rules allow.

## The model

The snapshots are simulated, so the model is built from the simulator's
own structure, fitted on the kit's 12 labelled practice snapshots
(~2,300 eligible games, 68 breakouts) with leave-one-week-out
cross-validation:

- **Per-game breakout probability** — a regularised logistic model over
  growth-shape features: segment slopes of the 14 daily counts (first
  half vs second half, smoothed), the steady-growth floor
  `min(s1, s2)`, a late-spike gap `s2 − s1`, a 30-day projection of the
  steady slope against the remaining gap to 100,000 visits, the
  last-3-day level, favorites ratio and average session length as
  persistence terms, one-day spike share and peak decay, game age, and
  young-launch interactions. True breakouts grow *steadily* at a
  moderate rate; one-day spikes and late ramps mostly fade, and the
  features are built to tell those apart.
- **Week-type calibration** — platform drift (aggregate daily trend of
  established games, and of all games), the model's own raw probability
  mass and the fraction of steady growers estimate the week's expected
  breakout count λ (viral / normal / quiet / none). All probabilities
  are then shifted so they sum to λ. This is what makes a no-breakout
  week answer `[]` — worth real points, since any pick scores zero in
  such a week.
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
(each week's model fitted without that week):

| week | kind | breakouts | score |
|------|------|-----------|-------|
| p01 | quiet | 2 | 0.000 |
| p02 | quiet | 2 | 0.469 |
| p03 | quiet | 3 | 0.000 |
| p04 | normal | 5 | 0.509 |
| p05 | normal | 4 | 0.637 |
| p06 | normal | 7 | 0.311 |
| p07 | viral | 15 | 0.415 |
| p08 | viral | 14 | 0.801 |
| p09 | viral | 16 | 0.580 |
| p10 | none | 0 | 1.000 (empty list) |
| p11 | none | 0 | 1.000 (empty list) |
| p12 | none | 0 | 1.000 (empty list) |

Mean 0.56 against the competition's per-test bars of 0.2 / 0.4 / 0.6.
The two zero quiet weeks are the honest hard cases: their breakouts are
near-flat at snapshot time (the simulator deliberately includes late
risers that no snapshot feature can see). The shipped model is fitted
on all 12 weeks.

Scored on all 13 public examples with the shipped model (the fitted
weights see the practice weeks in-sample here, so this is a dev-phase
figure, not a generalisation estimate): **11 of 13 cases pass, 84 of
100 dev points** — the brief's example is answered exactly
(`["g114"]`), all three no-breakout weeks are answered with the empty
list, and the viral weeks score 0.50 / 0.80 / 0.57. The two misses are
the same hard quiet weeks (p01, p03). Two runs over all 13 inputs
produce byte-identical outputs; the slowest case takes ~0.07 s of the
2 s cap.

One scope note: the week-type calibration is a full-week model, fitted
on snapshots of 240–340 games. On a tiny snapshot (fewer than 30
eligible games, like the brief's short example format) there is no week
to type, so the program answers from the raw per-game probabilities
instead and only returns the empty list when every probability is
negligible.

## Files

- `main.py` — the entrypoint (all logic, stdlib only)
- `weights.json` — fitted logistic weights, feature normalisation and
  the week-calibration coefficients (text data file)
- `LICENSE` — MIT
