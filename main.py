#!/usr/bin/env python3
"""Undervisited Radar v1 — rank the next Roblox breakout from one snapshot.

Offline, deterministic, stdlib only. For each case mounted at /input/<id>.in
(one snapshot JSON) it writes /output/<id>.out as {"ranked": [...]} with at
most 10 eligible ids (visits < 25,000), surest first; an empty list is a
valid answer and is what the model returns for a no-breakout week.

Model (fitted on the kit's 12 labelled practice snapshots, leave-one-week-out
mean DCG score 0.56 against per-test bars of 0.2/0.4/0.6):
  * per-game breakout probability from a regularised logistic model over
    simulator-structure features: segment growth slopes (first vs second
    half of the 14 days, smoothed), the steady-growth floor min(s1, s2),
    a late-spike gap (s2 - s1), a 30-day projection of the steady slope
    against the gap to 100,000 visits, last-3-day level, favorites ratio
    and session length as persistence terms, spike share / peak decay,
    age and young-launch interactions;
  * a week-type calibration: platform drift of established games, drift of
    all games, the model's own raw probability mass and the fraction of
    steady growers estimate the week's expected breakout count lambda, and
    every probability is shifted so they sum to lambda (this is what makes
    quiet/none weeks answer short lists or the empty list);
  * list length by expected-score maximisation under the checker's
    DCG-like formula: expected gain of the top-k against the expected
    denominator from the Poisson-binomial distribution of the total
    breakout count, compared with P(no breakouts) for the empty list.
Fitted weights ship in weights.json (a text data file, as the rules allow).
No clocks, no randomness, no dict-order dependence: two runs byte-identical.
"""

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "weights.json"), "r", encoding="utf-8") as fh:
    W = json.load(fh)
MU = W["mu"]
SD = W["sd"]
COEF = W["w"]
BIAS = W["b"]
LAM = W["lam_coef"]

DISC = [1.0 / math.log2(i + 2) for i in range(10)]  # rank discounts, ranks 1..10
ELIGIBLE_MAX = 25000
TARGET = 100000


def seg_slope(dd, c=30.0):
    """Least-squares slope of log(count + c) over the segment."""
    m = len(dd)
    if m < 2:
        return 0.0
    mx = (m - 1) / 2.0
    ys = [math.log(x + c) for x in dd]
    my = sum(ys) / m
    sxx = 0.0
    sxy = 0.0
    for i, y in enumerate(ys):
        dx = i - mx
        sxx += dx * dx
        sxy += dx * (y - my)
    return sxy / sxx if sxx else 0.0


def game_features(g):
    d = [float(x) for x in g["daily_visits"]]
    n = len(d)
    v = float(g["visits"])
    half = n // 2
    s1 = seg_slope(d[:half])
    s2 = seg_slope(d[half:])
    s_all = seg_slope(d)
    s_min = min(s1, s2)
    l3 = sum(d[-3:]) / 3.0 if n >= 3 else (sum(d) / n if n else 0.0)
    f7 = sum(d[:7]) / min(7, n) if n else 0.0
    tot = sum(d)
    mxd = max(d) if d else 0.0
    favr = (float(g["favorites"]) / v) if v else 0.0
    sess = float(g["avg_session_min"])
    age = max(1.0, float(g["days_since_release"]))
    steady = max(-0.1, min(0.35, s_min))
    gf = math.exp(steady * 0.85)
    proj = l3 * (30.0 if abs(gf - 1.0) < 1e-9 else (gf ** 30 - 1.0) / (gf - 1.0))
    need = max(1.0, TARGET - v)
    nz = sum(1 for x in d if x > 0)
    young = 1.0 if age < 8 else 0.0
    return [
        math.log1p(l3),
        s_all,
        s1,
        s2,
        s_min,
        s2 - s1,
        math.log((proj + 1.0) / need),
        favr * 10.0,
        sess / 10.0,
        math.log(age),
        (mxd / tot) if tot else 0.0,
        (d[-1] + 1.0) / (mxd + 1.0) if n else 0.0,
        math.log((l3 + 1.0) / (f7 + 1.0)),
        (nz / n) if n else 0.0,
        steady * sess / 10.0,
        steady * 10.0 * favr,
        math.log((l3 * 30.0 + 1.0) / need),
        math.log1p(v),
        young,
        s2 * young,
        s_all * young,
        math.log((tot + 1.0) / (v + 1.0)),
        steady * math.log(age),
    ]


def drift(games, n):
    """Mean of last-3 daily totals over mean of first-3 daily totals."""
    if not games or n < 1:
        return 1.0
    first = sum(sum(g["daily_visits"][:3]) for g in games) / 3.0
    last = sum(sum(g["daily_visits"][-3:]) for g in games) / 3.0
    return (last / first) if first else 1.0


def solve_case(snapshot):
    games = snapshot["games"]
    n = len(games[0]["daily_visits"]) if games else 0
    est = [g for g in games if float(g["visits"]) >= ELIGIBLE_MAX]
    de = drift(est, n)
    da = drift(games, n)

    rows = []  # (id, logit, s_min)
    for g in games:
        if float(g["visits"]) >= ELIGIBLE_MAX:
            continue
        x = game_features(g) + [de, da]
        z = BIAS + sum(COEF[j] * (x[j] - MU[j]) / SD[j] for j in range(len(x)))
        rows.append((str(g["id"]), max(-30.0, min(30.0, z)), x[4]))
    if not rows:
        return []

    def probs(shift):
        return [1.0 / (1.0 + math.exp(-(z + shift))) for _, z, _ in rows]

    raw = probs(0.0)
    # The week-type calibration is a full-week model: it was fitted on
    # snapshots of 240-340 games (170-220 eligible). On a tiny snapshot
    # (like the brief's own short example) there is no week to type, so
    # the raw probabilities stand and the empty list is only chosen when
    # every probability is negligible.
    full_week = len(rows) >= 30
    if full_week:
        sump_raw = sum(raw)
        frac_steady = sum(1 for _, _, sm in rows if sm > 0.08) / len(rows)
        lam_in = [1.0, de, da, math.log(max(0.05, sump_raw)), frac_steady]
        lam = math.exp(sum(LAM[j] * lam_in[j] for j in range(5))) - 0.4
        lam = max(0.02, min(22.0, lam))

        # Shift all logits so the probabilities sum to the week's lambda.
        lo, hi = -8.0, 8.0
        for _ in range(50):
            mid = (lo + hi) / 2.0
            if sum(probs(mid)) < lam:
                lo = mid
            else:
                hi = mid
        ps = probs((lo + hi) / 2.0)
    else:
        ps = raw

    ranked = sorted(zip((r[0] for r in rows), ps), key=lambda t: (-t[1], t[0]))

    # Poisson-binomial distribution of the total breakout count (capped at 11).
    dist = [1.0] + [0.0] * 11
    for p in ps:
        nd = [0.0] * 12
        for t in range(12):
            nd[t] += dist[t] * (1.0 - p)
            nd[min(11, t + 1)] += dist[t] * p
        dist = nd

    def denom(k, t):
        return sum(DISC[: max(k, min(t, 10))])

    if full_week:
        best_e, best_k = dist[0], 0  # the empty list scores P(no breakouts)
    else:
        best_e, best_k = (dist[0] if max(ps) < 0.02 else -1.0), 0
    gain = 0.0
    for k in range(1, min(10, len(ranked)) + 1):
        gain += ranked[k - 1][1] * DISC[k - 1]
        eden = sum(dist[t] * denom(k, t) for t in range(12))
        e = gain / eden if eden else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [gid for gid, _ in ranked[:best_k]]


def validate(picks, snapshot):
    """Self-check before writing: eligible, unique, at most 10, else shrink."""
    visits = {str(g["id"]): float(g["visits"]) for g in snapshot["games"]}
    out, seen = [], set()
    for pid in picks:
        if pid in seen or pid not in visits or visits[pid] >= ELIGIBLE_MAX:
            continue
        seen.add(pid)
        out.append(pid)
        if len(out) == 10:
            break
    return out


def _resolve_out_dir(argv, in_dir):
    if len(argv) > 2 and not argv[2].endswith(".out"):
        return argv[2]
    if in_dir == "/input":
        return "/output"
    env_out = os.environ.get("MAKEFUN_OUTPUT_DIR")
    if env_out:
        return env_out
    return "/output"


def _process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = validate(solve_case(snapshot), snapshot)
    text = json.dumps({"ranked": picks}, separators=(",", ":"))
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    # 1. Single-file mode: argv[1] is an existing file.
    if len(argv) > 1 and os.path.isfile(argv[1]):
        in_path = argv[1]
        base = os.path.basename(in_path)
        out_name = (base[:-3] + ".out") if base.endswith(".in") else (base + ".out")
        if len(argv) > 2 and argv[2].endswith(".out"):
            out_path = argv[2]
        else:
            out_path = os.path.join(_resolve_out_dir(argv, in_path), out_name)
        _process_file(in_path, out_path)
        return 0
    # 2. Directory mode: resolve the input directory in priority order.
    if len(argv) > 1 and os.path.isdir(argv[1]):
        in_dir = argv[1]
    elif os.path.isdir("/input"):
        in_dir = "/input"
    elif os.environ.get("MAKEFUN_INPUT_DIR"):
        in_dir = os.environ["MAKEFUN_INPUT_DIR"]
    else:
        in_dir = "/input"
    if not os.path.isdir(in_dir):
        return 0
    # 3. Resolve the output directory.
    out_dir = _resolve_out_dir(argv, in_dir)
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        _process_file(os.path.join(in_dir, name),
                      os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
