"""Per-prompt scores, calibrated thresholds, and N80: prompts needed to flag a change in 80% of suites.

Usage:  imported by the runners and analyze.py
Inputs: reference tokens and logprobs, engine tokens and logprobs
Output: the four statistics exact, agree, margin and logprob (numpy only)
"""
import numpy as np

NS = (1, 2, 4, 8, 16, 32, 64)
STATS = ("exact", "agree", "margin", "logprob")
CLIP = 5.0


def margin(top_ids, top_lps, token, clip=CLIP):
    """Reference logprob gap between its best token and `token`; `clip` if outside the stored top-k."""
    hit = np.nonzero(np.asarray(top_ids) == token)[0]
    if len(hit) == 0:
        return clip
    lps = np.asarray(top_lps, float)
    return float(min(lps.max() - lps[hit[0]], clip))


def scores(ref_tokens, argmax, margins, ref_lp, engine_lp):
    """One prompt: lists over generated positions -> the four per-prompt statistics."""
    miss = np.asarray(argmax) != np.asarray(ref_tokens)
    delta = np.minimum(np.abs(np.asarray(engine_lp, float) - np.asarray(ref_lp, float)), CLIP)
    return dict(exact=float(miss.any()), agree=float(miss.mean()),
                margin=float(np.mean(margins)), logprob=float(delta.mean()))


def draws(n_pool, n, reps, rng):
    return rng.integers(0, n_pool, (reps, n))


def threshold(benign_cal, idx, alpha):
    """Max over benign configs of the (1-alpha) quantile of suite means, so each config holds alpha.

    'higher' keeps the quantile on an observed value; detection is strictly above it.
    """
    return max(float(np.quantile(x[idx].mean(1), 1 - alpha, method="higher")) for x in benign_cal)


def rate_above(x, idx, tau):
    return float((x[idx].mean(1) > tau).mean())


def n80(powers, ns=NS, target=0.8):
    """Smallest n from which power stays >= target; inf if censored."""
    best = float("inf")
    for n, p in zip(reversed(ns), reversed(powers)):
        if p < target:
            break
        best = n
    return best


def evaluate(cal, test, alpha=0.01, ns=NS, reps=4000, seed=0):
    """cal: {benign: scores[prompt]}; test: {condition: scores[prompt]}, benign names included.

    Returns {"n80": {condition: n}, "rate": {condition: [rate per n]}, "tau": [per n]}.
    For benign conditions the rate is the realised false-alarm rate.
    """
    rng = np.random.default_rng(seed)
    cal = [np.asarray(v, float) for v in cal.values()]
    test = {k: np.asarray(v, float) for k, v in test.items()}
    n_cal, n_test = len(cal[0]), len(next(iter(test.values())))
    if any(len(v) != n_cal for v in cal) or any(len(v) != n_test for v in test.values()):
        raise ValueError("conditions must share prompts")
    rate, taus = {k: [] for k in test}, []
    for n in ns:
        tau = threshold(cal, draws(n_cal, n, reps, rng), alpha)
        idx = draws(n_test, n, reps, rng)
        taus.append(tau)
        for k, v in test.items():
            rate[k].append(rate_above(v, idx, tau))
    return dict(n80={k: n80(r, ns) for k, r in rate.items()}, rate=rate, tau=taus)


def bootstrap_n80(cal, test, boot=500, seed=1, **kw):
    """Outer bootstrap over prompts, paired across conditions. Returns {condition: (lo, hi)}."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in test}
    for b in range(boot):
        i = rng.integers(0, len(next(iter(cal.values()))), len(next(iter(cal.values()))))
        j = rng.integers(0, len(next(iter(test.values()))), len(next(iter(test.values()))))
        r = evaluate({k: np.asarray(v)[i] for k, v in cal.items()},
                     {k: np.asarray(v)[j] for k, v in test.items()}, seed=seed + b + 1, **kw)
        for k, v in r["n80"].items():
            out[k].append(v)
    return {k: (float(np.quantile(v, 0.025, method="lower")), float(np.quantile(v, 0.975, method="higher")))
            for k, v in out.items()}
