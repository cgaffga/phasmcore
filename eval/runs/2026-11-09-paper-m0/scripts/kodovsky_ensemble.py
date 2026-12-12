"""Kodovsky's FLD ensemble (Kodovsky, Fridrich & Holub, "Ensemble classifiers for steganalysis
of digital media", IEEE TIFS 7(2), 2012), ported from the DDE Lab / Aletheia ensemble_training.m.

Faithful to the reference:
- base learner: Fisher linear discriminant on a random subspace of d_sub features, trained on
  a bootstrap sample drawn with replacement, the SAME rows for cover and stego (pairs);
  w = (Sigma_c + Sigma_s + 1e-10 I)^-1 (mu_s - mu_c) on the raw features (no scaling),
  features constant in both classes dropped (w = 0 there);
- threshold: the one that minimises FA + MD on the bootstrap sample, sign flip allowed;
- decision: majority vote of the base learners' sign(x.w - b);
- L automatic: stop when the moving average (kernel 5) of the out-of-bag (OOB) error over the
  last 50 learners varies by less than 0.005 (at least 25 learners, at most 500);
- d_sub automatic: the reference's search (grid 200, 400, 600, then refine/extend by the
  step, halving it, Eoob tolerance 0.02), keeping the ensemble with the lowest OOB error.

Campaign choices (stated in RESULTS): the score for AUC is the vote fraction in [-1, 1] plus a
1e-4 tie-break by the mean standardised projection; the rule threshold is 0 (majority vote).
detect.py runs the d_sub search on the first fold of the first seed and reuses that d_sub
(with automatic L) on the other folds and seeds.
"""
from __future__ import annotations

import numpy as np


class Ensemble:
    def __init__(self, learners, d_sub, oob, search):
        self.learners = learners          # list of (subspace, w, b, scale)
        self.d_sub = d_sub
        self.oob = oob
        self.search = search              # list of (d_sub, OOB error, L)

    @property
    def L(self) -> int:
        return len(self.learners)

    def score(self, X: np.ndarray) -> np.ndarray:
        votes = np.zeros(len(X))
        proj = np.zeros(len(X))
        for sub, w, b, sc in self.learners:
            p = X[:, sub].astype(np.float64) @ w - b
            votes += np.sign(p)
            proj += p / sc
        return votes / self.L + 1e-4 * np.tanh(proj / self.L)


def _fld(Xm: np.ndarray, Xp: np.ndarray):
    remove = (np.ptp(Xm, axis=0) == 0) & (np.ptp(Xp, axis=0) == 0) & (Xm[0] == Xp[0])
    muC, muS = Xm.mean(0), Xp.mean(0)
    xc = Xm - muC
    xs = Xp - muS
    sig = (xc.T @ xc) / len(Xm) + (xs.T @ xs) / len(Xp)
    keep = ~remove & ~np.isnan(sig).any(0)
    sig = sig[np.ix_(keep, keep)] + 1e-10 * np.eye(keep.sum())
    mu = (muS - muC)[keep]
    w = np.zeros(len(keep))
    counter = 0
    while True:
        try:
            w[keep] = np.linalg.solve(sig, mu)
            if np.isfinite(w).all():
                break
        except np.linalg.LinAlgError:
            pass
        counter = 1 if counter == 0 else counter * 5
        sig = sig + counter * np.finfo(float).eps * np.eye(len(sig))
    return w


def _threshold(P1: np.ndarray, P2: np.ndarray):
    """findThreshold.m: minimise FA + MD over cuts between sorted projections, sign flip allowed.
    Returns (b, sgn) with the reference's first-minimum tie order."""
    P = np.concatenate([P1, P2])
    L = np.concatenate([-np.ones(len(P1)), np.ones(len(P2))])
    ix = np.argsort(P, kind="mergesort")
    P, L = P[ix], L[ix]
    is_c = (L == -1)[:-1]
    n_c = len(P1)
    # after idTr (0-based) elements: FA = covers above, MD = stego at or below
    fa = n_c - np.cumsum(is_c)
    md = np.cumsum(~is_c)
    e1 = fa + md
    e2 = (len(P) - fa - md)          # FA2 + MD2 for the flipped decision
    inter = np.empty(2 * len(e1))
    inter[0::2], inter[1::2] = e1, e2
    best = int(np.argmin(inter))
    if inter[best] >= n_c:           # no cut beats the initial count (degenerate learner)
        return 0.5 * (P[0] + P[1]), 1
    i_opt, sgn = best // 2, (1 if best % 2 == 0 else -1)
    return sgn * 0.5 * (P[i_opt] + P[i_opt + 1]), sgn


def _train_fixed(Xc, Xs, d_sub, rng, L_max=500, L_min=25, L_memory=50, L_eps=0.005):
    n, d = Xc.shape
    votes_c = np.zeros(n)
    votes_s = np.zeros(n)
    learners, oob_y = [], []
    oob = 1.0
    for i in range(1, L_max + 1):
        sub = np.sort(rng.permutation(d)[:d_sub])
        SUB = rng.integers(0, n, n)
        ID = np.setdiff1d(np.arange(n), SUB)
        Xm = Xc[np.ix_(SUB, sub)].astype(np.float64)
        Xp = Xs[np.ix_(SUB, sub)].astype(np.float64)
        w = _fld(Xm, Xp)
        p1, p2 = Xm @ w, Xp @ w
        b, sgn = _threshold(p1, p2)
        if sgn == -1:
            w = -w
        scale = float(np.std(np.concatenate([p1, p2]) * sgn - b)) or 1.0
        learners.append((sub, w, b, scale))
        votes_c[ID] += np.sign(Xc[np.ix_(ID, sub)].astype(np.float64) @ w - b)
        votes_s[ID] += np.sign(Xs[np.ix_(ID, sub)].astype(np.float64) @ w - b)
        tc, ts = votes_c.copy(), votes_s.copy()
        tc[tc == 0] = rng.random((tc == 0).sum()) - 0.5
        ts[ts == 0] = rng.random((ts == 0).sum()) - 0.5
        oob = ((tc > 0).sum() + (ts < 0).sum()) / (2 * n)
        oob_y.append(oob)
        if i >= L_min:
            y = np.array(oob_y[-L_memory:])
            a = np.convolve(y, np.ones(5) / 5, mode="valid")
            if abs(a.max() - a.min()) < L_eps:
                break
    return learners, oob


def fit(Xc: np.ndarray, Xs: np.ndarray, seed: int, d_sub: int | None = None,
        step: int = 200, tol: float = 0.02) -> Ensemble:
    """d_sub None: the reference's automatic search; else a fixed d_sub (automatic L)."""
    rng = np.random.default_rng(seed)
    d = Xc.shape[1]
    if d_sub is not None:
        learners, oob = _train_fixed(Xc, Xs, min(d_sub, d), rng)
        return Ensemble(learners, min(d_sub, d), oob, [(min(d_sub, d), oob, len(learners))])
    step = min(step, d // 4) if d >= 10 else 1
    xs = [step, 2 * step, 3 * step]
    E = {}
    best = (2.0, None, None)
    search = []
    last = [xs[0]]                    # the d_sub evaluated last (MATLAB settings.d_sub)

    def run(k):
        nonlocal best
        learners, oob = _train_fixed(Xc, Xs, k, rng)
        E[k] = oob
        last[0] = k
        search.append((k, oob, len(learners)))
        if oob < best[0]:
            best = (oob, k, learners)

    while True:
        for k in xs:
            if k not in E:
                run(k)
        xs = sorted(E)
        errs = [E[k] for k in xs]
        mi = int(np.argmin(errs))
        emin = errs[mi]
        if step == 1 or emin == 0:
            break
        if mi == 0:
            step //= 2
            new = [xs[0] + s for s in (-step, step)]
        elif mi == len(xs) - 1:
            nxt = xs[-1] + step
            if nxt <= d and min(abs(nxt - x) for x in xs) > step / 2:
                new = [nxt]
            else:
                if emin / errs[-2] >= 1 - tol or errs[-2] - emin < 5e-3 or step < xs[mi] * 0.05:
                    break
                step //= 2
                new = [xs[-1] + s for s in (-step, step)] if xs[-1] + step <= d else [xs[-1] - step]
        elif (mi == len(xs) - 2 and last[0] + step <= d
              and min(abs(last[0] + step - x) for x in xs) > step / 2
              and not (errs[-1] > errs[-2] and errs[-1] > errs[-3])):
            new = [last[0] + step]
        else:
            around = (errs[mi - 1] + errs[mi + 1]) / 2
            if emin / around >= 1 - tol or around - emin < 5e-3 or step < xs[mi] * 0.05:
                break
            step //= 2
            new = [xs[mi] + s for s in (-step, step)]
        new = [k for k in new if 1 <= k <= d and k not in E]
        if not new or step < 1:
            break
        xs = sorted(set(xs) | set(new))
    oob, k, learners = best
    return Ensemble(learners, k, oob, search)
