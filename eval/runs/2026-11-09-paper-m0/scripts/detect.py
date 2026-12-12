"""Paired cover-vs-stego detectors on precomputed features, for the paper campaign
(plan P4 statistics, P5 per-image scores). Successor of paired_detect.py
(/Volumes/EXTDISK/tmp/phasm-ghost-v3/scripts/paired_detect.py): same models, same
settings, same fold assignment, but any number of arms, and every held-out score
is written to disk. Statistics come from campaign_stats.py (see there).

Usage:
  detect.py --out <result.json> --scores <dir> --cover <cover feature dir>
            --arm <name>=<stego feature dir> [--arm ...] [--models fld,xgb]
            [--boot 1000] [--null] [--ens-dsub N] [--ens-dsub-rule ref|arm]

Feature dirs hold <name>.npy per image. All arms are restricted to the same names
and use the SAME folds (sha256(name|seed) % 5) for each of 3 seeds, so differences
between arms are paired. The first arm is the reference for the paired differences.
--null adds an arm "null" (the first arm's features with cover/stego swapped at random
per image before training): a pipeline check whose AUC must sit at 0.5 and P_E at 0.5.

Models (xgb and fld unchanged from paired_detect.py):
  xgb: depth 4, lr 0.1, 300 trees, hist;  fld: FLD ensemble L=33, d_sub=600, bag 0.5 (shrinkage
  LDA on standardised features, mean decision value: the lite-feature detector);
  ens: Kodovsky's FLD ensemble as published (kodovsky_ensemble.py, automatic d_sub and L,
  majority vote), for the full DCTR / GFR / SCA-GFR features (--cols selects a slice);
  mlp (added 2026-12-08, plan M4: "an MLP on hand-crafted features, the strongest attacker in May"):
  the May attacker unchanged (eval/detectors/train_mlp_handcrafted.py): standardised features ->
  512 -> 128 -> 64 -> 1 with BatchNorm, GELU, dropout 0.3; AdamW lr 1e-3, weight decay 1e-4, cosine
  over 80 epochs, batch 32, BCE; torch seed = seed * 10 + fold; device from env MLP_DEVICE (cpu |
  mps; default cpu: about 76 min per fit on the shared CPU, minutes on mps, so run it in the GPU
  lane); score = logit (rule 0).
  d_sub rule (model ens; RESULTS.md §13, maintainer form 2026-12-01):
    --ens-dsub-rule ref (default since 2026-12-01): d_sub is searched once, on the first fold of
      the first seed of the reference arm (the first --arm), and every arm, the reference's
      other 14 fits included, is fitted at that d_sub. The reference arm's scores are those of
      the old per-arm rule; the other arms differ only by their d_sub.
    --ens-dsub-rule arm: the rule of every result before 2026-12-01: each arm searches its own
      d_sub (first fold of the first seed) and reuses it for its other 14 fits.
    --ens-dsub N fixes d_sub = N for every arm and fit (no search; L stays automatic): the
      sensitivity check of RESULTS.md §13. It overrides the rule.
Scores: <scores>/<model>_<arm>.npz with names, seed, fold, s_cover, s_stego (one row per
image per seed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import campaign_stats as cs  # noqa: E402

SEEDS = cs.SEEDS


def fld_ensemble(Xtr, ytr, Xte, seed, L=33, d_sub=600, bag=0.5):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    rng = np.random.default_rng(seed)
    n, d = Xtr.shape
    votes = np.zeros(len(Xte))
    for _ in range(L):
        cols = rng.choice(d, size=min(d_sub, d), replace=False)
        rows = rng.choice(n, size=int(bag * n), replace=False)
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
        clf.fit(Xtr[np.ix_(rows, cols)], ytr[rows])
        votes += clf.decision_function(Xte[:, cols])
    return votes / L


def folds(names, seed):
    keys = np.array([int(hashlib.sha256(f"{x}|{seed}".encode()).hexdigest()[:8], 16) for x in names])
    f = np.empty(len(names), int)
    f[np.argsort(keys)] = np.arange(len(names)) % 5
    return f


ENS_DIAG: dict = {}  # model "ens": per-fit d_sub, L, OOB error and the d_sub search


def mlp_fit_score(Xtr, ytr, Xte, seed, epochs=80, batch_size=32, lr=1e-3):
    """The May hand-crafted-feature MLP (eval/detectors/train_mlp_handcrafted.py train_fold), on the CPU."""
    import torch
    from torch import nn
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    dev = torch.device(os.environ.get("MLP_DEVICE", "cpu"))
    torch.manual_seed(seed)
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-7
    layers, prev = [], Xtr.shape[1]
    for h in (512, 128, 64):
        layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.GELU(), nn.Dropout(0.3)]
        prev = h
    layers.append(nn.Linear(prev, 1))
    net = nn.Sequential(*layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(((Xtr - mu) / sd).astype(np.float32)).to(dev)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(dev)
    n = len(xt)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:  # BatchNorm needs two rows
                continue
            loss = loss_fn(net(xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(((Xte - mu) / sd).astype(np.float32)).to(dev)
        return net(x).squeeze(-1).float().cpu().numpy().astype(np.float64)


def run_arm(Xc, Xs, names, model, label="", ens_dsub=None):
    """Held-out scores for every image and seed: (seed, fold, image index, s_cover, s_stego).
    "ens" = Kodovsky's FLD ensemble (kodovsky_ensemble.py): d_sub searched on the first fold of
    the first seed, then reused with automatic L on the other 14 fits; ens_dsub fixes it for all 15."""
    if model != "ens":
        Xc, Xs = Xc.astype(np.float64), Xs.astype(np.float64)
    diag = ENS_DIAG.setdefault(label, [])
    rows_seed, rows_fold, sc_all, ss_all, idx_all = [], [], [], [], []
    for seed in SEEDS:
        fold = folds(names, seed)
        for k in range(5):
            tr, te = fold != k, fold == k
            Xtr = np.vstack([Xc[tr], Xs[tr]])
            ytr = np.r_[np.zeros(tr.sum()), np.ones(tr.sum())]
            Xte = np.vstack([Xc[te], Xs[te]])
            if model == "ens":
                import kodovsky_ensemble as ke
                m = ke.fit(Xc[tr], Xs[tr], seed=seed * 10 + k, d_sub=ens_dsub)
                ens_dsub = ens_dsub or m.d_sub
                diag.append({"seed": seed, "fold": k, "d_sub": m.d_sub, "L": m.L, "oob": m.oob,
                             "search": m.search})
                print(f"  ens {label} seed {seed} fold {k}: d_sub {m.d_sub} L {m.L} OOB {m.oob:.4f}",
                      flush=True)
                s = m.score(Xte)
            elif model == "mlp":
                s = mlp_fit_score(Xtr, ytr, Xte, seed * 10 + k)
            elif model == "xgb":
                from xgboost import XGBClassifier
                clf = XGBClassifier(max_depth=4, learning_rate=0.1, n_estimators=300, tree_method="hist",
                                    n_jobs=int(os.environ.get("XGB_JOBS", "4")), random_state=seed + k,
                                    eval_metric="logloss")
                clf.fit(Xtr, ytr)
                s = clf.predict_proba(Xte)[:, 1]
            else:
                mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
                s = fld_ensemble((Xtr - mu) / sd, ytr, (Xte - mu) / sd, seed + k)
            n_te = te.sum()
            sc_all.append(s[:n_te])
            ss_all.append(s[n_te:])
            idx_all.append(np.where(te)[0])
            rows_seed.append(np.full(n_te, seed))
            rows_fold.append(np.full(n_te, k))
    return (np.concatenate(rows_seed), np.concatenate(rows_fold), np.concatenate(idx_all),
            np.concatenate(sc_all), np.concatenate(ss_all))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scores", required=True, type=Path)
    ap.add_argument("--cover", required=True, type=Path)
    ap.add_argument("--arm", required=True, action="append")
    ap.add_argument("--models", default="fld,xgb")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--null", action="store_true")
    ap.add_argument("--cols", default=None, help="feature slice a:b (e.g. 0:8000 = DCTR of rich_jpeg_features)")
    ap.add_argument("--ens-dsub", type=int, default=None,
                    help="model ens: fixed d_sub for every arm and fit (overrides --ens-dsub-rule)")
    ap.add_argument("--ens-dsub-rule", choices=("ref", "arm"), default="ref",
                    help="model ens: ref = search d_sub once on the reference arm, fit every arm at it "
                         "(default since 2026-12-01); arm = search per arm (results before 2026-12-01)")
    ap.add_argument("--names", type=Path, default=None,
                    help="restrict to these image names (one per line), e.g. to pair separate runs")
    a = ap.parse_args()
    sl = slice(*[int(v) if v else None for v in a.cols.split(":")]) if a.cols else slice(None)
    arms = [x.split("=", 1) for x in a.arm]
    names = {p.stem for p in a.cover.glob("*.npy")}
    for _, d in arms:
        names &= {p.stem for p in Path(d).glob("*.npy")}
    if a.names:
        names &= {ln.strip() for ln in a.names.read_text().splitlines() if ln.strip()}
    names = sorted(names)
    Xc = np.stack([np.load(a.cover / f"{n}.npy")[sl] for n in names]).astype(np.float32)
    X = {lab: (Xc, np.stack([np.load(Path(d) / f"{n}.npy")[sl] for n in names]).astype(np.float32))
         for lab, d in arms}
    order = [lab for lab, _ in arms]
    if a.null:
        swap = np.random.default_rng(424242).random(len(names)) < 0.5
        c0, s0 = X[order[0]]
        X["null"] = (np.where(swap[:, None], s0, c0), np.where(swap[:, None], c0, s0))
        order.append("null")
    a.scores.mkdir(parents=True, exist_ok=True)
    res = {"n_pairs": len(names), "arms": order, "reference": order[0], "seeds": list(SEEDS)}
    for model in a.models.split(","):
        per = {}
        dsub = a.ens_dsub
        for lab in order:
            seed, fold, idx, sc, ss = run_arm(*X[lab], names, model, label=f"{model}_{lab}", ens_dsub=dsub)
            if model == "ens" and dsub is None and a.ens_dsub_rule == "ref":
                dsub = ENS_DIAG[f"{model}_{lab}"][0]["d_sub"]  # the reference arm's search, for all
                res["ens_dsub_ref"] = dsub
            path = a.scores / f"{model}_{lab}.npz"
            np.savez(path, names=np.array(names)[idx], seed=seed, fold=fold, s_cover=sc, s_stego=ss)
            _, per[lab] = cs.load(path, np.array(names))
        r = cs.summarize(per, cs.RULE[model], a.boot)
        res[model] = r
        for lab in order:
            print(cs.line(a.out.stem, model, lab, r[lab]), flush=True)
        for lab, p in r["paired_vs_" + order[0]].items():
            print(f"  {model} {lab} - {order[0]}: dAUC {p['dauc']['mean']:+.4f} "
                  f"[{p['dauc']['ci95'][0]:+.4f}, {p['dauc']['ci95'][1]:+.4f}]  dP_E {p['dpe']['mean']:+.4f} "
                  f"[{p['dpe']['ci95'][0]:+.4f}, {p['dpe']['ci95'][1]:+.4f}]", flush=True)
    if ENS_DIAG:
        res["ens_fits"] = {k: v for k, v in ENS_DIAG.items() if v}
    if a.cols:
        res["cols"] = a.cols
    if a.ens_dsub:
        res["ens_dsub_fixed"] = a.ens_dsub
    if "ens" in a.models.split(","):
        res["ens_dsub_rule"] = "fixed" if a.ens_dsub else a.ens_dsub_rule
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
