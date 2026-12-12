"""Paper v3.1 intervals and corrections that are computed from stored detector results (claims sheet
status PENDING-CI; file names and layouts are those `eval/scripts/paper_sources.py` FUTURE expects).
Light: JSON and score-file reads, 1,000 bootstrap replicates; one thread. Run after the one-d_sub
re-run (queue_dsub_rerun.py), whose outputs (results/dsub_rule/, scores/dsub_rule/) it reads.

1. results/holm_primary.json (VI-SET-12 / -13): Holm correction over the primary comparisons the sheet
   declares (VI-SET-12): the three findings at 0.05 / 0.10 / 0.20, nine hypotheses:
     coding-<code>  Phasm vs same-cost J-UNIWARD (juni-same), DCTR+GFR, one d_sub
                    0.05 / 0.10 rj/dctrgfr10k_rule_<code>.json (FINAL), 0.20 dr/dctrgfr10k_sim_p2000.json
     si-<code>      exact side information vs plain at QF75 (X vs N), dr/m2_si75_{dctr,gfr}_<code>.json
     shadow-<code>  primary alone vs primary + one shadow (sh0 vs sh1); 0.20 dr/m3_dctrgfr_p2000.json
                    (DCTR+GFR, VI-M3-02), 0.10 / 0.05 dr/m3_{dctr,gfr}_<code>.json (VI-M3-03; no
                    DCTR+GFR run exists there)
   p-value per detector: two-sided p, Student t with 14 df, of z = mean / se_NB of the stored paired difference
   (ens.paired_vs_<ref>.<arm>.dauc: fold-level mean, Nadeau-Bengio corrected se), i.e. the same
   t(14) reference as the paper's NB intervals (mean +- 2.145 se; paper_sources.nb; decision 19). Where the sheet
   quotes two detectors for one hypothesis (si, shadow at 0.05 / 0.10: DCTR and GFR) the hypothesis
   is tested by the intersection-union rule: p = the larger of the two (the finding is claimed only
   if both detectors show it). Holm step-down over the nine at alpha 0.05. Very small p are kept on
   the log scale (log10_p, log10_p_holm); p / p_holm are 0.0 below 1e-300 (p_holm_display then
   says "< 1e-300"). `secondary` lists, for information only, the rest (Phasm - distortion-matched
   J-UNIWARD) at the three payloads with raw p and Holm over the extended family of twelve; it is not
   part of the declared family.
2. results/cl_share_ci.json (VI-CL-14): 95 % interval of the coding-loss share closed,
   share = 1 - rest / gap (gap = Phasm - juni-same, rest = Phasm - juni-dmatch, DCTR+GFR, one d_sub;
   0.05 / 0.10 rj/dctrgfr10k_rule_<code>.json, 0.20 dr/dctrgfr10k_sim_p2000.json). The paired fold-level
   AUC differences (15 = 5 folds x 3 seeds, recomputed from the stored held-out scores and checked
   against the JSON's means and NB se) give the NB-corrected covariance of (rest, gap):
   Sigma = S * (1/15 + n_test/n_train). `ci95` = delta method on it (share +- 2.145 se, t with 14 df); also stored:
   `ci95_fieller` (Fieller's interval for rest/gap on the same Sigma) and `ci95_boot` (image bootstrap
   percentile interval, campaign_stats' resampling, seed 7: the resamples behind the JSON's own CIs;
   the image bootstrap understates uncertainty, VI-SET-08).
3. results/sca_did.json (VI-M1-09): SCA-GFR's extra gain against Phasm vs against same-cost J-UNIWARD,
   did = [AUC_SCA(phasm) - AUC_GFR(phasm)] - [AUC_SCA(juni-same) - AUC_GFR(juni-same)], both detectors
   under the one-d_sub rule (dr/sca10k_<code>.json, dr/gfr10k_sim_<code>.json). The two runs share
   names and therefore folds (checked), so did is formed per (seed, fold) and gets the NB-corrected
   interval (mean +- 2.145 se, t with 14 df); `ci95_boot` = image bootstrap with one resample applied to all four
   score sets. did_juni_pub: the same against the published J-UNIWARD code.

An output is written only when every input it needs exists; otherwise the missing inputs are printed
and the file is left alone (the paper keeps \\TBD). --dry-run reads the per-arm interim files instead
(rj/ and scores/ in place of dr/), writes to the scratch dir, and is only a code check.
  nice -n 19 <eval venv python> -I scripts/paper_ci.py [--only holm,share,sca] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import campaign_stats as cs  # noqa: E402

RUN = HERE.parent
RES, SCO = RUN / "results", RUN / "scores"
SCRATCH = Path("/Volumes/EXTDISK/tmp/phasm-marketing/paper-pending")
CODES = ("p0500", "p1000", "p2000")
RATE = {"p0500": 0.05, "p1000": 0.10, "p2000": 0.20}
Q95 = 2.1447866879169273  # Student t, 0.975 quantile, 14 df (15 fold-level differences; Nadeau & Bengio 2003);
#   decision 19 (maintainer 2026-12-11): replaces the normal 1.96
DRY = False


def src(short: str) -> tuple[Path, Path]:
    """(result JSON, score dir) of a short name rj/<x> or dr/<x>; dry run: dr/ -> rj/."""
    if DRY and short.startswith("dr/"):
        short = "rj/" + short[3:]
    if short.startswith("dr/"):
        return RES / "dsub_rule" / f"{short[3:]}.json", SCO / "dsub_rule" / short[3:]
    return RES / f"{short[3:]}.json", SCO / short[3:]


def short_of(short: str) -> str:
    return ("rj/" + short[3:]) if (DRY and short.startswith("dr/")) else short


def paired(short: str, ref: str, arm: str) -> dict:
    d = json.loads(src(short)[0].read_text())
    m = "ens" if "ens" in d else next(k for k in ("xgb", "fld") if k in d)
    return d[m][f"paired_vs_{ref}"][arm]["dauc"]


def log10_p_two_sided(z: float) -> float:
    """log10 of the two-sided p of the NB statistic under Student t with 14 df (decision 19)."""
    from scipy.stats import t as student_t
    return float((math.log(2.0) + student_t.logsf(abs(z), 14)) / math.log(10.0))


def pval(lg: float) -> float:
    return float(10.0 ** lg) if lg > -300 else 0.0


def disp(lg: float) -> str:
    return f"{10.0 ** lg:.2g}" if lg > -300 else "< 1e-300"


# ------------------------------------------------------------------------------------------ Holm
PRIMARY = {
    "coding": ("Phasm vs same-cost J-UNIWARD (DCTR+GFR, one d_sub); estimate = AUC(Phasm) - AUC(juni-same)", -1,
               {"p0500": [("DCTR+GFR", "rj/dctrgfr10k_rule_p0500", "phasm", "juni-same")],
                "p1000": [("DCTR+GFR", "rj/dctrgfr10k_rule_p1000", "phasm", "juni-same")],
                "p2000": [("DCTR+GFR", "dr/dctrgfr10k_sim_p2000", "phasm", "juni-same")]}),
    "si": ("exact side information vs plain, QF75 writer covers; estimate = AUC(exact SI) - AUC(plain)", 1,
           {c: [("DCTR", f"dr/m2_si75_dctr_{c}", "N", "X"), ("GFR", f"dr/m2_si75_gfr_{c}", "N", "X")] for c in CODES}),
    "shadow": ("primary alone vs primary + one shadow (same total payload); estimate = AUC(+ one shadow) - AUC(alone)", 1,
               {"p0500": [("DCTR", "dr/m3_dctr_p0500", "sh0", "sh1"), ("GFR", "dr/m3_gfr_p0500", "sh0", "sh1")],
                "p1000": [("DCTR", "dr/m3_dctr_p1000", "sh0", "sh1"), ("GFR", "dr/m3_gfr_p1000", "sh0", "sh1")],
                "p2000": [("DCTR+GFR", "dr/m3_dctrgfr_p2000", "sh0", "sh1")]}),
}
SECONDARY = {"rest": ("Phasm vs J-UNIWARD at Phasm's distortion (the rest); estimate = AUC(Phasm) - AUC(juni-dmatch)", -1,
                      {c: [("DCTR+GFR", PRIMARY["coding"][2][c][0][1], "phasm", "juni-dmatch")] for c in CODES})}


def holm(entries: dict[str, dict]) -> None:
    """Holm step-down on log10 p (in place): log10_p_holm, p_holm, reject."""
    keys = sorted(entries, key=lambda k: entries[k]["log10_p"])
    m, run = len(keys), -math.inf
    for i, k in enumerate(keys):
        adj = min(0.0, math.log10(m - i) + entries[k]["log10_p"])
        run = max(run, adj)
        e = entries[k]
        e.update(holm_rank=i + 1, holm_factor=m - i, log10_p_holm=run, p_holm=pval(run), p_holm_display=disp(run),
                 reject=bool(run <= math.log10(0.05)))


def comparison(fnd: str, spec, code: str) -> dict:
    text, sign, per = spec
    dets = []
    for det, short, ref, arm in per[code]:
        dd = paired(short, ref, arm)
        mean, se = float(dd["mean"]), float(dd["se_nadeau_bengio"])
        z = mean / se
        lg = log10_p_two_sided(z)
        dets.append({"detector": det, "src": f"{short_of(short)}.json:ens.paired_vs_{ref}.{arm}.dauc",
                     "dauc_stored": mean, "estimate": sign * mean, "se_nb": se,
                     "ci95_nb": sorted([sign * (mean - Q95 * se), sign * (mean + Q95 * se)]),
                     "z": sign * z, "log10_p": lg, "p": pval(lg)})
    use = max(dets, key=lambda x: x["log10_p"])  # intersection-union: the larger p
    return {"finding": fnd, "payload": RATE[code], "hypothesis": text, "detectors": dets,
            "rule": "intersection-union (larger p of the detectors)" if len(dets) > 1 else "single detector",
            "p_from": use["detector"], "estimate": use["estimate"], "z": use["z"], "log10_p": use["log10_p"],
            "p": use["p"], "p_display": disp(use["log10_p"])}


def do_holm(out: Path) -> bool:
    need = [src(s)[0] for spec in list(PRIMARY.values()) + list(SECONDARY.values()) for c in CODES for _, s, _, _ in spec[2][c]]
    miss = [str(p) for p in need if not p.exists()]
    if miss:
        print("holm: inputs missing, not written:\n  " + "\n  ".join(miss))
        return False
    comps = {f"{f}-{c}": comparison(f, spec, c) for f, spec in PRIMARY.items() for c in CODES}
    holm(comps)
    sec = {f"rest-{c}": comparison("rest", SECONDARY["rest"], c) for c in CODES}
    ext = {**{k: dict(v) for k, v in comps.items()}, **{k: dict(v) for k, v in sec.items()}}
    holm(ext)
    for k in sec:
        sec[k]["extended_family_of_12"] = {x: ext[k][x] for x in ("log10_p_holm", "p_holm", "p_holm_display", "reject")}
    res = {"method": "Holm step-down, alpha 0.05, over the nine primary comparisons of claims VI-SET-12; per detector "
                     "two-sided p (Student t, 14 df) of z = dauc.mean / dauc.se_nadeau_bengio (the NB statistic of the stored paired "
                     "difference; the paper's NB intervals use the same t(14) reference); two detectors for one "
                     "hypothesis: intersection-union (larger p).",
           "alpha": 0.05, "family": list(comps), "m": len(comps), "dry_run": DRY,
           "comparisons": comps, "secondary": sec,
           "n_rejected": sum(c["reject"] for c in comps.values())}
    out.write_text(json.dumps(res, indent=1) + "\n")
    for k, c in comps.items():
        print(f"holm {k}: est {c['estimate']:+.4f} z {c['z']:+.1f} p {c['p_display']} p_holm {c['p_holm_display']} "
              f"reject {c['reject']} ({c['p_from']})")
    for k, c in sec.items():
        print(f"  secondary {k}: est {c['estimate']:+.4f} z {c['z']:+.2f} p {c['p_display']} "
              f"(Holm in 12: {c['extended_family_of_12']['p_holm_display']})")
    print(f"wrote {out}")
    return True


# ------------------------------------------------------------------------------- fold-level tools
def fold_tables(short: str, arms: list[str], names_ref=None):
    """Per arm: campaign_stats fold table (15 rows, fixed fold order) and the per-seed arrays."""
    sdir = src(short)[1]
    names, first = cs.load(sdir / f"ens_{arms[0]}.npz", names_ref)
    data = {arms[0]: first}
    for a in arms[1:]:
        _, data[a] = cs.load(sdir / f"ens_{a}.npz", names)
    tabs = {a: cs.fold_table(data[a], cs.RULE["ens"]) for a in arms}
    return names, data, tabs


def fold_auc(tab) -> np.ndarray:
    return np.array([r["auc"] for r in tab])


def nb_factor(tab) -> float:
    nt = int(np.mean([r["n_test"] for r in tab]))
    ntr = float(np.mean([r["n_train"] for r in tab]))
    return 1 / len(tab) + nt / ntr


def boot_aucs(data: dict, tabs: dict, arms: list[str], n_img: int, n_boot: int = 1000, seed: int = 7) -> np.ndarray:
    """(n_boot, len(arms)) image-bootstrap AUCs, campaign_stats.summarize's resampling (one resample for all)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_boot, len(arms)))
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_img, n_img), minlength=n_img)
        for j, a in enumerate(arms):
            out[b, j] = cs.replicate(data[a], tabs[a], counts, cs.RULE["ens"])[0]
    return out


# ----------------------------------------------------------------------------------- share closed
SHARE_SRC = {"p0500": "rj/dctrgfr10k_rule_p0500", "p1000": "rj/dctrgfr10k_rule_p1000", "p2000": "dr/dctrgfr10k_sim_p2000"}


def do_share(out: Path, n_boot: int) -> bool:
    miss = [str(p) for c in CODES for p in src(SHARE_SRC[c]) if not p.exists()]
    if miss:
        print("share: inputs missing, not written:\n  " + "\n  ".join(miss))
        return False
    res = {"method": "share = 1 - rest/gap, gap = AUC(Phasm) - AUC(juni-same), rest = AUC(Phasm) - AUC(juni-dmatch), "
                     "DCTR+GFR, one d_sub; means = fold-level means (as the stored dauc); ci95 = delta method on the "
                     "Nadeau-Bengio covariance of the 15 paired fold-level (rest, gap), S*(1/15 + n_test/n_train), "
                     "t(14) 95 %; ci95_fieller = Fieller on the same covariance; ci95_boot = image bootstrap percentile "
                     "(campaign_stats resampling, seed 7)", "dry_run": DRY}
    for c in CODES:
        short = SHARE_SRC[c]
        arms = ["phasm", "juni-same", "juni-dmatch"]
        names, data, tabs = fold_tables(short, arms)
        a = {k: fold_auc(tabs[k]) for k in arms}
        G, R = a["phasm"] - a["juni-same"], a["phasm"] - a["juni-dmatch"]
        f = nb_factor(tabs["phasm"])
        ds, dd = paired(short, "phasm", "juni-same"), paired(short, "phasm", "juni-dmatch")
        assert abs(-G.mean() - ds["mean"]) < 1e-12 and abs(-R.mean() - dd["mean"]) < 1e-12, f"{short}: fold means differ"
        assert abs(math.sqrt(G.var(ddof=1) * f) - ds["se_nadeau_bengio"]) < 1e-12, f"{short}: NB se differs"
        S = np.cov(np.vstack([R, G]), ddof=1) * f
        g, r = G.mean(), R.mean()
        share = 1 - r / g
        grad = np.array([-1 / g, r / g ** 2])
        se = float(math.sqrt(grad @ S @ grad))
        # Fieller for theta = r/g: (r - theta g)^2 <= z^2 (S_rr - 2 theta S_rg + theta^2 S_gg)
        z2 = Q95 ** 2
        qa, qb, qc = g * g - z2 * S[1, 1], -2 * (r * g - z2 * S[0, 1]), r * r - z2 * S[0, 0]
        disc = qb * qb - 4 * qa * qc
        if qa > 0 and disc > 0:
            t1, t2 = sorted([(-qb - math.sqrt(disc)) / (2 * qa), (-qb + math.sqrt(disc)) / (2 * qa)])
            fieller = [float(1 - t2), float(1 - t1)]
        else:
            fieller = None
        bt = boot_aucs(data, tabs, arms, len(names), n_boot)
        sb = 1 - (bt[:, 0] - bt[:, 2]) / (bt[:, 0] - bt[:, 1])
        res[c] = {"payload": RATE[c], "src": f"{short_of(short)}.json", "scores": str(src(short)[1]), "n_images": len(names),
                  "share": float(share), "se_delta_nb": se, "ci95": [float(share - Q95 * se), float(share + Q95 * se)],
                  "ci95_fieller": fieller, "ci95_boot": [float(np.percentile(sb, 2.5)), float(np.percentile(sb, 97.5))],
                  "gap": {"mean": float(g), "se_nb": float(math.sqrt(S[1, 1])),
                          "ci95_nb": [float(g - Q95 * math.sqrt(S[1, 1])), float(g + Q95 * math.sqrt(S[1, 1]))]},
                  "rest": {"mean": float(r), "se_nb": float(math.sqrt(S[0, 0])),
                           "ci95_nb": [float(r - Q95 * math.sqrt(S[0, 0])), float(r + Q95 * math.sqrt(S[0, 0]))]},
                  "corr_rest_gap_folds": float(np.corrcoef(R, G)[0, 1]), "nb_factor": f}
        print(f"share {c}: {share:.3f} delta [{res[c]['ci95'][0]:.3f}, {res[c]['ci95'][1]:.3f}] "
              f"fieller {[round(x, 3) for x in fieller] if fieller else None} boot [{res[c]['ci95_boot'][0]:.3f}, "
              f"{res[c]['ci95_boot'][1]:.3f}]  gap {g:+.4f} rest {r:+.4f}")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")
    return True


# ------------------------------------------------------------------------------------- SCA DiD
def do_sca(out: Path, n_boot: int) -> bool:
    miss = [str(p) for c in CODES for s in (f"dr/sca10k_{c}", f"dr/gfr10k_sim_{c}") for p in src(s) if not p.exists()]
    if miss:
        print("sca: inputs missing, not written:\n  " + "\n  ".join(miss))
        return False
    res = {"method": "did = [AUC_SCA-GFR(phasm) - AUC_GFR(phasm)] - [AUC_SCA-GFR(juni-same) - AUC_GFR(juni-same)], "
                     "per (seed, fold) on the shared folds of the two runs (one d_sub each), mean over the 15; ci95 = "
                     "mean +- t(0.975, 14) Nadeau-Bengio se; ci95_boot = image bootstrap (one resample for all four score sets, "
                     "seed 7). Positive: the cost-aware attacker gains more against Phasm.", "dry_run": DRY}
    arms = ["phasm", "juni-same", "juni-pub"]
    for c in CODES:
        nS, dS, tS = fold_tables(f"dr/sca10k_{c}", arms)
        nG, dG, tG = fold_tables(f"dr/gfr10k_sim_{c}", arms, nS)
        assert list(nS) == list(nG), f"{c}: SCA and GFR names differ"
        for a in arms:
            for s in cs.SEEDS:
                assert (dS[a][s][0] == dG[a][s][0]).all(), f"{c} {a} seed {s}: folds differ between SCA and GFR"
        sca = {a: fold_auc(tS[a]) for a in arms}
        gfr = {a: fold_auc(tG[a]) for a in arms}
        gjs, sjs = json.loads(src(f"dr/gfr10k_sim_{c}")[0].read_text()), json.loads(src(f"dr/sca10k_{c}")[0].read_text())
        for a in arms:
            assert abs(gfr[a].mean() - gjs["ens"][a]["auc"]["mean"]) < 1e-12 and abs(sca[a].mean() - sjs["ens"][a]["auc"]["mean"]) < 1e-12
        f = nb_factor(tS["phasm"])
        gain = {a: sca[a] - gfr[a] for a in arms}
        e = {"payload": RATE[c], "src_sca": f"{short_of('dr/sca10k_' + c)}.json", "src_gfr": f"{short_of('dr/gfr10k_sim_' + c)}.json",
             "n_images": len(nS), "nb_factor": f,
             "gain": {a: {"mean": float(gain[a].mean()), "sca_auc": float(sca[a].mean()), "gfr_auc": float(gfr[a].mean())} for a in arms}}
        bS = boot_aucs(dS, tS, arms, len(nS), n_boot)
        bG = boot_aucs(dG, tG, arms, len(nS), n_boot)  # same seed and n: the same image resamples as bS
        for other, key in (("juni-same", ""), ("juni-pub", "_juni_pub")):
            v = gain["phasm"] - gain[other]
            se = float(math.sqrt(v.var(ddof=1) * f))
            j = arms.index(other)
            bd = (bS[:, 0] - bG[:, 0]) - (bS[:, j] - bG[:, j])
            e["did" + key] = float(v.mean())
            e["se_nb" + key] = se
            e["ci95" + key] = [float(v.mean() - Q95 * se), float(v.mean() + Q95 * se)]
            e["ci95_boot" + key] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
        res[c] = e
        print(f"sca {c}: did {e['did']:+.4f} NB [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}] boot [{e['ci95_boot'][0]:+.4f}, "
              f"{e['ci95_boot'][1]:+.4f}]; vs juni-pub {e['did_juni_pub']:+.4f} [{e['ci95_juni_pub'][0]:+.4f}, "
              f"{e['ci95_juni_pub'][1]:+.4f}]; gains {', '.join(f'{a} {e['gain'][a]['mean']:+.4f}' for a in arms)}")
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {out}")
    return True


def main() -> int:
    global DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="holm,share,sca")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    DRY = a.dry_run
    od = SCRATCH / "paper_ci_dry" if DRY else RES
    od.mkdir(parents=True, exist_ok=True)
    ok = True
    sel = a.only.split(",")
    if "holm" in sel:
        ok &= do_holm(od / "holm_primary.json")
    if "share" in sel:
        ok &= do_share(od / "cl_share_ci.json", a.boot)
    if "sca" in sel:
        ok &= do_sca(od / "sca_did.json", a.boot)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
