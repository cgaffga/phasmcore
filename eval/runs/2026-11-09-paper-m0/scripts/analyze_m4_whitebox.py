"""Paper campaign M4, informed white-box coercer: AUCs and checks from the per-image TSVs that
run_m4_whitebox.py writes (<run>/per_image/<arm>.tsv). Design: DESIGN.md next to this file.

For every shadow size and arm pair (sh0 vs sh1, sh1 vs sh2, sh2 vs sh3; the arm with fewer shadows
is the negative class) and every statistic: the unpaired AUC with its orientation fixed a priori
(larger = more shadows), a 95 % bootstrap CI (images resampled, campaign_stats.auc_boot: one
resample of the image set per replicate, the m^2 - m same-image comparisons dropped), and the
paired mean difference (pos - neg) with its bootstrap CI. The paired difference is NOT available
to a coercer (one image); it is the most sensitive check that a statistic moves at all.

Groups of statistics (the JSON keeps them apart):
  attack    what the coercer computes from (stego, surrendered passphrase): S1 (exact equality
            count), S2u / S2wa / S2wb and their z-scores.
  keyfree   no key needed: container bytes (equality), file size.
  artifact  the shadows' direction coin derived from the PRIMARY frame's salt: valid only because
            the M4 generator gives every layer the same salt (PHASM_DETERMINISTIC_SEED); NOT an
            attack on production images. Positive control of the histogram-split machinery.
  oracle    uses the cover or the encoder's own stats: upper bounds and construction checks.

Usage: analyze_m4_whitebox.py <run dir> [--boot 1000] [--seed 7]
Writes <run>/auc.json and prints a table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SCRIPTS = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
sys.path.insert(0, str(SCRIPTS))
from campaign_stats import auc, auc_boot  # noqa: E402

SETS = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/sets")
SIZES = ("b64", "s0250", "s0500", "s1000")


def name_key(s: str):
    return (len(s), s)


def load_tsv(f: Path) -> dict[str, dict[str, str]]:
    lines = f.read_text().splitlines()
    h = lines[0].split("\t")
    out = {}
    for ln in lines[1:]:
        if not ln or ln.startswith("name\t"):
            continue
        r = dict(zip(h, ln.split("\t")))
        out[r["name"]] = r
    return out


def fnum(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def ratio(a: str, b: str) -> float:
    x, y = fnum(a), fnum(b)
    return x / y if y and not math.isnan(y) else math.nan


# statistic name -> (group, function of a per-image row (+ encoder stats row) -> float)
def stat_defs(has_oracle: bool):
    d = {
        # attack: coercer-computable from (stego, surrendered passphrase)
        "S2u_e": ("attack", lambda r, g: fnum(r["e_u"])),
        "S2u_z": ("attack", lambda r, g: ratio(r["e_u"], r["e_u_se"])),
        "S2wa_eps": ("attack", lambda r, g: fnum(r["eps_wa"])),
        "S2wa_z": ("attack", lambda r, g: ratio(r["eps_wa"], r["eps_wa_se"])),
        "S2wb_eps": ("attack", lambda r, g: fnum(r["eps_wb"])),
        "S2wb_z": ("attack", lambda r, g: ratio(r["eps_wb"], r["eps_wb_se"])),
        # the key-informed prediction of the primary's change count (Gibbs at the decoded m on the
        # stego's own costs): moves only through the costs of the stego (S3's denominator)
        "pi_sum": ("attack", lambda r, g: fnum(r["pi_sum"])),
        # key-free reference
        "file_bytes": ("keyfree", lambda r, g: fnum(r["file_bytes"])),
        # file size per frame bit (m = 0.10 nzAC here, so this is key-free up to rounding)
        "file_bytes_per_m": ("keyfree", lambda r, g: fnum(r["file_bytes"]) / max(fnum(r["m"]), 1.0)),
        # artifact (generator salt reuse): NOT an attack on production images
        "ART_u": ("artifact", lambda r, g: fnum(r["art_u"])),
        "ART_u_z": ("artifact", lambda r, g: ratio(r["art_u"], r["art_u_se"])),
        "ART_wa_z": ("artifact", lambda r, g: ratio(r["art_wa"], r["art_wa_se"])),
        "ART_wb_z": ("artifact", lambda r, g: ratio(r["art_wb"], r["art_wb_se"])),
        # oracle: the encoder's own stats (true primary changes / layer-type excess)
        "OR_primary_changes": ("oracle", lambda r, g: fnum(g["changes"]) if g else math.nan),
        "OR_primary_excess": ("oracle", lambda r, g: fnum(g["changes"]) - 2 * fnum(g["changes2"]) if g else math.nan),
    }
    if has_oracle:
        d.update({
            "OR_total_changes": ("oracle", lambda r, g: fnum(r["or_changes"])),
            "OR_total_excess": ("oracle", lambda r, g: fnum(r["or_typeA"]) - fnum(r["or_typeB"])),
            # a perfect change counter, normalised by the key-informed prediction of the primary's
            # changes (Gibbs at the decoded m on the stego's costs): the ceiling of key-informed counting
            "OR_total_changes_over_pred": ("oracle", lambda r, g: ratio(r["or_changes"], r["pi_sum"])),
            "OR_S2u_minus_cover": ("oracle", lambda r, g: fnum(r["e_u"]) - fnum(r["or_cov_e_u"])),
            "OR_S2wa_minus_cover": ("oracle", lambda r, g: fnum(r["eps_wa"]) - fnum(r["or_cov_eps_wa"])),
            "OR_S2wb_minus_cover": ("oracle", lambda r, g: fnum(r["eps_wb"]) - fnum(r["or_cov_eps_wb"])),
            "OR_ART_u_minus_cover": ("oracle", lambda r, g: fnum(r["art_u"]) - fnum(r["or_cov_art_u"])),
        })
    return d


def boot_ci(neg: np.ndarray, pos: np.ndarray, n_boot: int, rng) -> tuple[list, list]:
    n = len(neg)
    a, d = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        a.append(auc_boot(neg, pos, idx))
        d.append(float(np.mean(pos[idx] - neg[idx])))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return q(a), q(d)


def gen_stats(label: str) -> dict:
    """The generator's per-image encoder stats of an arm (oracle columns)."""
    if label == "sh0":
        f = SETS / "boss75-10k/phasm/stats_p1000.tsv"
    else:
        k, size = label.split("_")
        f = SETS / f"boss75-10k-m4/stats_{k}_p1000-{size}.tsv"
    return load_tsv(f) if f.exists() else {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    per = a.run / "per_image"
    data = {f.stem: load_tsv(f) for f in sorted(per.glob("*.tsv"))}
    gst = {lab: gen_stats(lab) for lab in data}
    has_oracle = any(r.get("or_changes", "NA") != "NA" for rows in data.values() for r in rows.values())
    defs = stat_defs(has_oracle)
    rng = np.random.default_rng(a.seed)
    out: dict = {"run": str(a.run), "boot": a.boot, "arms": {}, "pairs": {}}

    # --- per arm: decode success, timing, oracle construction checks
    for lab, rows in data.items():
        ok = [r for r in rows.values() if r["decode_ok"] == "1"]
        info = {"images": len(rows), "decoded": len(ok)}
        for c in ("ms_decode", "ms_costs", "ms_stats", "ms"):
            v = [fnum(r[c]) for r in ok if c in r]
            if v:
                info[f"median_{c}"] = float(np.median(v))
        g = gst[lab]
        if has_oracle:
            chk = {"n": 0, "changes_match": 0, "typeB_eq_changes2": 0, "other_changes": 0}
            sh_ex, sh_ch, sh_al = [], [], []
            for r in ok:
                gr = g.get(r["name"])
                if not gr or r.get("or_changes", "NA") == "NA":
                    continue
                chk["n"] += 1
                chk["other_changes"] += int(fnum(r["or_other"]))
                pc, pc2 = fnum(gr["changes"]), fnum(gr["changes2"])
                if lab == "sh0":
                    chk["changes_match"] += int(fnum(r["or_changes"]) == pc)
                    chk["typeB_eq_changes2"] += int(fnum(r["or_typeB"]) == pc2)
                else:
                    s_ch = fnum(r["or_changes"]) - pc
                    chk["changes_match"] += int(s_ch == fnum(gr["shadow_changes"]))
                    # the shadows' layer-type excess in the PRIMARY's pair frame (expected 0)
                    sh_ex.append((fnum(r["or_typeA"]) - fnum(r["or_typeB"])) - (pc - 2 * pc2))
                    sh_ch.append(s_ch)
                    # coin-aligned share of the shadows' changes (primary assumed 1/2 aligned)
                    sh_al.append((fnum(r["or_coin_aligned"]) - 0.5 * pc) / s_ch if s_ch > 0 else math.nan)
            if sh_ex:
                ex = np.array(sh_ex)
                ch = np.array(sh_ch)
                chk["shadow_changes_mean"] = float(ch.mean())
                chk["shadow_type_excess_mean"] = float(ex.mean())
                chk["shadow_type_excess_sd"] = float(ex.std(ddof=1)) if len(ex) > 1 else math.nan
                chk["shadow_type_excess_per_change"] = float(ex.sum() / ch.sum())
                chk["shadow_type_excess_binomial_sd_per_image"] = float(np.sqrt(ch).mean())
                al = np.array([x for x in sh_al if not math.isnan(x)])
                chk["shadow_coin_aligned_share_mean"] = float(al.mean()) if len(al) else math.nan
            info["oracle_checks"] = chk
        out["arms"][lab] = info

    # --- pairs
    pairs = []
    for size in SIZES:
        labs = ["sh0"] + [f"sh{k}_{size}" for k in (1, 2, 3)]
        labs = [x for x in labs if x in data]
        if not any(x.endswith(size) for x in labs):
            continue
        for lo, hi in zip(labs, labs[1:]):
            pairs.append((size, lo, hi))
    for size, lo, hi in pairs:
        A, B = data[lo], data[hi]
        names = sorted((n for n in set(A) & set(B) if A[n]["decode_ok"] == "1" and B[n]["decode_ok"] == "1"),
                       key=name_key)
        key = f"{size}:{lo}_vs_{hi}"
        res: dict = {"n": len(names), "size": size, "neg": lo, "pos": hi}
        # exact equalities (S1 and the container)
        res["S1_sig_differs"] = sum(A[n]["s1_sig"] != B[n]["s1_sig"] for n in names)
        res["S1_fields_differ"] = sum(
            any(A[n][c] != B[n][c] for c in ("n", "m", "lanes", "l1_head_w", "l1_short_w", "l2_head_w", "l2_short_w",
                                             "plain_len")) for n in names)
        res["container_sig_differs"] = sum(A[n]["container_sig"] != B[n]["container_sig"] for n in names)
        stats = {}
        for sname, (grp, fn) in defs.items():
            neg = np.array([fn(A[n], gst[lo].get(n)) for n in names])
            pos = np.array([fn(B[n], gst[hi].get(n)) for n in names])
            keep = ~(np.isnan(neg) | np.isnan(pos))
            neg, pos = neg[keep], pos[keep]
            if len(neg) < 5:
                continue
            ci, dci = boot_ci(neg, pos, a.boot, rng)
            stats[sname] = {
                "group": grp, "n": int(len(neg)), "auc": auc(neg, pos), "auc_ci95": ci,
                "mean_neg": float(neg.mean()), "mean_pos": float(pos.mean()),
                "paired_diff": float(np.mean(pos - neg)), "paired_diff_ci95": dci,
                "sd_neg": float(neg.std(ddof=1)),
            }
        res["stats"] = stats
        out["pairs"][key] = res

    (a.run / "auc.json").write_text(json.dumps(out, indent=1))

    # --- table
    print(f"run {a.run}")
    for lab, info in out["arms"].items():
        t = " ".join(f"{k}={v:.0f}" for k, v in info.items() if k.startswith("median_"))
        print(f"  {lab:12s} images={info['images']} decoded={info['decoded']} {t}")
        if "oracle_checks" in info:
            print("     oracle:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info["oracle_checks"].items()})
    for key, res in out["pairs"].items():
        print(f"\n== {key}  n={res['n']}  S1 sig differs: {res['S1_sig_differs']}  S1 fields differ: "
              f"{res['S1_fields_differ']}  container differs: {res['container_sig_differs']}")
        for sname, s in res["stats"].items():
            print(f"  {s['group']:8s} {sname:24s} AUC {s['auc']:.3f} [{s['auc_ci95'][0]:.3f}, {s['auc_ci95'][1]:.3f}]"
                  f"  paired diff {s['paired_diff']:+.4g} [{s['paired_diff_ci95'][0]:+.4g}, {s['paired_diff_ci95'][1]:+.4g}]"
                  f"  (sd {s['sd_neg']:.4g})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
