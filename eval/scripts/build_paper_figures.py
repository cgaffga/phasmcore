#!/usr/bin/env python3
"""build_paper_figures.py: the data figures of paper v3.1, from result files only.

Every figure reads the result files the approved claims sheet names for it
(`marketing/research/paper-v3.1-claims.md`, "Figures"); no data value is written here. Output goes
to the paper's generated/ folder (paper_sources.out_dir(): $PHASM_PAPER_GENERATED, else
marketing/research/paper/generated/), one vector PDF plus one alt-text file per figure:

  fig_f3_detectability.pdf  F3  AUC vs payload per detector family, Phasm vs J-UNIWARD (vs UERD),
                                policy bands marked (figure*, 4 panels since W3). VI-M1-01 ... -18.
                                rj/{hist10k,4e10k}_*, rj/{dctr,gfr}10k_sim_* (Phasm) and
                                dr/{dctr,gfr}10k_sim_* (comparison arms), rj/dctrgfr10k_{sim_p0200,
                                rule_*,m7_p2000,sim_p4000} + dr/dctrgfr10k_sim_p2000, rj/sca10k_*
                                (Phasm) + dr/sca10k_* (arms), srnet/srnet_stats.json, jin/jin_stats.json
  fig_f4_coding_loss.pdf    F4  coder distortion / bound vs payload, inset: constraint height h
                                (VI-CL-01, VI-M7-07). rj/coder_eff_10k.json, rj/m7_hsweep.json
  fig_f5_side_information.pdf F5 exact side information vs plain, AUC vs payload, QF75 | QF92
                                (VI-M2-01 ... -05). dr/m2_si75_*, rj/m2qf_si92_*
  fig_f6_count.pdf          F6  coercer AUC vs shadow size per attacker (VI-M4-02 ... -19).
                                rj/m4_*_ref{0,1}, rj/m4_quant.json, srnet/srnet_m3m4_tail_stats.json,
                                rj/m4_whitebox_auc.json, the JIN count runs (jin/jin_stats.json)
  fig_f7_roc.pdf            F7  ROC at 0.05 and 0.20, matched SRNet, three seeds (VI-M1-22, optional;
                                skipped when the logits are not reachable). srnet scores/<job>/test_logits.json
  fig_f8_capacity.pdf       F8  capacity bands vs image size on phone photos (VI-M6-11).
                                campaign/f8/capacity.tsv with the claims-sheet exclusion of the 17
                                guard-flagged PNG rows at 12 MP (P-08)
  fig_f9_photo_auc.pdf      F9  photo-level and tile-level AUC per band, both arms (VI-M6-02/-03/-05).
                                rj/m6_stats.json
  fig_*.alt.txt             alt text per figure (for \\includegraphics[alt={...}])
  pending_figures.txt       what is still pending and why

F1 / F2 are TikZ, drawn by hand (not here). Numbers marked PENDING-* in the sheet are drawn only
from their canonical file (dr/ for PENDING-G1, the future files of paper_sources.FUTURE
otherwise); while that file is missing, the panel shows a red "pending" note instead of the
points, and the run lists it. Interim per-arm values are never drawn.

Style (writing guide §12-14): drawn at final size (column 3.5 in, figure* 7.14 in), 8 pt text,
Times through LaTeX (text.usetex with newtxtext + newtxmath, the paper's own fonts since
2026-12-12; Type 1, no Type 3; needs `latex` on PATH, the TeX Live of the paper build is used when
it is not), Wong palette with redundant markers / line styles, no titles inside plots. Labels are
LaTeX: escape %, &, #, _ outside math.

Run (eval venv, low priority):
  nice -n 19 /Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python -I \\
      /Volumes/EXTDISK/phasm-stego/phasm/eval/scripts/build_paper_figures.py
"""
from __future__ import annotations

import json
import os
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_sources as ps  # noqa: E402
from paper_sources import LEDGER, RATE, Pending, get, load  # noqa: E402

COL_W = 3.5    # IEEEtran column width, inches
TEXT_W = 7.14  # both columns (figure*)
OUT = ps.out_dir()

if shutil.which("latex") is None:  # the paper build's TeX Live (EXTDISK)
    os.environ["PATH"] = "/Volumes/EXTDISK/Apps/texlive/2026/bin/universal-darwin" + os.pathsep + os.environ["PATH"]
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "text.usetex": True, "text.latex.preamble": r"\usepackage{newtxtext,newtxmath}",
    "font.family": "serif",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "lines.linewidth": 1.1, "lines.markersize": 3.5, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.framealpha": 0.95, "legend.handlelength": 2.2, "pdf.compression": 9,
})
WONG = {"blue": "#0072B2", "vermilion": "#D55E00", "green": "#009E73", "purple": "#CC79A7",
        "orange": "#E69F00", "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#7f7f7f", "lgrey": "#bdbdbd",
        "mgrey": "#8a8a8a"}  # mgrey: reference lines, 3.4:1 on white (W3 accessibility, 2026-12-11)
PH = dict(color=WONG["vermilion"], marker="o", linestyle="-", label="Phasm")
JU = dict(color=WONG["blue"], marker="s", linestyle="--", label="published J-UNIWARD")
UE = dict(color=WONG["green"], marker="^", linestyle="-.", label="UERD")
BANDS_P = (0.05, 0.10, 0.20)
PENDING_STYLE = dict(color="firebrick", fontsize=5.5, ha="center", va="center", linespacing=1.0,
                     bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="firebrick", lw=0.6))
ALT: dict[str, str] = {}


def save(fig, name: str, alt: str) -> None:
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp: byte-stable reruns
    plt.close(fig)
    (OUT / f"{name}.alt.txt").write_text(alt.strip() + "\n")
    ALT[name] = alt
    print(f"saved {OUT / name}.pdf")


def chance(ax, y=0.5):
    ax.axhline(y, color="black", linestyle=":", linewidth=0.8, zorder=0)


def band_lines(ax):
    for p in BANDS_P:
        ax.axvline(p, color=WONG["mgrey"], linestyle=":", linewidth=0.7, zorder=0)


def pending_note(ax, text: str, x=0.5, y=0.5):
    ax.text(x, y, text, transform=ax.transAxes, **PENDING_STYLE)


def try_(fn, default=None):
    try:
        return fn()
    except Pending as p:
        LEDGER.add(p)
        return default


def L(short: str, row: str):
    return load(short, "PENDING-G1" if short.startswith("dr/") else "FINAL", row)


def auc(short: str, arm: str, row: str, metric: str = "auc") -> float:
    st_ = "PENDING-G1" if short.startswith("dr/") else "FINAL"
    return ps.arm_metric(L(short, row), arm, metric, short, row, st_)


def J(short: str, row: str, *keys):
    st_ = "PENDING-G1" if short.startswith("dr/") else "FINAL"
    return get(L(short, row), *keys, status=st_, row=row, src=short)


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


# =============================================================================================
# F3: detectability vs payload per detector family
# =============================================================================================
M1 = ["p0200", "p0500", "p1000", "p2000", "p4000"]
M1X = ["p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
HIST = {"p0200": "rj/hist10k_simgrid_p0200.json", "p0500": "rj/hist10k_sim_p0500.json", "p1000": "rj/hist10k_sim_p1000.json",
        "p1500": "rj/hist10k_simgrid_p1500.json", "p2000": "rj/hist10k_sim_p2000.json", "p3000": "rj/hist10k_simgrid_p3000.json",
        "p4000": "rj/hist10k_simgrid_p4000.json"}
LO = {k: v.replace("hist10k", "4e10k") for k, v in HIST.items()}
DG_PH = {"p0200": "rj/dctrgfr10k_sim_p0200.json", "p0500": "rj/dctrgfr10k_rule_p0500.json", "p1000": "rj/dctrgfr10k_rule_p1000.json",
         "p2000": "rj/dctrgfr10k_m7_p2000.json", "p4000": "rj/dctrgfr10k_sim_p4000.json"}
DG_CMP = {"p0200": "rj/dctrgfr10k_sim_p0200.json", "p0500": "rj/dctrgfr10k_rule_p0500.json", "p1000": "rj/dctrgfr10k_rule_p1000.json",
          "p2000": "dr/dctrgfr10k_sim_p2000.json", "p4000": "rj/dctrgfr10k_sim_p4000.json"}
SR = "srnet/srnet_stats.json"
JS = "jin/jin_stats.json"


def series(points: list[tuple[str, str, str]], arm: str, row: str):
    """points: (code, file); returns xs, ys, pending codes (a missing comparison file or arm)."""
    xs, ys, pend = [], [], []
    for code, src in points:
        try:
            ys.append(auc(src, arm, row))
            xs.append(RATE[code])
        except Pending as p:
            LEDGER.add(p)
            pend.append(code)
    return xs, ys, pend


def arms_of(src: str, row: str) -> set[str]:
    d = L(src, row)
    return set(d.get("arms") or [k for k in d[ps.model_of(d)] if not k.startswith("paired") and isinstance(d[ps.model_of(d)][k], dict)])


def fig_f3() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(TEXT_W, 2.05), sharex=True, sharey=True)  # W3 cut: one row
    axes = axes.ravel()
    alt_parts = []
    panel_pending = {}

    def feature_panel(ax, label, ph_src: dict, cmp_src: dict, codes, row, cmp_row):
        xs, ys, _ = series([(c, ph_src[c]) for c in codes], "phasm", row)
        ax.plot(xs, ys, **PH)
        pend = []
        out = {"Phasm": dict(zip(xs, ys))}
        for style, arm in ((JU, "juni-pub"), (UE, "uerd")):
            gx, gy = [], []  # the panel's payload grid; NaN breaks the line where a point is missing
            for c in codes:
                src = cmp_src[c]
                gx.append(RATE[c])
                if src.startswith("dr/") and not ps.exists(src):
                    LEDGER.add(Pending("PENDING-G1", cmp_row, src))
                    pend.append(c)
                    gy.append(np.nan)
                    continue
                if arm not in try_(lambda src=src: arms_of(src, cmp_row), set()):
                    gy.append(np.nan)  # arm not part of this payload's design
                    continue
                x2, y2, p2 = series([(c, src)], arm, cmp_row)
                pend += p2
                gy.append(y2[0] if y2 else np.nan)
            ax.plot(gx, gy, **style)
            out[style["label"]] = {x_: y_ for x_, y_ in zip(gx, gy) if not np.isnan(y_)}
        ax.set_title(label, loc="left", fontsize=7, pad=2)
        if pend:
            ps_ = sorted({RATE[c] for c in pend})
            pending_note(ax, "pending (one-$d_{\\mathrm{sub}}$ re-run):\ncomparison arms at\n$p$ = " + ", ".join(f"{p:.2f}" for p in ps_),
                         x=0.73, y=0.2)
            panel_pending[label] = ps_
        return out

    def describe(label, out):
        """Key numbers only: Phasm and J-UNIWARD at the policy payloads 0.05 and 0.20 (alt text)."""
        ph, ju = out["Phasm"], out.get(JU["label"], {})
        parts = []
        for p_ in (0.05, 0.20):
            if p_ in ph:
                parts.append(f"{fmt(ph[p_])}" + (f" vs {fmt(ju[p_])}" if p_ in ju else " vs pending") + f" at {p_:.2f}")
        return f"{label.split(' ', 1)[1]} " + "; ".join(parts)

    rows = []
    # W3 cut (2026-12-11): histogram, low-order, DCTR and GFR panels dropped (values in Table V)
    rows.append(("(a) DCTR+GFR", feature_panel(axes[0], "(a) DCTR+GFR", DG_PH, DG_CMP, M1, "VI-M1-01", "VI-M1-06")))
    sca = ["p0500", "p1000", "p2000"]
    rows.append(("(b) SCA-GFR", feature_panel(axes[1], "(b) SCA-GFR", {c: f"rj/sca10k_{c}.json" for c in sca},
                                              {c: f"dr/sca10k_{c}.json" for c in sca}, sca, "VI-M1-03", "VI-M1-07")))

    # (c) SRNet, three seeds: mean +- sd (0.02: seed 42)
    ax = axes[2]
    sr = {}
    for arm, style in (("phasm", PH), ("juni-pub", JU)):
        xs, ys, es = [], [], []
        for code in M1X:
            try:
                if code == "p0200":
                    v = [J(SR, "VI-M1-14", "runs", f"{arm}-p0200-s42", "auc")]
                else:
                    v = [J(SR, "VI-M1-14", "runs", f"{arm}-{code}-s{sd}", "auc") for sd in (42, 43, 44)]
            except Pending as p:
                LEDGER.add(p)
                continue
            m, sd_ = ps.mean_sd(v) if len(v) > 1 else (v[0], 0.0)
            xs.append(RATE[code]); ys.append(m); es.append(sd_)
        ax.errorbar(xs, ys, yerr=es, capsize=1.5, elinewidth=0.6, **style)
        sr[style["label"]] = dict(zip(xs, ys))
    ax.set_title("(c) SRNet, matched", loc="left", fontsize=7, pad=2)
    rows.append(("(c) SRNet (three seeds, mean; 0.02 one seed)", {"Phasm": sr["Phasm"], JU["label"]: sr[JU["label"]]}))
    # (d) JIN-SRNet, one seed, image-bootstrap CIs
    ax = axes[3]
    jin = {"p0500": "-p0500-from-p1000-s42", "p1000": "-p1000-s42", "p2000": "-p2000-s42"}
    jn = {}
    for arm, style in (("phasm", PH), ("juni-pub", JU)):
        xs, ys, lo, hi = [], [], [], []
        for code, suf in jin.items():
            r = try_(lambda arm=arm, suf=suf: J(JS, "VI-M1-17", "runs", arm + suf))
            if r is None:
                continue
            xs.append(RATE[code]); ys.append(r["auc"]); lo.append(r["auc"] - r["auc_ci"][0]); hi.append(r["auc_ci"][1] - r["auc"])
        ax.errorbar(xs, ys, yerr=[lo, hi], capsize=1.5, elinewidth=0.6, **style)
        jn[style["label"]] = dict(zip(xs, ys))
    ax.set_title("(d) JIN-SRNet, matched", loc="left", fontsize=7, pad=2)
    rows.append(("(d) JIN-SRNet (one seed; 0.05 trained from the 0.10 models)", jn))

    for i, ax in enumerate(axes):
        chance(ax)
        band_lines(ax)
        ax.grid(linestyle="--", alpha=0.3, linewidth=0.4)
        ax.set_xlim(0, 0.42)
        ax.set_ylim(0.47, 1.0)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        if True:
            ax.set_xlabel(r"payload $p$ (bpnzAC)")
        if i % 4 == 0:
            ax.set_ylabel("AUC")
    handles = [Line2D([], [], **PH), Line2D([], [], **JU), Line2D([], [], **UE),
               Line2D([], [], color="black", linestyle=":", linewidth=0.8, label="chance"),
               Line2D([], [], color=WONG["mgrey"], linestyle=":", linewidth=0.8, label="policy bands 0.05 / 0.10 / 0.20")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), frameon=False)
    fig.tight_layout(h_pad=0.5, w_pad=0.3)
    alt = ("Four-panel line chart, one row, of detection AUC (y axis, 0.47 to 1.0) against payload p in bits per "
           "non-zero AC coefficient (x axis, 0 to 0.42) on BOSSbase QF 75, for four detectors: DCTR+GFR, SCA-GFR, matched SRNet and matched JIN-SRNet. Phasm is the "
           "vermilion solid line with circles, published J-UNIWARD the blue dashed line with squares, UERD the green "
           "dash-dotted line with triangles; a black dotted line marks chance (0.5) and grey dotted vertical lines mark "
           "the policy bands at 0.05, 0.10 and 0.20. Panels (c) and (d) show error bars: seed standard deviation for SRNet, "
           "bootstrap 95 % interval for JIN-SRNet; the feature-detector intervals are smaller than the markers. ")
    alt += "AUC of Phasm vs J-UNIWARD: " + "; ".join(describe(lab, out) for lab, out in rows) + "."
    if panel_pending:
        alt += (" Red boxes mark panels whose comparison arms wait for the one-d_sub re-run; those points are not drawn yet.")
    save(fig, "fig_f3_detectability", alt)


# =============================================================================================
# F4: coding loss vs payload with the constraint-height inset
# =============================================================================================
def fig_f4() -> None:
    ce, hs = "rj/coder_eff_10k.json", "rj/m7_hsweep.json"
    rel = J(ce, "VI-CL-01", "release")
    codes = ["p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
    x = [RATE[c] for c in codes]
    med = [rel[c]["d_over_bound_median"] for c in codes]
    iq = [rel[c]["d_over_bound_iqr"] for c in codes]
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    ax.fill_between(x, [a for a, _ in iq], [b for _, b in iq], color=WONG["vermilion"], alpha=0.15, linewidth=0, label="interquartile range")
    ax.plot(x, med, color=WONG["vermilion"], marker="o", linestyle="-", label="Phasm ($h = 9$), median")
    em = rel["empty"]
    ax.errorbar([em["rate_median"]], [em["d_over_bound_median"]],
                yerr=[[em["d_over_bound_median"] - em["d_over_bound_iqr"][0]], [em["d_over_bound_iqr"][1] - em["d_over_bound_median"]]],
                color=WONG["vermilion"], marker="o", mfc="white", linestyle="none", capsize=1.5, elinewidth=0.6,
                label="empty message (smallest frame)")
    nm = J(ce, "VI-CL-01", "arms_p2000_10k", "nomix")
    ax.plot([0.20], [nm["d_over_bound_median"]], color="black", marker="x", linestyle="none", markersize=4.5,
            label="one code width per layer, 0.20")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.8)
    ax.set_xlabel(r"payload $p$ (bpnzAC)")
    ax.set_ylabel("distortion / bound")
    ax.set_xlim(-0.005, 0.42)
    ax.set_ylim(1.13, 1.33)
    ax.grid(linestyle="--", alpha=0.3, linewidth=0.4)
    fig.tight_layout()
    fig.legend(loc="upper center", fontsize=6, ncol=2, bbox_to_anchor=(0.5, 0.035), frameon=False, columnspacing=1.0)
    # inset: distortion relative to h = 9
    ins = ax.inset_axes([0.55, 0.52, 0.42, 0.44])
    hsw = J(hs, "VI-M7-07", "by_payload")
    hk = [7, 8, 9, 10, 11, 12]
    styles = {"p0500": (WONG["green"], "^", "-."), "p1000": (WONG["blue"], "s", "--"), "p2000": (WONG["vermilion"], "o", "-")}
    for code, (c, m, ls) in styles.items():
        ins.plot(hk, [hsw[code][f"h{h}"]["dist_ratio_to_h9_median"] for h in hk], color=c, marker=m, linestyle=ls,
                 linewidth=0.8, markersize=2.5, label=f"{RATE[code]:.2f}")
    ins.axhline(1.0, color="black", linestyle=":", linewidth=0.6)
    ins.set_xticks(hk)
    ins.tick_params(labelsize=5.5, length=2, pad=1)
    ins.set_xlabel("constraint height $h$", fontsize=6, labelpad=1)
    ins.set_ylabel("dist. / ($h = 9$)", fontsize=6, labelpad=1)
    ins.legend(fontsize=5, loc="upper right", title="$p$", title_fontsize=5, handlelength=1.6, borderaxespad=0.2)
    ins.grid(linestyle="--", alpha=0.3, linewidth=0.3)
    n_lo, n_hi = min(rel[c]["n"] for c in rel), max(rel[c]["n"] for c in rel)
    h20 = hsw["p2000"]
    alt = (f"Line chart of the coder's distortion divided by the optimal-embedding bound (y axis, 1.13 to 1.33; a dotted line "
           f"marks 1, the bound) against payload p (x axis, 0 to 0.42), median over {n_lo:,}-{n_hi:,} BOSSbase QF 75 covers. "
           f"Phasm (vermilion solid line, circles, shaded interquartile range) falls from {fmt(med[0])} at p = 0.02 to "
           f"{fmt(rel['p1000']['d_over_bound_median'])} at 0.10 and stays near {fmt(med[-1])} up to 0.40; the empty message "
           f"(open circle at p = {em['rate_median']:.3f}) sits at {fmt(em['d_over_bound_median'])}. A black cross at 0.20 marks one "
           f"code width per layer at {fmt(nm['d_over_bound_median'])}. Inset: distortion relative to constraint height h = 9 "
           f"against h from 7 to 12 for p = 0.05 (green), 0.10 (blue) and 0.20 (vermilion); the three lines overlap, from "
           f"{fmt(h20['h7']['dist_ratio_to_h9_median'])} at h = 7 to {fmt(h20['h12']['dist_ratio_to_h9_median'])} at h = 12 "
           f"(p = 0.20, {h20['n']} covers).")
    save(fig, "fig_f4_coding_loss", alt)


# =============================================================================================
# F5: exact side information vs plain
# =============================================================================================
def fig_f5() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.25), sharey=True)
    codes = ps.CODES
    det_style = {"dctr": (WONG["blue"], "o"), "gfr": (WONG["vermilion"], "^")}
    alt_parts = []
    for ax, (qlab, pat, row) in zip(axes, (("(a) QF 75", "dr/m2_si75_{det}_{code}.json", "VI-M2-01"),
                                           ("(b) QF 92", "rj/m2qf_si92_{det}_{code}.json", "VI-M2-02"))):
        missing = False
        desc = []
        for det, (c, m) in det_style.items():
            for arm, ls, mfc in (("N", "-", c), ("X", "--", "white")):
                xs, ys = [], []
                for code in codes:
                    src = pat.format(det=det, code=code)
                    v = try_(lambda src=src, arm=arm: auc(src, arm, row))
                    if v is None:
                        missing = True
                        continue
                    xs.append(RATE[code]); ys.append(v)
                ax.plot(xs, ys, color=c, marker=m, linestyle=ls, mfc=mfc)
                if xs:
                    lab = "plain" if arm == "N" else "exact side information"
                    desc.append(f"{det.upper()} {lab} {fmt(ys[0])} at {xs[0]:.2f} to {fmt(ys[-1])} at {xs[-1]:.2f}")
        ax.axvline(0.20, color=WONG["mgrey"], linestyle=":", linewidth=0.8, zorder=0)
        ax.axvline(0.25, color=WONG["mgrey"], linestyle="--", linewidth=0.8, zorder=0)
        chance(ax)
        ax.text(0.04, 0.96, qlab, transform=ax.transAxes, ha="left", va="top", fontsize=7)
        if missing and not desc:
            pending_note(ax, "pending:\none-$d_{\\mathrm{sub}}$ re-run\n(VI-M2-01)", x=0.5, y=0.55)
        elif missing:
            pending_note(ax, "partly pending", x=0.6, y=0.2)
        ax.set_xlim(0, 0.42)
        ax.set_ylim(0.47, 1.0)
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel(r"payload $p$ (bpnzAC)")
        ax.grid(linestyle="--", alpha=0.3, linewidth=0.4)
        alt_parts.append(f"Panel {qlab}: " + ("; ".join(desc) + "." if desc else "pending (the one-d_sub re-run has not produced these files yet)."))
    axes[0].set_ylabel("AUC")
    handles = [Line2D([], [], color=WONG["blue"], marker="o", linestyle="-", label="DCTR, plain"),
               Line2D([], [], color=WONG["blue"], marker="o", mfc="white", linestyle="--", label="DCTR, exact SI"),
               Line2D([], [], color=WONG["vermilion"], marker="^", linestyle="-", label="GFR, plain"),
               Line2D([], [], color=WONG["vermilion"], marker="^", mfc="white", linestyle="--", label="GFR, exact SI"),
               Line2D([], [], color=WONG["mgrey"], linestyle=":", label="max, plain (0.20)"),
               Line2D([], [], color=WONG["mgrey"], linestyle="--", label="max, exact SI (0.25)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=6)
    fig.tight_layout(w_pad=0.4)
    alt = ("Two-panel line chart of detection AUC (y axis, 0.47 to 1.0) against payload p (x axis, 0 to 0.42) on BOSSbase "
           "covers written by Phasm's cover writer, (a) at QF 75 and (b) at QF 92. DCTR is blue with circles, GFR vermilion "
           "with triangles; solid lines with filled markers are plain embedding on the cover JPEG, dashed lines with open "
           "markers embedding with exact side information. Grey vertical lines mark the policy maxima: dotted at 0.20 (plain), "
           "dashed at 0.25 (exact side information); a black dotted line marks chance. Points beyond an arm's maximum "
           "(plain above 0.20, exact side information above 0.25, so both at 0.30 and 0.40) are beyond policy. "
           + " ".join(alt_parts))
    save(fig, "fig_f5_side_information", alt)


# =============================================================================================
# F6: the coercer's count test
# =============================================================================================
SIZES = [("b64", "64 B"), ("s0250", "0.025"), ("s0500", "0.05"), ("s1000", "0.10")]


def fig_f6() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 2.45), sharey=True)
    x = np.arange(len(SIZES))
    q, wb, srt = "rj/m4_quant.json", "rj/m4_whitebox_auc.json", "srnet/srnet_m3m4_tail_stats.json"
    S = {"dctr": dict(color=WONG["blue"], marker="o", linestyle="-", label="DCTR"),
         "gfr": dict(color=WONG["vermilion"], marker="^", linestyle="--", label="GFR"),
         "est": dict(color=WONG["green"], marker="s", linestyle="-.", label="payload estimator"),
         "srnet": dict(color=WONG["purple"], marker="D", linestyle=(0, (3, 1, 1, 1, 1, 1)), label="SRNet"),
         "jin": dict(color="black", marker="v", linestyle="-", label="JIN-SRNet"),  # black: orange was too close to GFR's vermilion (W3)
         "key": dict(color=WONG["grey"], marker="x", linestyle=":", label="key-derived statistics (best)")}
    alt = []
    for pi, (ax, (k, arm, title)) in enumerate(zip(axes, ((0, "sh1", "(a) primary alone vs + one shadow"),
                                                          (1, "sh2", "(b) one vs two shadows")))):
        desc = []
        for det in ("dctr", "gfr"):
            ys = [auc(f"rj/m4_{det}_p1000-{s}_ref{k}.json", arm, "VI-M4-03" if k == 0 else "VI-M4-02") for s, _ in SIZES]
            ax.plot(x, ys, **{kk: v for kk, v in S[det].items() if kk != "label"})
            desc.append(f"{det.upper()} " + ", ".join(fmt(v) for v in ys))
        test = "sh0_vs_sh1" if k == 0 else "sh1_vs_sh2"
        ys = [J(q, "VI-M4-08", "tests", f"p1000-{s}_{test}", "auc") for s, _ in SIZES]
        ax.plot(x, ys, **{kk: v for kk, v in S["est"].items() if kk != "label"})
        desc.append("payload estimator " + ", ".join(fmt(v) for v in ys))
        if k == 1:
            xs, ys = [], []
            for i, (s, _) in enumerate(SIZES):
                v = try_(lambda s=s: J(srt, "VI-M4-11", "runs", f"m4-sh1v2-{s}-s42", "auc")) if s != "s0250" else None
                xs.append(i); ys.append(np.nan if v is None else v)
            ax.plot(xs, ys, **{kk: v for kk, v in S["srnet"].items() if kk != "label"})
            desc.append("SRNet " + ", ".join(f"{fmt(v)} at {SIZES[i][1]}" for i, v in zip(xs, ys) if not np.isnan(v))
                        + " (not run at 0.025)")
        else:
            xs, ys, pend = [], [], []
            for i, (s, _) in enumerate(SIZES):
                if s not in ("b64", "s1000"):
                    continue
                row = "VI-M4-16" if s == "s1000" else "VI-M4-17"
                v = try_(lambda s=s, row=row: ps.get(ps.future("jin-count", row), "runs", f"m4-sh0v1-p1000-{s}-s42", "auc",
                                                       status="PENDING-COUNT", row=row, src="jin/jin_stats.json"))
                if v is None:
                    pend.append(i)
                else:
                    xs.append(i); ys.append(v)
            ax.plot(xs, ys, **{kk: v for kk, v in S["jin"].items() if kk != "label"})
            for i in pend:
                ax.text(i, 0.93, "JIN\npending", ha="center", va="center", fontsize=5.5, color="firebrick",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="firebrick", lw=0.5))
            desc.append("JIN-SRNet " + (", ".join(f"{fmt(v)} at {SIZES[i][1]}" for i, v in zip(xs, ys)) if xs else "pending (running)"))
        kv = []
        for s, _ in SIZES:
            pk = f"{s}:sh0_vs_sh1_{s}" if k == 0 else f"{s}:sh1_{s}_vs_sh2_{s}"
            stats = J(wb, "VI-M4-09", "pairs", pk, "stats")
            kv.append(max(v["auc"] for v in stats.values() if v["group"] == "attack"))
        ax.plot(x, kv, **{kk: v for kk, v in S["key"].items() if kk != "label"})
        desc.append("best key-derived statistic " + ", ".join(fmt(v) for v in kv))
        if k == 1:  # 0.10, one vs two: beyond policy
            ax.axvspan(2.6, 3.4, color=WONG["lgrey"], alpha=0.35, linewidth=0, zorder=0)
            ax.text(3.0, 0.40 + 0.03, "beyond\npolicy", ha="center", va="bottom", fontsize=5.5, color="black")
        chance(ax)
        ax.set_xticks(x)
        ax.set_xticklabels([lab for _, lab in SIZES])
        ax.set_xlabel("shadow size")
        ax.set_ylim(0.40, 1.0)
        ax.set_xlim(-0.4, 3.4)
        ax.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.4)
        ax.set_title(title, fontsize=7, pad=3)
        alt.append(f"Panel {title}: " + "; ".join(desc) + " (at 64 B, 0.025, 0.05 and 0.10).")
    axes[0].set_ylabel("AUC")
    handles = [Line2D([], [], **S[k_]) for k_ in ("dctr", "gfr", "est", "srnet", "jin", "key")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=6)
    fig.tight_layout(w_pad=0.4)
    txt = ("Two-panel line chart of the AUC of count tests (y axis, 0.40 to 1.0) against the shadow size (x axis: 64 B, 0.025, "
           "0.05, 0.10 bits per non-zero AC coefficient), BOSSbase QF 75, primary at 0.10. Series: DCTR (blue solid, circles), "
           "GFR (vermilion dashed, triangles), a payload estimator trained without shadow data (green dash-dot, squares), "
           "SRNet (purple, diamonds, panel b only), JIN-SRNet (black, downward triangles, panel a; run at 64 B and 0.10 only) and the "
           "best of the key-derived statistics of the informed coercer (grey dotted, crosses). A black dotted line marks "
           "chance; in panel (b) a grey band marks 0.10, where two shadows exceed the policy maximum. " + " ".join(alt))
    save(fig, "fig_f6_count", txt)


# =============================================================================================
# F7 (optional): ROC from per-image logits
# =============================================================================================
def logits(job: str):
    for short in (f"srnet-scores/{job}/test_logits.json", f"campaign/srnet/runs/{job}/test_logits.json"):
        p = ps.resolve(short)
        if p.exists():
            LEDGER.used.add(short)
            rows = json.loads(p.read_text())
            neg = np.array([float(r[1]) for r in rows])
            pos = np.array([float(r[2]) for r in rows])
            return neg, pos, short
    return None


def roc(neg, pos):
    s = np.concatenate([neg, pos])
    y = np.concatenate([np.zeros(len(neg)), np.ones(len(pos))])
    o = np.argsort(-s, kind="mergesort")
    s, y = s[o], y[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    keep = np.r_[np.diff(s) != 0, True]
    tpr = np.r_[0, tp[keep] / len(pos)]
    fpr = np.r_[0, fp[keep] / len(neg)]
    return fpr, tpr


def auc_rank(neg, pos):
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # mid-ranks for ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    rp = ranks[len(neg):].sum()
    return (rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fig_f7() -> bool:
    jobs = {(arm, code, sd): f"{arm}-{code}-s{sd}" for arm in ("phasm", "juni-pub") for code in ("p0500", "p2000") for sd in (42, 43, 44)}
    data = {}
    for key, job in jobs.items():
        r = logits(job)
        if r is None:
            print(f"F7 skipped: logits of {job} not reachable")
            LEDGER.warn(f"F7 (optional) skipped: no test_logits.json for {job}")
            return False
        neg, pos, short = r
        a = auc_rank(neg, pos)
        ref = J(SR, "VI-M1-22", "runs", job, "auc")
        if abs(a - ref) > 1e-9:
            LEDGER.warn(f"F7: AUC from {short} = {a:.6f} differs from srnet_stats {ref:.6f}")
        data[key] = (neg, pos, a)
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharey=True)
    alt = []
    for ax, code, lab in zip(axes, ("p0500", "p2000"), ("(a) $p = 0.05$", "(b) $p = 0.20$")):
        ds = []
        for arm, style in (("phasm", PH), ("juni-pub", JU)):
            aucs = []
            for i, sd in enumerate((42, 43, 44)):
                neg, pos, a = data[(arm, code, sd)]
                fpr, tpr = roc(neg, pos)
                ax.plot(fpr, tpr, color=style["color"], linestyle=style["linestyle"], linewidth=0.7, alpha=0.9)
                aucs.append(a)
            ds.append(f"{'Phasm' if arm == 'phasm' else 'J-UNIWARD'} AUC " + ", ".join(fmt(v) for v in aucs))
        ax.plot([0, 1], [0, 1], color="black", linestyle=":", linewidth=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("false-alarm rate")
        ax.text(0.04, 0.96, lab, transform=ax.transAxes, ha="left", va="top", fontsize=7)
        ax.grid(linestyle="--", alpha=0.3, linewidth=0.4)
        alt.append(f"Panel p = {RATE[code]:.2f}: " + "; ".join(ds) + " (seeds 42, 43, 44).")
    axes[0].set_ylabel("detection rate")
    handles = [Line2D([], [], color=PH["color"], linestyle="-", label="Phasm"),
               Line2D([], [], color=JU["color"], linestyle="--", label="published J-UNIWARD"),
               Line2D([], [], color="black", linestyle=":", label="chance")]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.12), frameon=False, fontsize=6)
    fig.tight_layout(w_pad=0.6)
    n = len(data[("phasm", "p2000", 42)][0])
    txt = ("Two-panel ROC chart, detection rate (y axis, 0 to 1) against false-alarm rate (x axis, 0 to 1), for matched "
           f"SRNet on BOSSbase QF 75 test sets of about {n:,} cover-stego pairs, at payload 0.05 (a) and 0.20 (b). Each panel "
           "has three thin vermilion solid curves for Phasm and three thin blue dashed curves for published J-UNIWARD, "
           "one per training seed; a black dotted diagonal marks chance. " + " ".join(alt))
    save(fig, "fig_f7_roc", txt)
    return True


# =============================================================================================
# F8: capacity on the camera JPEGs (the 600 smartphone photos, every 5th)
# =============================================================================================
def fig_f8() -> None:
    rows = ps.capacity_rows("VI-M6-11")
    excluded = sum(1 for r in ps.read_tsv("campaign/f8/capacity.tsv", "VI-M6-11")
                   if r["kind"] == "png" and r["ghostDeepCoverBands"] != "True")
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], "native" if r["kind"] == "native" else r["mp"])].append(r)
    sizes = sorted({float(m) for k, m in by if k == "jpeg"})
    bands = [("ghostComfort", "comfort", WONG["green"], "o"), ("ghostCaution", "caution", WONG["orange"], "s"),
             ("ghostMax", "maximum", WONG["vermilion"], "^")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    alt = []
    for fld, lab, c, m in bands:
        for kind, ls, mfc in (("jpeg", "-", c), ("png", "--", "white")):
            xs, ys = [], []
            for sz in sizes:
                key = (kind, f"{sz:g}")
                if key not in by:
                    continue
                xs.append(sz)
                ys.append(st.median(float(r[fld]) for r in by[key]))
            ax.plot(xs, ys, color=c, marker=m, linestyle=ls, mfc=mfc)
            if kind == "jpeg":
                alt.append(f"{lab} (writer cover) from {ps.count(ys[0])} B at {xs[0]:g} MP to {ps.count(ys[-1])} B at {xs[-1]:g} MP")
        nat = by[("native", "native")]
        mx = st.median(float(r["mp"]) for r in nat)
        my = st.median(float(r[fld]) for r in nat)
        ax.plot([mx], [my], color=c, marker="*", markersize=7, markeredgecolor="black", markeredgewidth=0.4, linestyle="none")
        alt.append(f"camera JPEG as written, {lab}: {ps.count(my)} B at the median {mx:g} MP")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("image size (megapixels)")
    ax.set_ylabel("capacity (bytes)")
    ax.set_xticks([0.5, 1, 2, 4, 8, 12, 24, 48])
    ax.set_xticklabels(["0.5", "1", "2", "4", "8", "12", "24", "48"])
    ax.minorticks_off()
    ax.grid(linestyle="--", alpha=0.3, linewidth=0.4, which="major")
    handles = [Line2D([], [], color=c, marker=m, linestyle="none", label=lab) for _, lab, c, m in bands]
    handles += [Line2D([], [], color="black", linestyle="-", label="cover from the writer"),
                Line2D([], [], color="black", linestyle="--", marker="o", mfc="white", label="exact side information"),
                Line2D([], [], color="white", marker="*", markeredgecolor="black", markersize=7, linestyle="none",
                       label="camera JPEG as written")]
    ax.legend(handles=handles, loc="upper left", fontsize=6, ncol=2, columnspacing=0.8, handlelength=1.8)
    n_native = len(by[("native", "native")])
    n12 = len(by.get(("png", "12"), []))
    txt = (f"Log-log line chart of capacity in bytes (y axis) against image size in megapixels (x axis, 0.5 to 48) for "
           f"{n_native} camera JPEGs, medians per size. Colours mark the three policy bands: comfort green with circles, "
           "caution orange with squares, maximum vermilion with triangles. Solid lines with filled markers: the photo resized "
           "and written by Phasm's cover writer (JPEG input, plain embedding); dashed lines with open markers: the same pixels "
           "given as the precover (exact side information). Stars: per-band medians of the photos' own JPEGs as the camera wrote them, at their median "
           f"size. The maximum grows linearly with the number of non-zero AC coefficients, comfort with its square root. "
           f"Fewer photos are large: {len(by.get(('jpeg', '24'), []))} reach 24 MP and {len(by.get(('jpeg', '48'), []))} reaches 48 MP. "
           f"At 12 MP the exact-SI medians use {n12} photos: {excluded} "
           "photos of exactly 4000 x 3000 pixels are left out because the measured build treated their identity resize as a "
           "decoded JPEG and gave them no side information. " + "; ".join(alt) + ".")
    save(fig, "fig_f8_capacity", txt)


# =============================================================================================
# F9: camera JPEGs (the 600 smartphone photos), detection per band
# =============================================================================================
BANDS = [("comfort", "comfort"), ("caution", "caution"), ("p0250", "0.025"), ("p0500", "0.05"), ("p1000", "0.10"), ("max", "max")]


def fig_f9() -> None:
    m6 = "rj/m6_stats.json"
    x = np.arange(len(BANDS))
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    alt = []
    for arm, c, m, ls, lab, off in (("A", WONG["vermilion"], "o", "-", "camera JPEG as written", -0.08),
                                    ("B", WONG["blue"], "s", "--", "side information from re-processed pixels", 0.08)):
        ys = [J(m6, "VI-M6-02", f"{arm}_{b}", "choice_auc") for b, _ in BANDS]
        cis = [J(m6, "VI-M6-02", f"{arm}_{b}", "choice_auc_ci95") for b, _ in BANDS]
        tiles = [J(m6, "VI-M6-05", f"{arm}_{b}", "tile_auc") for b, _ in BANDS]
        kb = [J(m6, "VI-M6-02", f"{arm}_{b}", "payload", "kb_median") for b, _ in BANDS]
        ax.errorbar(x + off, ys, yerr=[[y - lo for y, (lo, _) in zip(ys, cis)], [hi - y for y, (_, hi) in zip(ys, cis)]],
                    color=c, marker=m, linestyle=ls, capsize=1.5, elinewidth=0.6, label=f"{lab}, per photo")
        ax.plot(x + off, tiles, color=c, marker=m, mfc="white", linestyle=":", linewidth=0.8, label=f"{lab}, per tile")
        alt.append(f"{lab}: per-photo AUC " + ", ".join(f"{fmt(y)} ({b}, {k * 1.024:.1f} kB)" for y, (_, b), k in zip(ys, BANDS, kb))
                   + "; per-tile AUC " + ", ".join(fmt(t) for t in tiles))
    chance(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([b for _, b in BANDS])
    ax.set_xlabel("payload: policy band or fixed rate (bpnzAC)")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.48, 0.78)
    ax.grid(axis="y", linestyle="--", alpha=0.3, linewidth=0.4)
    ax.legend(loc="upper left", fontsize=5.8, handlelength=2.0)
    n = J(m6, "VI-M6-02", "A_comfort", "n_photos")
    txt = (f"Line chart of detection AUC (y axis, 0.48 to 0.78) of a matched JIN-SRNet on {n} camera JPEGs per payload "
           "(x axis: the comfort and caution bands, 0.025, 0.05 and 0.10 bits per non-zero AC coefficient, and the maximum). Vermilion circles, solid line: the photo's JPEG as "
           "the camera wrote it, plain embedding (maximum nzAC/5); blue squares, dashed line: the photo decoded, realigned and "
           "rewritten, embedded with side information from those pixels (maximum nzAC/4). Filled markers with 95 % bootstrap "
           "intervals: AUC per photo (tile scores pooled); open markers on dotted lines: AUC per tile. A black dotted line "
           "marks chance. Source-matched, payload-mismatched, luminance only, one seed per fold: a lower bound. " + "; ".join(alt) + ".")
    save(fig, "fig_f9_photo_auc", txt)


# =============================================================================================
def main() -> int:
    print(f"[build_paper_figures] OUT = {OUT}")
    for fn in (fig_f3, fig_f4, fig_f5, fig_f6, fig_f8, fig_f9):
        fn()
    if not fig_f7():
        for suf in (".pdf", ".alt.txt"):
            (OUT / f"fig_f7_roc{suf}").unlink(missing_ok=True)
    rep = LEDGER.report("build_paper_figures")
    (OUT / "pending_figures.txt").write_text(rep + "\n")
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
