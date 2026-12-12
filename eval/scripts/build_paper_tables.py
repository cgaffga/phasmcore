#!/usr/bin/env python3
"""build_paper_tables.py: the paper v3.1 tables and number macros, from result files only.

Writes into the paper's generated/ folder (paper_sources.out_dir(): $PHASM_PAPER_GENERATED, else
marketing/research/paper/generated/):

  numbers.tex              one \\N<Section><What> macro per number the text quotes from a result
                           file (claims sheet rows VI-*, VII-*, AB-*); each with a
                           "% <row id> <source file>:<key>" comment. Pending numbers expand to
                           \\TBD{<row id>}.
  tab_t3_main.tex          T3: detector x payload, Phasm and comparison arms (table*)
  tab_t4a_si_grid.tex      T4: exact side information vs plain, QF75 / QF92 grid (table*)
  tab_t4b_si_guard.tex     T4: decoded-JPEG precovers, guarded vs unguarded
  tab_t4c_si_offgrid.tex   T4: decodes the guard misses (shifted, resampled)
  tab_t4d_si_srnet.tex     T4: SRNet cross-check
  tab_t5a_shadows.tex      T5: outsider, primary alone vs one / three shadows
  tab_t5b_count.tex        T5: coercer count tests (table*)
  tab_t6a_qf95.tex         T6: QF95 (table*)
  tab_t6b_alaska.tex       T6: ALASKA-2 and cross-source (table*)
  tab_t6c_cnn_transfer.tex T6: CNN transfer and the cross test
  tab_t10a_dummy.tex       T10: dummy (MCU-padding) blocks with / without the wet mask
  tab_t10b_padding.tex     T10: partial-block padding statistic
  tab_t10c_filestructure.tex T10: file structure
  tab_t11a_ablations.tex   T11: design ablations (table*)
  tab_t11b_coder.tex       T11: constraint height and coder efficiency
  pending_tables.txt       what is still \\TBD and why

Each tab_*.tex holds the size commands, the tabular and its notes, and no float: the section file
wraps it (`\\begin{table}...\\caption{...}\\label{...}\\input{generated/tab_...}\\end{table}`), so
captions stay with the writers. Table numbers come from the same accessors as the macros.

Conventions (claims sheet "Protocol"): AUC headline, P_E = P_E(min), TPR at FPR 1e-2 (1e-3 for
CNNs); fold-based paired differences with the Nadeau-Bengio interval mean +- t(0.975, 14) se (decision 19); image
bootstrap otherwise; CNN rows with three seeds as seed mean +- sd. Three decimals unless a macro
says otherwise. PENDING-G1 numbers come only from m0 results/dsub_rule/ (never the per-arm
interim files); other pending statuses from the future files in paper_sources.FUTURE.

Run (eval venv, low priority):
  nice -n 19 /Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python -I \\
      /Volumes/EXTDISK/phasm-stego/phasm/eval/scripts/build_paper_tables.py
"""
from __future__ import annotations

import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_sources as ps  # noqa: E402
from paper_sources import (LEDGER, MINUS, WORD, Pending, ci, count, f, g1, get, load, mean_sd,  # noqa: E402
                           nb, pct, pct_num, pm, s, tbd)

OUT = ps.out_dir()
G1 = "PENDING-G1"
DASH = "--"


# =============================================================================================
# Macro registry
# =============================================================================================
class Registry:
    NAME = re.compile(r"N[a-z]+[A-Z][A-Za-z]*")

    def __init__(self) -> None:
        self.items: list[tuple[str, str, str, str, Pending | None]] = []
        self.names: set[str] = set()
        self.section = ""

    def _check(self, name: str) -> None:
        if not self.NAME.fullmatch(name):
            raise ValueError(f"bad macro name {name}")
        if name in self.names:
            raise ValueError(f"duplicate macro {name}")
        self.names.add(name)

    def head(self, title: str) -> None:
        self.items.append(("", "", title, "", None))

    def one(self, name: str, row: str, src: str, fn) -> None:
        """\\name = fn() (a formatted string)."""
        self._check(name)
        try:
            self.items.append((name, row, src, fn(), None))
        except Pending as p:
            LEDGER.add(p)
            self.items.append((name, row, src, tbd(row), p))

    def trip(self, name: str, row: str, src: str, fn, nd: int = 3, signed: bool = True,
             kind: str = "NB") -> None:
        """fn() -> (m, lo, hi): \\name = value, \\nameCI = [lo, hi] (kind names the interval)."""
        self._check(name)
        self._check(name + "CI")
        try:
            m, lo, hi = fn()
            v = (s if signed else f)(m, nd)
            c = ci(lo, hi, nd, signed)
            self.items.append((name, row, src, v, None))
            self.items.append((name + "CI", row, f"{src} ({kind} 95 % interval)", c, None))
        except Pending as p:
            LEDGER.add(p)
            self.items.append((name, row, src, tbd(row), p))
            self.items.append((name + "CI", row, src, tbd(row), p))

    def write(self, path: Path) -> int:
        lines = ["% numbers.tex: generated by phasm/eval/scripts/build_paper_tables.py; do not edit.",
                 "% One macro per claims-sheet number the text quotes from a result file.",
                 "% Comment format: % <claims row id> <source file>:<key>. Short names: rj/ = m0 results/,",
                 "% dr/ = m0 results/dsub_rule/ (the one-d_sub re-run), srnet/ = srnet results/, jin/ = jin",
                 "% results/, m0/ = the m0 run dir, campaign/ and gaps/ = the campaign scratch.",
                 "% A pending number expands to \\TBD{<row id>} (defined in main.tex); the comment names",
                 "% the claims status and the file the script waits for.",
                 "% Signs (since 2026-12-11): every Diff and Excess = arm under test minus reference; against a comparison arm that is Phasm minus comparison (positive = Phasm easier to detect).",
                 "% Intervals: <name>CI = [lo, hi], NB (Nadeau-Bengio) for fold-based paired differences,",
                 "% bootstrap for single-split and CNN numbers (the comment says which).", ""]
        n = 0
        for name, row, src, val, p in self.items:
            if not name:
                lines += ["", f"% ---- {src} ----"]
                continue
            if p is None:
                lines.append(f"% {row} {src}")
            else:
                lines.append(f"% {row} {p.status}: waits for {p.src}" + (f" ({p.note})" if p.note else "")
                             + f"; source when present: {src}")
            lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
            n += 1
        path.write_text("\n".join(lines) + "\n")
        return n


R = Registry()


# =============================================================================================
# Small accessors (each raises Pending through paper_sources)
# =============================================================================================
def st_of(short: str) -> str:
    return G1 if short.startswith("dr/") else "FINAL"


def L(short: str, row: str):
    return load(short, st_of(short), row)


def auc(short: str, arm: str, row: str, metric: str = "auc") -> float:
    return ps.arm_metric(L(short, row), arm, metric, short, row, st_of(short))


def auc_ci(short: str, arm: str, row: str) -> tuple[float, float, float]:
    d = L(short, row)
    m = ps.arm_metric(d, arm, "auc", short, row, st_of(short))
    c = ps.arm_metric(d, arm, "auc_ci", short, row, st_of(short))
    return m, float(c[0]), float(c[1])


def NB(short: str, ref: str, arm: str, row: str, flip: bool = False) -> tuple[float, float, float]:
    return nb(ps.paired(L(short, row), ref, arm, short, row, st_of(short)), flip)


def boot_ci(short: str, ref: str, arm: str, row: str, flip: bool = False) -> tuple[float, float, float]:
    dd = ps.paired(L(short, row), ref, arm, short, row, st_of(short))
    return ps.boot(dd["mean"], dd["ci95"], flip)


def mdl(short: str, row: str) -> str:
    return ps.model_of(L(short, row))


def J(short: str, row: str, *keys):
    return get(L(short, row), *keys, status=st_of(short), row=row, src=short)


def fut(key: str, row: str, *keys, short: str | None = None):
    status, default, _ = ps.FUTURE[key]
    sh = short or default
    d = ps.future(key, row, sh)
    return get(d, *keys, status=status, row=row, src=sh)




def neg3(t):
    """(mean, lo, hi) of a difference -> the reversed difference (paper convention: Phasm - comparison)."""
    m, lo, hi = (float(x) for x in t)
    return (-m, -hi, -lo)

def tex_p(disp: str) -> str:
    """paper_ci.py's p display ("0.012", "3.2e-12", "< 1e-300") as LaTeX math."""
    d = str(disp).strip()
    if d.startswith("<"):
        e = int(d.split("e")[1])
        return f"$<10^{{{e}}}$"
    if "e" in d:
        m, e = d.split("e")
        if "." not in m:  # W3b: two significant digits throughout (5e-10 -> 5.0e-10)
            m += ".0"
        return f"${m}\\times10^{{{int(e)}}}$"
    return f"${d}$"

def reprice(arm_code: str, key: str, row: str, juniac: bool = False) -> float:
    """1,500-subset re-pricing (FINAL with caveat) until the 10k re-pricing (PENDING-RP) exists."""
    if ps.exists("rj/m7_reprice_10k.json"):
        try:
            return float(get(load("rj/m7_reprice_10k.json", "PENDING-RP", row), "arms", arm_code, key,
                             status="PENDING-RP", row=row, src="rj/m7_reprice_10k.json"))
        except Pending as p:
            LEDGER.add(p)
    src = "rj/m7_reprice_juniac.json" if juniac else "rj/m7_reprice.json"
    return float(J(src, row, "arms", arm_code, key))


def reprice_src(juniac: bool = False) -> str:
    if ps.exists("rj/m7_reprice_10k.json"):
        return "rj/m7_reprice_10k.json"
    LEDGER.add(Pending("PENDING-RP", "VI-M7-08", "rj/m7_reprice_10k.json",
                       "1,500-subset values in use (claims: FINAL with caveat)"))
    return "rj/m7_reprice_juniac.json" if juniac else "rj/m7_reprice.json"


SR = "srnet/srnet_stats.json"
JS = "jin/jin_stats.json"
SEEDS = (42, 43, 44)
SEEDW = {42: "FortyTwo", 43: "FortyThree", 44: "FortyFour"}

# Phasm under DCTR+GFR: the canonical file per payload (VI-M1-01)
DG_PHASM = {"p0200": "rj/dctrgfr10k_sim_p0200.json", "p0500": "rj/dctrgfr10k_rule_p0500.json",
            "p1000": "rj/dctrgfr10k_rule_p1000.json", "p2000": "rj/dctrgfr10k_m7_p2000.json",
            "p4000": "rj/dctrgfr10k_sim_p4000.json"}
# DCTR+GFR comparison arms per payload: (file, arms present)
DG_CMP = {"p0200": ("rj/dctrgfr10k_sim_p0200.json", {"juni-pub", "uerd"}),
          "p0500": ("rj/dctrgfr10k_rule_p0500.json", {"juni-pub", "juni-same", "juni-dmatch"}),
          "p1000": ("rj/dctrgfr10k_rule_p1000.json", {"juni-pub", "juni-same", "juni-dmatch"}),
          "p2000": ("dr/dctrgfr10k_sim_p2000.json", {"juni-pub", "juni-same", "juni-dmatch", "uerd"}),
          "p4000": ("rj/dctrgfr10k_sim_p4000.json", {"juni-pub", "uerd"})}
# VI-M1-05 FINAL source of the same-cost gap at 0.20 (rule file, d_sub 2,400)
DG_SAME_2000 = "rj/dctrgfr10k_ac_p2000.json"
M1_CODES = ["p0200", "p0500", "p1000", "p2000", "p4000"]
SIM_ARMS = {"p0200": {"juni-pub", "uerd"}, "p0500": {"juni-pub", "juni-same", "uerd"},
            "p1000": {"juni-pub", "juni-same", "uerd"}, "p2000": {"juni-pub", "juni-same", "juni-dmatch", "uerd"},
            "p4000": {"juni-pub", "uerd"}}
HIST_SRC = {"empty": "rj/hist10k_simgrid_empty.json", "p0200": "rj/hist10k_simgrid_p0200.json",
            "p0500": "rj/hist10k_sim_p0500.json", "p1000": "rj/hist10k_sim_p1000.json",
            "p1500": "rj/hist10k_simgrid_p1500.json", "p2000": "rj/hist10k_sim_p2000.json",
            "p3000": "rj/hist10k_simgrid_p3000.json", "p4000": "rj/hist10k_simgrid_p4000.json"}
LO_SRC = {k: v.replace("hist10k", "4e10k") for k, v in HIST_SRC.items()}


def srnet_seeds(arm: str, code: str, key: str, row: str) -> list[float]:
    return [float(J(SR, row, "runs", f"{arm}-{code}-s{sd}", key)) for sd in SEEDS]


# =============================================================================================
# Macros, section by section (claims sheet order)
# =============================================================================================
def macros_set() -> None:
    R.head("VI-SET: setup and statistics")
    for code, src in [("empty", "rj/hist10k_m1_empty.json"), ("p0200", "rj/hist10k_m1_p0200.json"),
                      ("p0500", "rj/hist10k_m1_p0500.json"), ("p1000", "rj/hist10k_m1_p1000.json"),
                      ("p1500", "rj/hist10k_m1_p1500.json"), ("p2000", "rj/hist10k_sim_p2000.json"),
                      ("p3000", "rj/hist10k_m1_p3000.json"), ("p4000", "rj/hist10k_m1_p4000.json")]:
        R.one(f"NsetN{WORD[code]}", "VI-SET-02", f"{src}:n_pairs", lambda src=src: count(J(src, "VI-SET-02", "n_pairs")))
    v = "rj/dctr10k_val_p4000.json"
    R.trip("NsetValPe", "VI-SET-06", f"{v}:ens.juni-pub.pe.{{mean,ci95}}",
           lambda: (J(v, "VI-SET-06", "ens", "juni-pub", "pe", "mean"), *J(v, "VI-SET-06", "ens", "juni-pub", "pe", "ci95")),
           signed=False, kind="bootstrap")
    R.one("NsetValPeMin", "VI-SET-06", f"{v}:ens.juni-pub.pe_min.mean", lambda: f(auc(v, "juni-pub", "VI-SET-06", "pe_min")))
    R.one("NsetValAuc", "VI-SET-06", f"{v}:ens.juni-pub.auc.mean", lambda: f(auc(v, "juni-pub", "VI-SET-06")))

    # VI-SET-07: how far d_sub moves paired differences (m0 §13.2)
    def dsub_moves():
        fixed, perarm = [], []
        orig = {("75", "dctrgfr"): ["rj/dctrgfr10k_sim_p2000.json"], ("75", "gfr"): ["rj/gfr10k_sim_p2000.json"],
                ("95", "dctrgfr"): ["rj/qf95_dctrgfr_p2000.json", "rj/qf95cl_dctrgfr_p2000.json"],
                ("95", "gfr"): ["rj/qf95_gfr_p2000.json", "rj/qf95cl_gfr_p2000.json"]}
        for (q, det), origs in orig.items():
            a, b = f"rj/dsub_q{q}_{det}_p2000_d1000.json", f"rj/dsub_q{q}_{det}_p2000_d2000.json"
            for arm in ("juni-pub", "juni-same", "juni-dmatch"):
                da = ps.paired(L(a, "VI-SET-07"), "phasm", arm, a, "VI-SET-07")["mean"]
                db = ps.paired(L(b, "VI-SET-07"), "phasm", arm, b, "VI-SET-07")["mean"]
                fixed.append(abs(da - db))
                for o in origs:
                    od = L(o, "VI-SET-07")
                    if arm in od["arms"]:
                        do = ps.paired(od, "phasm", arm, o, "VI-SET-07")["mean"]
                        perarm += [abs(do - da), abs(do - db)]
        return max(fixed), max(perarm)
    R.one("NsetDsubFixedMove", "VI-SET-07", "rj/dsub_q{75,95}_{dctrgfr,gfr}_p2000_d{1000,2000}.json:"
          "max |dauc(d1000) - dauc(d2000)| over arms", lambda: f(dsub_moves()[0]))
    R.one("NsetDsubPerArmMove", "VI-SET-07", "rj/dsub_q*_d{1000,2000}.json vs the per-arm originals "
          "(rj/{dctrgfr,gfr}10k_sim_p2000, rj/qf95{,cl}_{dctrgfr,gfr}_p2000):max |dauc difference|",
          lambda: f(dsub_moves()[1]))

    # VI-SET-17: per-arm search vs rule vs fixed d_sub, DCTR at 0.20 (m0 §13.5), 4 decimals
    for nm, src in [("PerArm", "rj/dctr10k_sim_p2000.json"), ("Rule", "dr/dctr10k_sim_p2000.json"),
                    ("Fixed", "rj/dsub_check/dctr10k_sim_p2000_fixed2000.json")]:
        R.one(f"NsetDsub{nm}", "VI-SET-17", f"{src}:-ens.paired_vs_phasm.juni-same.dauc.mean (Phasm - comparison)",
              lambda src=src: s(NB(src, "phasm", "juni-same", "VI-SET-17", flip=True)[0], 4))
        R.one(f"NsetDsub{nm}Hw", "VI-SET-17", f"{src}:t14_975*ens.paired_vs_phasm.juni-same.dauc.se_nadeau_bengio",
              lambda src=src: f(ps.NB_Q95 * ps.paired(L(src, "VI-SET-17"), "phasm", "juni-same", src, "VI-SET-17")["se_nadeau_bengio"], 4))
        R.one(f"NsetDsub{nm}Rest", "VI-SET-17", f"{src}:-ens.paired_vs_phasm.juni-dmatch.dauc.mean",
              lambda src=src: s(NB(src, "phasm", "juni-dmatch", "VI-SET-17", flip=True)[0]))
    R.one("NsetDsubRuleShare", "VI-SET-17", "dr/dctr10k_sim_p2000.json:1 - rest/gap (juni-dmatch, juni-same)",
          lambda: pct(1 - NB("dr/dctr10k_sim_p2000.json", "phasm", "juni-dmatch", "VI-SET-17")[0]
                      / NB("dr/dctr10k_sim_p2000.json", "phasm", "juni-same", "VI-SET-17")[0]))

    c = "rj/ci_check.json"
    R.one("NsetNbRatio", "VI-SET-08", f"{c}:ratio_nb_to_boot.median", lambda: f(J(c, "VI-SET-08", "ratio_nb_to_boot", "median"), 2))
    R.one("NsetNbRatioLo", "VI-SET-08", f"{c}:ratio_nb_to_boot.p10", lambda: f(J(c, "VI-SET-08", "ratio_nb_to_boot", "p10"), 2))
    R.one("NsetNbRatioHi", "VI-SET-08", f"{c}:ratio_nb_to_boot.p90", lambda: f(J(c, "VI-SET-08", "ratio_nb_to_boot", "p90"), 2))
    R.one("NsetBootOnly", "VI-SET-08", f"{c}:len(significant_boot_only)", lambda: count(len(J(c, "VI-SET-08", "significant_boot_only"))))
    R.one("NsetNbOnly", "VI-SET-08", f"{c}:len(significant_nb_only)", lambda: count(len(J(c, "VI-SET-08", "significant_nb_only"))))
    R.one("NsetNPaired", "VI-SET-10", f"{c}:n_paired", lambda: count(J(c, "VI-SET-10", "n_paired")))
    R.one("NsetNullFloor", "VI-SET-09", "rj/dctrgfr10k_rule_p0500.json:ens.phasm.pe_min.null_floor",
          lambda: f(auc("rj/dctrgfr10k_rule_p0500.json", "phasm", "VI-SET-09", "null")))
    R.one("NsetNullFloorTwo", "VI-SET-09", "rj/dctrgfr10k_sim_p0200.json:ens.phasm.pe_min.null_floor",
          lambda: f(auc("rj/dctrgfr10k_sim_p0200.json", "phasm", "VI-SET-09", "null")))
    for code in ["p4000", "p3000", "p2000", "p1500", "p1000", "p0500", "p0200"]:
        R.one(f"NsetCnnN{WORD[code]}", "VI-SET-11", f"{SR}:runs.phasm-{code}-s42.n",
              lambda code=code: count(J(SR, "VI-SET-11", "runs", f"phasm-{code}-s42", "n")))
    # VI-SET-13 (PENDING-CI): Holm-adjusted p for the primary comparisons
    for fnd, fw in (("coding", "Coding"), ("si", "Si"), ("shadow", "Shadow")):
        for code in ("p0500", "p1000", "p2000"):
            # p_holm_display: p_holm is 0.0 below 1e-300 (paper_ci.py keeps those on the log scale)
            R.one(f"NsetHolm{fw}{WORD[code]}", "VI-SET-13", f"rj/holm_primary.json:comparisons.{fnd}-{code}.p_holm_display",
                  lambda fnd=fnd, code=code: tex_p(fut('holm', 'VI-SET-13', 'comparisons', f'{fnd}-{code}', 'p_holm_display')))
    # VI-SET-15 (FINAL 2026-12-11)
    rk = "srnet/srnet_randomkey_check.json"
    R.trip("NsetRkDiff", "VI-SET-15", f"{rk}:paired.rk_minus_fixed.{{dauc,dauc_ci}}",
           lambda: (fut("randomkey", "VI-SET-15", "paired", "rk_minus_fixed", "dauc"),
                    *fut("randomkey", "VI-SET-15", "paired", "rk_minus_fixed", "dauc_ci")), kind="bootstrap")
    R.one("NsetRkAuc", "VI-SET-15", f"{rk}:runs.rk.auc", lambda: f(fut("randomkey", "VI-SET-15", "runs", "rk", "auc")))
    # cross scores: each model on the other set's stego minus its own stego; the larger |dAUC|
    R.one("NsetRkCrossMax", "VI-SET-15",
          f"{rk}:max |paired.{{fixed_model_rk_minus_own_stego,rk_model_fixed_minus_own_stego}}.dauc|",
          lambda: f(max(abs(float(fut("randomkey", "VI-SET-15", "paired", k, "dauc")))
                        for k in ("fixed_model_rk_minus_own_stego", "rk_model_fixed_minus_own_stego"))))


def macros_m1() -> None:
    R.head("VI-M1: one message across payloads")
    for code in M1_CODES:
        src = DG_PHASM[code]
        w = WORD[code]
        R.trip(f"NdetDgAuc{w}", "VI-M1-01", f"{src}:ens.phasm.auc.{{mean,ci95}}", lambda src=src: auc_ci(src, "phasm", "VI-M1-01"),
               signed=False, kind="bootstrap")
        R.one(f"NdetDgPe{w}", "VI-M1-01", f"{src}:ens.phasm.pe_min.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-01", "pe_min")))
        R.one(f"NdetDgTpr{w}", "VI-M1-01", f"{src}:ens.phasm.tpr.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-01", "tpr")))
    R.one("NdetDgNullTwo", "VI-M1-01", f"{DG_PHASM['p0200']}:ens.phasm.pe_min.null_floor",
          lambda: f(auc(DG_PHASM["p0200"], "phasm", "VI-M1-01", "null")))
    for det, dw in (("dctr", "Dctr"), ("gfr", "Gfr")):
        for code in M1_CODES:
            src = f"rj/{det}10k_sim_{code}.json"
            R.one(f"Ndet{dw}Auc{WORD[code]}", "VI-M1-02", f"{src}:ens.phasm.auc.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-02")))
    for code in ("p0500", "p1000", "p2000"):
        src, w = f"rj/sca10k_{code}.json", WORD[code]
        R.trip(f"NdetScaAuc{w}", "VI-M1-03", f"{src}:ens.phasm.auc.{{mean,ci95}}", lambda src=src: auc_ci(src, "phasm", "VI-M1-03"),
               signed=False, kind="bootstrap")
        R.one(f"NdetScaPe{w}", "VI-M1-03", f"{src}:ens.phasm.pe_min.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-03", "pe_min")))
        R.one(f"NdetScaTpr{w}", "VI-M1-03", f"{src}:ens.phasm.tpr.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-03", "tpr")))
    R.one("NdetDgPubAucTwo", "VI-M1-04", "rj/dctrgfr10k_sim_p0200.json:ens.juni-pub.auc.mean",
          lambda: f(auc("rj/dctrgfr10k_sim_p0200.json", "juni-pub", "VI-M1-04")))
    R.trip("NdetSrnetDiffPubTwo", "VI-M1-04", f"{SR}:paired_vs_release.p0200-s42.juni-pub.{{dauc,dauc_ci}}",
           lambda: neg3((J(SR, "VI-M1-04", "paired_vs_release", "p0200-s42", "juni-pub", "dauc"),
                         *J(SR, "VI-M1-04", "paired_vs_release", "p0200-s42", "juni-pub", "dauc_ci"))), nd=4, kind="bootstrap")
    # VI-M1-05: Phasm minus same-cost J-UNIWARD (Excess, positive = Phasm more detectable)
    for code, src in (("p0500", "rj/dctrgfr10k_rule_p0500.json"), ("p1000", "rj/dctrgfr10k_rule_p1000.json"),
                      ("p2000", DG_SAME_2000)):
        R.trip(f"NdetExcessSame{WORD[code]}", "VI-M1-05", f"{src}:-ens.paired_vs_phasm.juni-same.dauc",
               lambda src=src: NB(src, "phasm", "juni-same", "VI-M1-05", flip=True))
    # VI-M1-06: Phasm minus published J-UNIWARD (paper convention since 2026-12-11: every Diff macro = Phasm - comparison)
    for code in ("p0500", "p1000", "p2000", "p4000"):
        src = DG_CMP[code][0]
        R.trip(f"NdetDiffPub{WORD[code]}", "VI-M1-06", f"{src}:ens.paired_vs_phasm.juni-pub.dauc",
               lambda src=src: NB(src, "phasm", "juni-pub", "VI-M1-06", flip=True))
    p4 = DG_CMP["p4000"][0]
    R.one("NdetDiffPubPeForty", "VI-M1-06", f"{p4}:ens.phasm.pe_min.mean - ens.juni-pub.pe_min.mean",
          lambda: s(auc(p4, "phasm", "VI-M1-06", "pe_min") - auc(p4, "juni-pub", "VI-M1-06", "pe_min")))

    # VI-M1-07: the direction under DCTR, GFR, SCA-GFR against both J-UNIWARD arms (dr/ only)
    def direction():
        vals = []
        for det in ("dctr", "gfr"):
            for code in ("p0500", "p1000", "p2000", "p4000"):
                src = f"dr/{det}10k_sim_{code}.json"
                for arm in ("juni-pub", "juni-same"):
                    if arm in SIM_ARMS[code]:
                        vals.append(NB(src, "phasm", arm, "VI-M1-07")[0])
        for code in ("p0500", "p1000", "p2000"):
            for arm in ("juni-pub", "juni-same"):
                vals.append(NB(f"dr/sca10k_{code}.json", "phasm", arm, "VI-M1-07")[0])
        if any(v >= 0 for v in vals):
            LEDGER.warn("VI-M1-07: a re-run difference is >= 0 (direction changed): back to the maintainer")
        return min(abs(v) for v in vals), max(abs(v) for v in vals)
    R.one("NdetDirLo", "VI-M1-07", "dr/{dctr,gfr}10k_sim_p{0500,1000,2000,4000}.json, dr/sca10k_p{0500,1000,2000}.json:"
          "min |dauc| (juni-pub, juni-same)", lambda: f(direction()[0]))
    R.one("NdetDirHi", "VI-M1-07", "same:max |dauc|", lambda: f(direction()[1]))
    # VI-M1-08: Phasm minus UERD
    R.trip("NdetDiffUerdDgTwenty", "VI-M1-08", "dr/dctrgfr10k_sim_p2000.json:ens.paired_vs_phasm.uerd.dauc",
           lambda: NB("dr/dctrgfr10k_sim_p2000.json", "phasm", "uerd", "VI-M1-08", flip=True))
    R.trip("NdetDiffUerdDgForty", "VI-M1-08", f"{p4}:ens.paired_vs_phasm.uerd.dauc", lambda: NB(p4, "phasm", "uerd", "VI-M1-08", flip=True))
    for code in ("p0500", "p1000", "p2000"):
        src = f"dr/sca10k_{code}.json"
        R.trip(f"NdetDiffUerdSca{WORD[code]}", "VI-M1-08", f"{src}:ens.paired_vs_phasm.uerd.dauc",
               lambda src=src: NB(src, "phasm", "uerd", "VI-M1-08", flip=True))
    # VI-M1-09 (PENDING-CI)
    for code in ("p0500", "p1000", "p2000"):
        R.trip(f"NdetScaGain{WORD[code]}", "VI-M1-09", f"rj/sca_did.json:{code}.{{did,ci95}}",
               lambda code=code: (fut("sca-did", "VI-M1-09", code, "did"), *fut("sca-did", "VI-M1-09", code, "ci95")))
    # VI-M1-10
    R.one("NdetRoundDg", "VI-M1-10", "rj/dctrgfr10k_rule_p{0500,1000}.json:max |auc(juni-pub) - auc(juni-same)|",
          lambda: f(max(abs(auc(sf, "juni-pub", "VI-M1-10") - auc(sf, "juni-same", "VI-M1-10"))
                        for sf in ("rj/dctrgfr10k_rule_p0500.json", "rj/dctrgfr10k_rule_p1000.json"))))

    def srnet_round():
        runs = J(SR, "VI-M1-10", "runs")
        return max(runs[k]["auc"] - runs[k.replace("juni-same", "juni-pub")]["auc"] for k in runs
                   if k.startswith("juni-same-") and k.replace("juni-same", "juni-pub") in runs)
    R.one("NdetRoundSrnet", "VI-M1-10", f"{SR}:max over runs of auc(juni-same) - auc(juni-pub)", lambda: f(srnet_round()))
    # VI-M1-11, -13: first-order histogram and low-order features (XGB)
    for code, src in HIST_SRC.items():
        if code == "empty":
            R.trip("NdetHistAucEmpty", "VI-M1-13", "rj/hist10k_m1_empty.json:xgb.phasm.auc.{mean,ci95}",
                   lambda: auc_ci("rj/hist10k_m1_empty.json", "phasm", "VI-M1-13"), signed=False, kind="bootstrap")
            continue
        R.one(f"NdetHistAuc{WORD[code]}", "VI-M1-11", f"{src}:xgb.phasm.auc.mean", lambda src=src: f(auc(src, "phasm", "VI-M1-11")))
    R.one("NdetHistAucTwentyCI", "VI-M1-11", "rj/hist10k_sim_p2000.json:xgb.phasm.auc.ci95 (bootstrap)",
          lambda: ci(*auc_ci("rj/hist10k_sim_p2000.json", "phasm", "VI-M1-11")[1:]))
    for code, src in LO_SRC.items():
        R.one(f"NdetLoAuc{WORD[code]}", "VI-M1-11" if code != "empty" else "VI-M1-13", f"{src}:xgb.phasm.auc.mean",
              lambda src=src: f(auc(src, "phasm", "VI-M1-11")))
    R.one("NdetLoAucTwentyCI", "VI-M1-11", "rj/4e10k_sim_p2000.json:xgb.phasm.auc.ci95 (bootstrap)",
          lambda: ci(*auc_ci("rj/4e10k_sim_p2000.json", "phasm", "VI-M1-11")[1:]))
    # VI-M1-12: low-order, published J-UNIWARD minus Phasm
    for code in ("p2000", "p3000", "p4000"):
        src = LO_SRC[code]
        R.trip(f"NdetLoDiffPub{WORD[code]}", "VI-M1-12", f"{src}:xgb.paired_vs_phasm.juni-pub.dauc",
               lambda src=src: NB(src, "phasm", "juni-pub", "VI-M1-12", flip=True))
        R.one(f"NdetLoDiffPub{WORD[code]}BootCI", "VI-M1-12", f"{src}:xgb.paired_vs_phasm.juni-pub.dauc.ci95 (bootstrap)",
              lambda src=src: ci(*boot_ci(src, "phasm", "juni-pub", "VI-M1-12", flip=True)[1:], signed=True))
    # VI-M1-13 (QF95 empty)
    R.trip("NdetEmptyQfNinetyFiveDctr", "VI-M1-13", "rj/qf95_dctr_empty.json:ens.phasm.auc.{mean,ci95}",
           lambda: auc_ci("rj/qf95_dctr_empty.json", "phasm", "VI-M1-13"), signed=False, kind="bootstrap")
    R.one("NdetEmptyQfNinetyFiveGfr", "VI-M1-13", "rj/qf95_gfr_empty.json:ens.phasm.auc.mean",
          lambda: f(auc("rj/qf95_gfr_empty.json", "phasm", "VI-M1-13")))
    # VI-M1-14: matched SRNet, seed mean +- sd
    for code in ("p4000", "p3000", "p2000", "p1500", "p1000", "p0500"):
        w = WORD[code]
        R.one(f"NdetSrnetAuc{w}", "VI-M1-14", f"{SR}:across_seeds.phasm-{code}.auc_mean",
              lambda code=code: f(J(SR, "VI-M1-14", "across_seeds", f"phasm-{code}", "auc_mean")))
        R.one(f"NdetSrnetAuc{w}Sd", "VI-M1-14", f"{SR}:across_seeds.phasm-{code}.auc_sd",
              lambda code=code: f(J(SR, "VI-M1-14", "across_seeds", f"phasm-{code}", "auc_sd")))
        R.one(f"NdetSrnetPe{w}", "VI-M1-14", f"{SR}:mean over seeds of runs.phasm-{code}-s<seed>.pe_min",
              lambda code=code: pm(*mean_sd(srnet_seeds("phasm", code, "pe_min", "VI-M1-14"))))
    R.trip("NdetSrnetAucTwo", "VI-M1-14", f"{SR}:runs.phasm-p0200-s42.{{auc,auc_ci}}",
           lambda: (J(SR, "VI-M1-14", "runs", "phasm-p0200-s42", "auc"), *J(SR, "VI-M1-14", "runs", "phasm-p0200-s42", "auc_ci")),
           signed=False, kind="bootstrap")
    # VI-M1-15
    below = []
    for code in ("p4000", "p3000", "p2000", "p1500", "p1000", "p0500"):
        def diffs(code=code):
            return [J(SR, "VI-M1-15", "paired_vs_release", f"{code}-s{sd}", "juni-pub", "dauc") for sd in SEEDS]
        R.one(f"NdetSrnetDiffPub{WORD[code]}", "VI-M1-15", f"{SR}:mean over seeds of paired_vs_release.{code}-s<seed>.juni-pub.dauc",
              lambda diffs=diffs: s(-mean_sd(diffs())[0], 4))
        R.one(f"NdetSrnetDiffPub{WORD[code]}Sd", "VI-M1-15", f"{SR}:sd over seeds of the same",
              lambda diffs=diffs: f(mean_sd(diffs())[1], 4))
        below.append(code)

    def below_count():
        n = sum(1 for code in below for sd in SEEDS
                if J(SR, "VI-M1-15", "paired_vs_release", f"{code}-s{sd}", "juni-pub", "dauc_ci")[1] < 0)
        return n, len(below) * len(SEEDS)
    # name kept from the stored sign: counts intervals off zero in the direction "Phasm more detectable"
    R.one("NdetSrnetBelowCount", "VI-M1-15", f"{SR}:count of paired_vs_release.<p>-s<seed>.juni-pub.dauc_ci[1] < 0, 0.05-0.40",
          lambda: count(below_count()[0]))
    R.one("NdetSrnetBelowTotal", "VI-M1-15", f"{SR}:number of those cells", lambda: count(below_count()[1]))

    def below_count_pol():
        pol = [c_ for c_ in below if ps.RATE[c_] <= 0.20 + 1e-9]
        n = sum(1 for code in pol for sd in SEEDS
                if J(SR, "VI-M1-15", "paired_vs_release", f"{code}-s{sd}", "juni-pub", "dauc_ci")[1] < 0)
        return n, len(pol) * len(SEEDS)
    R.one("NdetSrnetBelowCountPol", "VI-M1-15", f"{SR}:the same count within the policy (0.05-0.20)",
          lambda: count(below_count_pol()[0]))
    R.one("NdetSrnetBelowTotalPol", "VI-M1-15", f"{SR}:number of those cells (0.05-0.20)", lambda: count(below_count_pol()[1]))
    # VI-M1-16
    for sd in SEEDS:
        R.one(f"NdetSrnetTprForty{SEEDW[sd]}", "VI-M1-16", f"{SR}:runs.phasm-p4000-s{sd}.tpr_1e-2",
              lambda sd=sd: f(J(SR, "VI-M1-16", "runs", f"phasm-p4000-s{sd}", "tpr_1e-2")))
    R.one("NdetSrnetTprFortyMean", "VI-M1-16", f"{SR}:mean over seeds of runs.phasm-p4000-s<seed>.tpr_1e-2",
          lambda: f(mean_sd(srnet_seeds("phasm", "p4000", "tpr_1e-2", "VI-M1-16"))[0]))
    R.one("NdetSrnetPubTprFortyMean", "VI-M1-16", f"{SR}:mean over seeds of runs.juni-pub-p4000-s<seed>.tpr_1e-2",
          lambda: f(mean_sd(srnet_seeds("juni-pub", "p4000", "tpr_1e-2", "VI-M1-16"))[0]))
    # VI-M1-17 / -18: JIN-SRNet, one seed
    jin = {"p2000": ("phasm-p2000-s42", "juni-pub-p2000-s42 - phasm-p2000-s42"),
           "p1000": ("phasm-p1000-s42", "juni-pub-p1000-s42 - phasm-p1000-s42"),
           "p0500": ("phasm-p0500-from-p1000-s42", "juni-pub-p0500-from-p1000-s42 - phasm-p0500-from-p1000-s42")}
    for code, (run, pair) in jin.items():
        w = WORD[code]
        R.trip(f"NdetJinAuc{w}", "VI-M1-17", f"{JS}:runs.{run}.{{auc,auc_ci}}",
               lambda run=run: (J(JS, "VI-M1-17", "runs", run, "auc"), *J(JS, "VI-M1-17", "runs", run, "auc_ci")),
               signed=False, kind="bootstrap")
        R.one(f"NdetJinPe{w}", "VI-M1-17", f"{JS}:runs.{run}.pe_min", lambda run=run: f(J(JS, "VI-M1-17", "runs", run, "pe_min")))
        R.one(f"NdetJinTpr{w}", "VI-M1-17", f"{JS}:runs.{run}.tpr_1e-2", lambda run=run: f(J(JS, "VI-M1-17", "runs", run, "tpr_1e-2")))
        R.one(f"NdetJinTprMilli{w}", "VI-M1-17", f"{JS}:runs.{run}.tpr_1e-3",
              lambda run=run: f(J(JS, "VI-M1-17", "runs", run, "tpr_1e-3")))
        R.trip(f"NdetJinDiffPub{w}", "VI-M1-18", f"{JS}:paired.{pair}.{{dauc,dauc_ci}}",
               lambda pair=pair: neg3((J(JS, "VI-M1-18", "paired", pair, "dauc"), *J(JS, "VI-M1-18", "paired", pair, "dauc_ci"))),
               kind="bootstrap")
        R.one(f"NdetJinDiffTpr{w}", "VI-M1-18", f"{JS}:paired.{pair}.dtpr_1e-2",
              lambda pair=pair: s(-J(JS, "VI-M1-18", "paired", pair, "dtpr_1e-2")))
    # VI-M1-20: aletheia EfficientNet A off the shelf
    al = "rj/aletheia_offshelf.json"
    for code in ("p0500", "p1000", "p2000"):
        R.trip(f"NdetAlethAuc{WORD[code]}", "VI-M1-20", f"{al}:tests.A/phasm-{code}.{{auc,auc_ci95}}",
               lambda code=code: (J(al, "VI-M1-20", "tests", f"A/phasm-{code}", "auc"), *J(al, "VI-M1-20", "tests", f"A/phasm-{code}", "auc_ci95")),
               signed=False, kind="bootstrap")
    R.trip("NdetAlethPubAucTwenty", "VI-M1-20", f"{al}:tests.A/juni-pub-p2000.{{auc,auc_ci95}}",
           lambda: (J(al, "VI-M1-20", "tests", "A/juni-pub-p2000", "auc"), *J(al, "VI-M1-20", "tests", "A/juni-pub-p2000", "auc_ci95")),
           signed=False, kind="bootstrap")
    R.one("NdetAlethCoverFlag", "VI-M1-20", f"{al}:tests.A/phasm-p0500.cover_flagged",
          lambda: pct(J(al, "VI-M1-20", "tests", "A/phasm-p0500", "cover_flagged"), 1))


def macros_cl() -> None:
    R.head("VI-CL: coding loss")
    ce = "rj/coder_eff_10k.json"
    for code in ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]:
        R.one(f"NclDb{WORD[code]}", "VI-CL-01", f"{ce}:release.{code}.d_over_bound_median",
              lambda code=code: f(J(ce, "VI-CL-01", "release", code, "d_over_bound_median")))
    for code in ("p0500", "p1000", "p2000"):
        R.one(f"NclChg{WORD[code]}", "VI-CL-01", f"{ce}:release.{code}.changes_per_bit_median",
              lambda code=code: f(J(ce, "VI-CL-01", "release", code, "changes_per_bit_median")))
    R.one("NclDbOneWidth", "VI-CL-01", f"{ce}:arms_p2000_10k.nomix.d_over_bound_median",
          lambda: f(J(ce, "VI-CL-01", "arms_p2000_10k", "nomix", "d_over_bound_median")))

    def db_all():
        rel = J(ce, "VI-CL-01", "release")
        return [v["d_over_bound_median"] for v in rel.values()], [v["n"] for v in rel.values()]
    R.one("NclExcessLo", "VI-CL-01", f"{ce}:min over payloads of release.<code>.d_over_bound_median - 1 (percent)",
          lambda: pct_num(min(db_all()[0]) - 1))
    R.one("NclExcessHi", "VI-CL-01", f"{ce}:max of the same (percent)", lambda: pct_num(max(db_all()[0]) - 1))
    R.one("NclNLo", "VI-CL-01", f"{ce}:min release.<code>.n", lambda: count(min(db_all()[1])))
    R.one("NclNHi", "VI-CL-01", f"{ce}:max release.<code>.n", lambda: count(max(db_all()[1])))
    for code in ("p0500", "p1000"):
        t = f"campaign/sets/boss75-10k/juni-dmatch/dmatch_{code}.tsv"
        R.one(f"NclDmatchRatio{WORD[code]}", "VI-CL-02", f"{t}:median(ratio)",
              lambda t=t: f(st.median(float(r["ratio"]) for r in ps.read_tsv(t, "VI-CL-02"))))
        R.one(f"NclPayloadEq{WORD[code]}", "VI-CL-02", f"{t}:median(alpha_eq)",
              lambda t=t: f(st.median(float(r["alpha_eq"]) for r in ps.read_tsv(t, "VI-CL-02"))))
    # VI-CL-03 / -04: share closed and rest under DCTR+GFR
    for code, src in (("p0500", "rj/dctrgfr10k_rule_p0500.json"), ("p1000", "rj/dctrgfr10k_rule_p1000.json"),
                      ("p2000", "dr/dctrgfr10k_sim_p2000.json")):
        w = WORD[code]
        R.one(f"NclShare{w}", "VI-CL-03", f"{src}:1 - dauc(juni-dmatch)/dauc(juni-same) (paired_vs_phasm means)",
              lambda src=src: pct(1 - NB(src, "phasm", "juni-dmatch", "VI-CL-03")[0] / NB(src, "phasm", "juni-same", "VI-CL-03")[0]))
        R.trip(f"NclRest{w}", "VI-CL-04", f"{src}:-ens.paired_vs_phasm.juni-dmatch.dauc",
               lambda src=src: NB(src, "phasm", "juni-dmatch", "VI-CL-04", flip=True))
    for code in ("p0500", "p1000", "p2000"):
        R.one(f"NclShare{WORD[code]}CI", "VI-CL-14", f"rj/cl_share_ci.json:{code}.ci95",
              lambda code=code: "[" + ", ".join(pct(x) for x in fut("share-ci", "VI-CL-14", code, "ci95")) + "]")
    # VI-CL-05 (PENDING-RP alternative)
    R.one("NclDmatchDist", "VI-CL-05", f"{reprice_src()}:arms.juni-dmatch/p2000.ratio_to_ref_unr",
          lambda: f(reprice("juni-dmatch/p2000", "ratio_to_ref_unr", "VI-CL-05")))
    R.one("NclDmatchDistRounded", "VI-CL-05", f"{reprice_src()}:arms.juni-dmatch/p2000.ratio_to_ref_rnd",
          lambda: f(reprice("juni-dmatch/p2000", "ratio_to_ref_rnd", "VI-CL-05")))
    for code in ("p0500", "p1000"):  # the 10k re-pricing adds the distortion-matched arm at 0.05 / 0.10
        if ps.exists("rj/m7_reprice_10k.json"):
            R.one(f"NclDmatchDist{WORD[code]}", "VI-CL-05", f"rj/m7_reprice_10k.json:arms.juni-dmatch/{code}.ratio_to_ref_unr",
                  lambda code=code: f(reprice(f"juni-dmatch/{code}", "ratio_to_ref_unr", "VI-CL-05")))
            R.one(f"NclDmatchDist{WORD[code]}Rounded", "VI-CL-05", f"rj/m7_reprice_10k.json:arms.juni-dmatch/{code}.ratio_to_ref_rnd",
                  lambda code=code: f(reprice(f"juni-dmatch/{code}", "ratio_to_ref_rnd", "VI-CL-05")))
    R.one("NablRepriceN", "VI-M7-08", f"{reprice_src()}:n_names (1,500 until the 10k re-pricing exists)",
          lambda: count(J(reprice_src(), "VI-M7-08", "n_names")))
    # VI-CL-06 / -07: the embedding domain
    for code in ("p0500", "p1000", "p2000"):
        w = WORD[code]
        avs, ac = f"rj/dctrgfr10k_ac-vs-same_{code}.json", f"rj/dctrgfr10k_ac_{code}.json"
        R.trip(f"NclDomain{w}", "VI-CL-06", f"{avs}:ens.paired_vs_juni-same.juni-ac.dauc",
               lambda avs=avs: NB(avs, "juni-same", "juni-ac", "VI-CL-06"))
        R.one(f"NclDomainShare{w}", "VI-CL-06", f"{avs}:dauc(juni-ac vs juni-same) / -{ac}:dauc(juni-same vs phasm)",
              lambda avs=avs, ac=ac: pct(NB(avs, "juni-same", "juni-ac", "VI-CL-06")[0] / NB(ac, "phasm", "juni-same", "VI-CL-06", flip=True)[0]))
        R.trip(f"NclExcessAc{w}", "VI-CL-07", f"{ac}:-ens.paired_vs_phasm.juni-ac.dauc",
               lambda ac=ac: NB(ac, "phasm", "juni-ac", "VI-CL-07", flip=True))
        R.one(f"NclAcDist{w}", "VI-CL-08", f"{reprice_src(True)}:arms.juni-ac/{code}.ratio_to_ref_unr",
              lambda code=code: f(reprice(f"juni-ac/{code}", "ratio_to_ref_unr", "VI-CL-08", juniac=True)))
        R.one(f"NclSameDist{w}", "VI-CL-08", f"{reprice_src()}:arms.juni-same/{code}.ratio_to_ref_unr",
              lambda code=code: f(reprice(f"juni-same/{code}", "ratio_to_ref_unr", "VI-CL-08")))

    def dom_shares():
        out = []
        for code in ("p0500", "p1000", "p2000"):
            a = reprice(f"juni-ac/{code}", "ratio_to_ref_unr", "VI-CL-08", juniac=True)
            sm = reprice(f"juni-same/{code}", "ratio_to_ref_unr", "VI-CL-08")
            out.append((a - sm) / (1 - sm))
        return out
    R.one("NclDomainDistLo", "VI-CL-08", "re-pricing:min over 0.05-0.20 of (ratio juni-ac - ratio juni-same)/(1 - ratio juni-same) (percent)",
          lambda: pct_num(min(dom_shares())))
    R.one("NclDomainDistHi", "VI-CL-08", "re-pricing:max of the same (percent)", lambda: pct_num(max(dom_shares())))

    # VI-CL-10: SRNet coding loss
    def sr_dm(code: str, seeds, key: str):
        return [J(SR, "VI-CL-10", "dmatch", f"{code}-s{sd}", key) for sd in seeds]

    def pooled(code: str):
        rest = [r["dauc"] for r in sr_dm(code, SEEDS, "rest")]
        gap = [g["dauc"] for g in sr_dm(code, SEEDS, "gap_juni-same")]
        return 1 - sum(rest) / sum(gap)
    R.one("NclSrnetShareTwenty", "VI-CL-10", f"{SR}:1 - sum(dmatch.p2000-s<seed>.rest.dauc)/sum(gap_juni-same.dauc)",
          lambda: pct(pooled("p2000")))
    R.one("NclSrnetShareTwentyLo", "VI-CL-10", f"{SR}:min dmatch.p2000-s<seed>.closed_juni-same (percent)",
          lambda: pct_num(min(sr_dm("p2000", SEEDS, "closed_juni-same"))))
    R.one("NclSrnetShareTwentyHi", "VI-CL-10", f"{SR}:max of the same (percent)",
          lambda: pct_num(max(sr_dm("p2000", SEEDS, "closed_juni-same"))))
    R.one("NclSrnetRestTwenty", "VI-CL-10", f"{SR}:mean +- sd over seeds of dmatch.p2000-s<seed>.rest.dauc",
          lambda: pm(*mean_sd([r["dauc"] for r in sr_dm("p2000", SEEDS, "rest")]), signed=True))
    R.one("NclSrnetShareFive", "VI-CL-10", f"{SR}:pooled share at p0500 (as at p2000)", lambda: pct(pooled("p0500")))
    for sd in SEEDS:
        R.one(f"NclSrnetShareFive{SEEDW[sd]}", "VI-CL-10", f"{SR}:dmatch.p0500-s{sd}.closed_juni-same",
              lambda sd=sd: pct(J(SR, "VI-CL-10", "dmatch", f"p0500-s{sd}", "closed_juni-same")))
    R.one("NclSrnetShareTen", "VI-CL-10", f"{SR}:dmatch.p1000-s42.closed_juni-same (one seed)",
          lambda: pct(J(SR, "VI-CL-10", "dmatch", "p1000-s42", "closed_juni-same")))

    # VI-CL-11 (PENDING-G1): QF95 coding loss at 0.20 over DCTR, GFR, DCTR+GFR
    def qf95cl():
        sh, re_ = [], []
        for det in ("dctr", "gfr", "dctrgfr"):
            src = f"dr/qf95cl_{det}_p2000.json"
            gap = NB(src, "phasm", "juni-same", "VI-CL-11")[0]
            rest = NB(src, "phasm", "juni-dmatch", "VI-CL-11", flip=True)[0]
            sh.append(1 + rest / gap)  # 1 - rest/(phasm - same); gap stored as same - phasm
            re_.append(rest)
        return sh, re_
    R.one("NclQfNinetyFiveShareLo", "VI-CL-11", "dr/qf95cl_{dctr,gfr,dctrgfr}_p2000.json:min share closed (percent)",
          lambda: pct_num(min(qf95cl()[0])))
    R.one("NclQfNinetyFiveShareHi", "VI-CL-11", "same:max share closed (percent)", lambda: pct_num(max(qf95cl()[0])))
    R.one("NclQfNinetyFiveRestLo", "VI-CL-11", "same:min rest (Phasm - J-UNIWARD at Phasm's distortion)", lambda: s(min(qf95cl()[1])))
    R.one("NclQfNinetyFiveRestHi", "VI-CL-11", "same:max rest", lambda: s(max(qf95cl()[1])))

    # VI-CL-12: DCTR alone against DCTR+GFR (share closed = 1 - rest/gap; juni-dmatch, juni-same)
    def share(src: str, row: str) -> float:
        return 1 - NB(src, "phasm", "juni-dmatch", row)[0] / NB(src, "phasm", "juni-same", row)[0]
    for code, src in (("p0500", "dr/dctr10k_dmatch_p0500.json"), ("p1000", "dr/dctr10k_dmatch_p1000.json")):
        R.one(f"NclDctrShare{WORD[code]}", "VI-CL-12", f"{src}:1 - rest/gap (juni-dmatch, juni-same)",
              lambda src=src: pct(share(src, "VI-CL-12")))
    for det, dw in (("dctr", "Dctr"), ("dctrgfr", "Dg")):
        src = f"dr/qf95cl_{det}_p2000.json"
        R.one(f"NclQfNinetyFive{dw}ShareTwenty", "VI-CL-12", f"{src}:1 - rest/gap (juni-dmatch, juni-same)",
              lambda src=src: pct(share(src, "VI-CL-12")))


def macros_m2() -> None:
    R.head("VI-M2: exact side information (X) vs plain (N); Diff = X - N")
    qf = {"QfSeventyFive": "dr/m2_si75_{det}_{code}.json", "QfNinetyTwo": "rj/m2qf_si92_{det}_{code}.json"}
    for qw, pat in qf.items():
        row = "VI-M2-01" if qw == "QfSeventyFive" else "VI-M2-02"
        for det, dw in (("dctr", "Dctr"), ("gfr", "Gfr")):
            for code in ps.CODES:
                src = pat.format(det=det, code=code)
                r = "VI-M2-07" if code == "p0200" else row
                R.trip(f"NsiDiff{qw}{dw}{WORD[code]}", r, f"{src}:ens.paired_vs_N.X.dauc",
                       lambda src=src, r=r: NB(src, "N", "X", r))
        # VI-M2-03 / -05: absolute AUCs for the equal-detectability comparisons (unpaired across runs)
        for det, dw in (("dctr", "Dctr"), ("gfr", "Gfr")):
            # p1500 plain: the in-policy equal-detectability pair (exact SI at its maximum 0.25 vs plain
            # at 0.15; maintainer 2026-12-11: no beyond-policy cell in the claim)
            for arm, aw, codes in (("X", "Exact", ("p2500", "p4000")), ("N", "Plain", ("p1500", "p2000", "p2500"))):
                for code in codes:
                    src = pat.format(det=det, code=code)
                    R.one(f"NsiAuc{qw}{dw}{aw}{WORD[code]}", "VI-M2-03", f"{src}:ens.{arm}.auc.mean",
                          lambda src=src, arm=arm: f(auc(src, arm, "VI-M2-03")))
        # VI-M2-04: GFR TPR at FPR 1e-2 (percent)
        for arm, aw, code in (("N", "Plain", "p2000"), ("X", "Exact", "p2000"), ("X", "Exact", "p2500")):
            src = pat.format(det="gfr", code=code)
            R.one(f"NsiTpr{qw}{aw}{WORD[code]}", "VI-M2-04", f"{src}:ens.{arm}.tpr.mean",
                  lambda src=src, arm=arm: pct(auc(src, arm, "VI-M2-04", "tpr"), 1))

    # VI-M2-06: histogram / low-order on exact SI
    def xgb_max(codes=("p0200", "p0500", "p1000", "p1500", "p2000", "p2500", "p3000")):
        v = [auc(f"rj/m2_si{q}_{det}_{code}.json", "X", "VI-M2-06") for q in ("75", "92") for det in ("hist", "4e")
             for code in codes]
        return max(v)
    R.one("NsiXgbMax", "VI-M2-06", "rj/m2_si{75,92}_{hist,4e}_p0200..p3000.json:max xgb.X.auc.mean", lambda: f(xgb_max()))
    # W3b: the in-policy maximum (exact SI up to its 0.25 maximum), so no beyond-policy cell sets a claim
    R.one("NsiXgbMaxPol", "VI-M2-06", "rj/m2_si{75,92}_{hist,4e}_p0200..p2500.json:max xgb.X.auc.mean",
          lambda: f(xgb_max(("p0200", "p0500", "p1000", "p1500", "p2000", "p2500"))))
    R.one("NsiLoExactForty", "VI-M2-06", "rj/m2_si75_4e_p4000.json:xgb.X.auc.mean",
          lambda: f(auc("rj/m2_si75_4e_p4000.json", "X", "VI-M2-06")))
    # VI-M2-08: SRNet cross-check (one seed, bootstrap)
    sm2 = "srnet/srnet_m2_stats.json"
    for key, nm in (("q75_Xp2000_vs_Np2000", "NsiSrnetDiffQfSeventyFiveTwenty"), ("q75_Xp1000_vs_Np1000", "NsiSrnetDiffQfSeventyFiveTen"),
                    ("q75_Xp0500_vs_Np0500", "NsiSrnetDiffQfSeventyFiveFive"), ("q92_Xp2000_vs_Np2000", "NsiSrnetDiffQfNinetyTwoTwenty"),
                    ("q75_Xp2500_vs_Np2000", "NsiSrnetCapQfSeventyFive"), ("q92_Xp2500_vs_Np2000", "NsiSrnetCapQfNinetyTwo")):
        R.trip(nm, "VI-M2-08", f"{sm2}:paired.{key}.{{dauc,dauc_ci}}",
               lambda key=key: (J(sm2, "VI-M2-08", "paired", key, "dauc"), *J(sm2, "VI-M2-08", "paired", key, "dauc_ci")),
               kind="bootstrap")
    # VI-M2-09: the decoded-JPEG test
    for name, nm in (("boss-pgm", "Raw"), ("dec75", "DecQfSeventyFive"), ("dec95", "DecQfNinetyFive"),
                     ("og75-40_pgm", "ShiftFourZero"), ("og75-33_pgm", "ShiftThreeThree"), ("og75-44_pgm", "ShiftFourFour"),
                     ("og95-33_pgm", "ShiftThreeThreeQfNinetyFive"), ("rs95_pgm", "Resample")):
        R.one(f"NsiGuard{nm}", "VI-M2-09", f"campaign/logs/guard_count_{name}.txt:fired N",
              lambda name=name: count(ps.guard_count(name, "VI-M2-09")[0]))
    R.one("NsiGuardN", "VI-M2-09", "campaign/logs/guard_count_boss-pgm.txt:of M", lambda: count(ps.guard_count("boss-pgm", "VI-M2-09")[1]))
    # VI-M2-10 / -14 / -15: guarded (Dg) vs unguarded (D) decoded-JPEG precovers
    for code, row in (("p2000", "VI-M2-10"), ("p1000", "VI-M2-10"), ("p0500", "VI-M2-14")):  # 0.10: rev 3 (guard cap)
        for det, dw, src in (("hist", "Hist", f"rj/m2_gD_hist_{code}.json"), ("4e", "Lo", f"rj/m2_gD_4e_{code}.json"),
                             ("dctr", "Dctr", f"rj/m2qf_gD_dctr_{code}.json")):
            w = WORD[code]
            R.one(f"NsiGuarded{dw}{w}", row, f"{src}:<model>.Dg.auc.mean",
                  lambda src=src, row=row: f(auc(src, "Dg", row)))
            R.one(f"NsiUnguarded{dw}{w}", row, f"{src}:<model>.D.auc.mean", lambda src=src, row=row: f(auc(src, "D", row)))
            R.trip(f"NsiUnguardedDiff{dw}{w}", row, f"{src}:<model>.paired_vs_Dg.D.dauc", lambda src=src, row=row: NB(src, "Dg", "D", row))
            if code == "p2000":
                R.one(f"NsiUnguardedTpr{dw}{w}", row, f"{src}:<model>.D.tpr.mean", lambda src=src, row=row: f(auc(src, "D", row, "tpr")))
    for code in ("p0500", "p1000"):  # GFR at 0.05 / 0.10 (the sheet quotes 0.20 only; table T4b prints all three)
        gx = f"rj/m2qf_gD_gfr_{code}.json"
        R.one(f"NsiGuardedGfr{WORD[code]}", "VI-M2-15", f"{gx}:ens.Dg.auc.mean", lambda gx=gx: f(auc(gx, "Dg", "VI-M2-15")))
        R.one(f"NsiUnguardedGfr{WORD[code]}", "VI-M2-15", f"{gx}:ens.D.auc.mean", lambda gx=gx: f(auc(gx, "D", "VI-M2-15")))
    g = "rj/m2qf_gD_gfr_p2000.json"
    R.one("NsiGuardedGfrTwenty", "VI-M2-15", f"{g}:ens.Dg.auc.mean", lambda: f(auc(g, "Dg", "VI-M2-15")))
    R.one("NsiUnguardedGfrTwenty", "VI-M2-15", f"{g}:ens.D.auc.mean", lambda: f(auc(g, "D", "VI-M2-15")))

    # VI-M2-11 / -12: decodes the test misses
    og = ("og75-33", "og75-44", "og95-33", "rs95")

    def offgrid(arm: str):
        return [NB(f"rj/m2qf_{o}_{det}.json", "N20", arm, "VI-M2-11")[0] for o in og for det in ("dctr", "gfr")]
    R.one("NsiOffgridCapLo", "VI-M2-11", "rj/m2qf_{og75-33,og75-44,og95-33,rs95}_{dctr,gfr}.json:max ens.paired_vs_N20.X25.dauc",
          lambda: s(max(offgrid("X25"))))
    R.one("NsiOffgridCapHi", "VI-M2-11", "same:min (most negative) X25 - N20", lambda: s(min(offgrid("X25"))))
    R.one("NsiOffgridSameLo", "VI-M2-11", "same files:max ens.paired_vs_N20.X20.dauc", lambda: s(max(offgrid("X20"))))
    R.one("NsiOffgridSameHi", "VI-M2-11", "same:min X20 - N20", lambda: s(min(offgrid("X20"))))

    def offgrid_xgb():
        return [auc(f"rj/m2_{o}_{det}.json", arm, "VI-M2-11") for o in og for det in ("hist", "4e") for arm in ("N20", "X20", "X25")]
    R.one("NsiOffgridXgbLo", "VI-M2-11", "rj/m2_{og..,rs95}_{hist,4e}.json:min xgb.<arm>.auc.mean", lambda: f(min(offgrid_xgb())))
    R.one("NsiOffgridXgbHi", "VI-M2-11", "same:max", lambda: f(max(offgrid_xgb())))
    R.one("NsiOffgridPlainDctrThreeThree", "VI-M2-12", "rj/m2qf_og75-33_dctr.json:ens.N20.auc.mean",
          lambda: f(auc("rj/m2qf_og75-33_dctr.json", "N20", "VI-M2-12")))
    R.one("NsiOffgridPlainDctrFourFour", "VI-M2-12", "rj/m2qf_og75-44_dctr.json:ens.N20.auc.mean",
          lambda: f(auc("rj/m2qf_og75-44_dctr.json", "N20", "VI-M2-12")))
    R.one("NsiWriterPlainDctrTwenty", "VI-M2-12", "rj/m2qf_si92_dctr_p2000.json:ens.N.auc.mean",
          lambda: f(auc("rj/m2qf_si92_dctr_p2000.json", "N", "VI-M2-12")))


def macros_m3() -> None:
    R.head("VI-M3: shadows, the outsider (Diff = with shadows - primary alone)")
    for code in ("p2000", "p1000", "p0500"):
        src = f"rj/m3_hist_{code}.json"
        R.one(f"NshN{WORD[code]}", "VI-M3-01", f"{src}:n_pairs", lambda src=src: count(J(src, "VI-M3-01", "n_pairs")))
    dg = "dr/m3_dctrgfr_p2000.json"
    for arm, aw in (("sh0", "None"), ("sh1", "One"), ("sh3", "Three")):
        R.one(f"NshDgAuc{aw}", "VI-M3-02", f"{dg}:ens.{arm}.auc.mean", lambda arm=arm: f(auc(dg, arm, "VI-M3-02")))
        R.one(f"NshDgPe{aw}", "VI-M3-02", f"{dg}:ens.{arm}.pe_min.mean", lambda arm=arm: f(auc(dg, arm, "VI-M3-02", "pe_min")))
        R.one(f"NshDgTpr{aw}", "VI-M3-02", f"{dg}:ens.{arm}.tpr.mean", lambda arm=arm: f(auc(dg, arm, "VI-M3-02", "tpr")))
    for arm, aw in (("sh1", "One"), ("sh3", "Three")):
        R.trip(f"NshDgDiff{aw}", "VI-M3-02", f"{dg}:ens.paired_vs_sh0.{arm}.dauc", lambda arm=arm: NB(dg, "sh0", arm, "VI-M3-02"))
    for det, dw in (("dctr", "Dctr"), ("gfr", "Gfr")):
        for code in ("p2000", "p1000", "p0500"):
            src = f"dr/m3_{det}_{code}.json"
            R.trip(f"NshDiffOne{dw}{WORD[code]}", "VI-M3-03", f"{src}:ens.paired_vs_sh0.sh1.dauc",
                   lambda src=src: NB(src, "sh0", "sh1", "VI-M3-03"))
        for code in ("p2000", "p1000"):
            src = f"dr/m3_{det}_{code}.json"
            R.trip(f"NshDiffThree{dw}{WORD[code]}", "VI-M3-03", f"{src}:ens.paired_vs_sh0.sh3.dauc",
                   lambda src=src: NB(src, "sh0", "sh3", "VI-M3-03"))
    for det, dw in (("4e", "Lo"), ("hist", "Hist")):
        src = f"rj/m3_{det}_p2000.json"
        for arm, aw in (("sh1", "One"), ("sh3", "Three")):
            R.trip(f"NshDiff{aw}{dw}Twenty", "VI-M3-04", f"{src}:xgb.paired_vs_sh0.{arm}.dauc",
                   lambda src=src, arm=arm: NB(src, "sh0", arm, "VI-M3-04"))
    t = "srnet/srnet_m3m4_tail_stats.json"
    for sd in SEEDS:
        R.one(f"NshSrnetDiffOne{SEEDW[sd]}", "VI-M3-05", f"{t}:m3_paired_sh1_vs_sh0.s{sd}.dauc",
              lambda sd=sd: s(J(t, "VI-M3-05", "m3_paired_sh1_vs_sh0", f"s{sd}", "dauc"), 4))

    def t_int():
        m = J(t, "VI-M3-05", "m3_seed_summary", "dauc_mean")
        sd = J(t, "VI-M3-05", "m3_seed_summary", "dauc_sd")
        n = J(t, "VI-M3-05", "m3_seed_summary", "n_seeds")
        h = ps.T975_DF2 * sd / n ** 0.5
        return m, m - h, m + h
    R.one("NshSrnetDiffOneMean", "VI-M3-05", f"{t}:m3_seed_summary.{{dauc_mean,dauc_sd}}",
          lambda: pm(J(t, "VI-M3-05", "m3_seed_summary", "dauc_mean"), J(t, "VI-M3-05", "m3_seed_summary", "dauc_sd"), signed=True))
    R.one("NshSrnetDiffOneMeanCI", "VI-M3-05", f"{t}:m3_seed_summary: t interval, 2 df (mean +- 4.303 sd/sqrt 3)",
          lambda: ci(*t_int()[1:], signed=True))
    m3s = "srnet/srnet_m3_stats.json"
    for code, arm, nm in (("p2000", "m3-sh3_vs_m3-sh0", "NshSrnetDiffThreeTwenty"), ("p1000", "m3-sh3_vs_m3-sh0", "NshSrnetDiffThreeTen")):
        R.trip(nm, "VI-M3-06", f"{m3s}:paired.{code}.{arm}.{{dauc,dauc_ci}}",
               lambda code=code, arm=arm: (J(m3s, "VI-M3-06", "paired", code, arm, "dauc"), *J(m3s, "VI-M3-06", "paired", code, arm, "dauc_ci")),
               kind="bootstrap")
    for code, nm in (("p1000", "NshSrnetDiffOneTen"), ("p0500", "NshSrnetDiffOneFive")):
        R.one(nm, "VI-M3-06", f"{m3s}:paired.{code}.m3-sh1_vs_m3-sh0.dauc",
              lambda code=code: s(J(m3s, "VI-M3-06", "paired", code, "m3-sh1_vs_m3-sh0", "dauc"), 4))
    # VI-M3-07: changes and pixel energy
    c2 = "rj/m3_changes_p2000.json"
    R.one("NshChgPerBitPrimary", "VI-M3-07", f"{c2}:generator_stats.sh0.changes_per_bit_primary",
          lambda: f(J(c2, "VI-M3-07", "generator_stats", "sh0", "changes_per_bit_primary"), 4))
    for arm, aw in (("sh1", "One"), ("sh3", "Three")):
        R.one(f"NshChgPerBit{aw}", "VI-M3-07", f"{c2}:generator_stats.{arm}.changes_per_bit_shadows",
              lambda arm=arm: f(J(c2, "VI-M3-07", "generator_stats", arm, "changes_per_bit_shadows"), 4))
        R.one(f"NshChgExcess{aw}", "VI-M3-07", f"{c2}:generator_stats.{arm}.changes_per_bit_shadows / sh0.changes_per_bit_primary - 1",
              lambda arm=arm: pct(J(c2, "VI-M3-07", "generator_stats", arm, "changes_per_bit_shadows")
                                  / J(c2, "VI-M3-07", "generator_stats", "sh0", "changes_per_bit_primary") - 1))
        R.one(f"NshTotalChg{aw}", "VI-M3-07", f"{c2}:generator_stats.{arm}.total_changes_vs_sh0",
              lambda arm=arm: f(J(c2, "VI-M3-07", "generator_stats", arm, "total_changes_vs_sh0")))
    for code, arms in (("p2000", ("sh1", "sh3")), ("p1000", ("sh1", "sh3")), ("p0500", ("sh1",))):
        src = f"rj/m3_changes_{code}.json"
        for arm in arms:
            aw = "One" if arm == "sh1" else "Three"
            R.one(f"NshEnergy{aw}{WORD[code]}", "VI-M3-07",
                  f"{src}:generator_stats.{arm}.total_changes_vs_sh0 * jpeg_changes.{arm}.q2 / jpeg_changes.sh0.q2",
                  lambda src=src, arm=arm: f(J(src, "VI-M3-07", "generator_stats", arm, "total_changes_vs_sh0")
                                             * J(src, "VI-M3-07", "jpeg_changes", arm, "q2")
                                             / J(src, "VI-M3-07", "jpeg_changes", "sh0", "q2"), 2))
    # VI-M3-08 (1,500 subset until the 10k re-pricing)
    for arm, aw in (("m3-sh1/p2000", "One"), ("m3-sh3/p2000", "Three")):
        R.one(f"NshDist{aw}", "VI-M3-08", f"{reprice_src()}:arms.{arm}.ratio_to_ref_unr",
              lambda arm=arm: f(reprice(arm, "ratio_to_ref_unr", "VI-M3-08")))
        R.one(f"NshDist{aw}Rounded", "VI-M3-08", f"{reprice_src()}:arms.{arm}.ratio_to_ref_rnd",
              lambda arm=arm: f(reprice(arm, "ratio_to_ref_rnd", "VI-M3-08")))
        R.one(f"NshDist{aw}Excess", "VI-M3-08", f"{reprice_src()}:arms.{arm}.ratio_to_ref_unr - 1",
              lambda arm=arm: pct(reprice(arm, "ratio_to_ref_unr", "VI-M3-08") - 1))

    # VI-M3-09 (PENDING-G1 for the ensembles): scale of the shadow cost
    def scale(det: str):
        d3 = NB(f"dr/m3_{det}_p2000.json", "sh0", "sh3", "VI-M3-09")[0]
        a20 = auc(f"rj/{det}10k_sim_p2000.json", "phasm", "VI-M3-09")
        a40 = auc(f"rj/{det}10k_sim_p4000.json", "phasm", "VI-M3-09")
        return d3 / (a40 - a20)
    R.one("NshScaleDctr", "VI-M3-09", "dr/m3_dctr_p2000.json sh3 dauc / (rj/dctr10k_sim_p4000 - rj/dctr10k_sim_p2000 phasm auc)",
          lambda: pct(scale("dctr")))
    R.one("NshScaleGfr", "VI-M3-09", "dr/m3_gfr_p2000.json sh3 dauc / (rj/gfr10k_sim_p4000 - p2000 phasm auc)", lambda: pct(scale("gfr")))
    R.one("NshScaleSrnet", "VI-M3-09", f"{m3s}:paired.p2000.m3-sh3_vs_m3-sh0.dauc / ({SR}:runs.phasm-p4000-s42.auc - runs.phasm-p2000-s42.auc)",
          lambda: pct(J(m3s, "VI-M3-09", "paired", "p2000", "m3-sh3_vs_m3-sh0", "dauc")
                      / (J(SR, "VI-M3-09", "runs", "phasm-p4000-s42", "auc") - J(SR, "VI-M3-09", "runs", "phasm-p2000-s42", "auc"))))

    def one_vs_gap():
        r = []
        for det in ("dctr", "gfr"):
            for code in ("p0500", "p1000", "p2000"):
                d1 = NB(f"dr/m3_{det}_{code}.json", "sh0", "sh1", "VI-M3-09")[0]
                gp = NB(f"dr/{det}10k_sim_{code}.json", "phasm", "juni-pub", "VI-M3-09", flip=True)[0]
                r.append(d1 / gp)
        return r
    R.one("NshOneVsGapLo", "VI-M3-09", "dr/m3_{dctr,gfr}_p*.json sh1 dauc / dr/{dctr,gfr}10k_sim_p*.json (phasm - juni-pub): min",
          lambda: f(min(one_vs_gap()), 2))
    R.one("NshOneVsGapHi", "VI-M3-09", "same:max", lambda: f(max(one_vs_gap()), 2))


SIZES = {"b64": "SixtyFour", "s0250": "TwoHalf", "s0500": "Five", "s1000": "Ten"}
BEYOND = {("s1000", 1, "sh2"), ("s1000", 0, "sh2"), ("s0500", 0, "sh3"), ("s0500", 2, "sh3")}
# cells where the shadows exceed the apps' maximum on every cover (VI-M4-01; app_max_ok = 0 on 9,973 / 9,973 for two
# 0.10 shadows and on 9,808 / 9,808 for three 0.05 shadows); 64 B two / three shadows exceed it on 1,099 / 2,648 of
# 9,745 covers (11 % / 27 %): not marked, stated in the T5b note


def m4src(fs: str, size: str, k: int) -> str:
    return f"rj/m4_{fs}_p1000-{size}_ref{k}.json"


def macros_m4() -> None:
    R.head("VI-M4: the coercer's count test (attack AUCs, each test its own d_sub search)")
    for size, w in SIZES.items():
        src = m4src("dctr", size, 1)
        R.one(f"NcntN{w}", "VI-M4-01", f"{src}:n_pairs", lambda src=src: count(J(src, "VI-M4-01", "n_pairs")))
    for det, dw in (("dctr", "Dctr"), ("gfr", "Gfr")):
        for size, w in SIZES.items():
            src = m4src(det, size, 1)
            if size == "b64":
                R.trip(f"NcntOneTwo{dw}{w}", "VI-M4-02", f"{src}:ens.sh2.auc.{{mean,ci95}}",
                       lambda src=src: auc_ci(src, "sh2", "VI-M4-02"), signed=False, kind="bootstrap")
            else:
                R.one(f"NcntOneTwo{dw}{w}", "VI-M4-02", f"{src}:ens.sh2.auc.mean" + (" [beyond policy]" if size == "s1000" else ""),
                      lambda src=src: f(auc(src, "sh2", "VI-M4-02")))
            if size == "s1000":
                R.one(f"NcntOneTwoTpr{dw}{w}", "VI-M4-02", f"{src}:ens.sh2.tpr.mean [beyond policy]",
                      lambda src=src: f(auc(src, "sh2", "VI-M4-02", "tpr")))
            src0 = m4src(det, size, 0)
            for arm, aw in (("sh1", "One"), ("sh2", "Two"), ("sh3", "Three")):
                if size == "s1000" and arm == "sh3":
                    continue
                R.one(f"NcntNone{aw}{dw}{w}", "VI-M4-03", f"{src0}:ens.{arm}.auc.mean" + (" [beyond policy]" if (size, 0, arm) in BEYOND else ""),
                      lambda src0=src0, arm=arm: f(auc(src0, arm, "VI-M4-03")))
            if size != "s1000":
                src2 = m4src(det, size, 2)
                R.one(f"NcntTwoThree{dw}{w}", "VI-M4-04", f"{src2}:ens.sh3.auc.mean", lambda src2=src2: f(auc(src2, "sh3", "VI-M4-04")))
    for size, w in SIZES.items():
        src = m4src("4e", size, 1)
        R.one(f"NcntOneTwoLo{w}", "VI-M4-05", f"{src}:xgb.sh2.auc.mean" + (" [beyond policy]" if size == "s1000" else ""),
              lambda src=src: f(auc(src, "sh2", "VI-M4-05"), 4))
        if size != "s1000":
            src = m4src("hist", size, 1)
            if size == "s0250":
                R.trip(f"NcntOneTwoHist{w}", "VI-M4-05", f"{src}:xgb.sh2.auc.{{mean,ci95}}",
                       lambda src=src: auc_ci(src, "sh2", "VI-M4-05"), nd=4, signed=False, kind="bootstrap")
            else:
                R.one(f"NcntOneTwoHist{w}", "VI-M4-05", f"{src}:xgb.sh2.auc.mean", lambda src=src: f(auc(src, "sh2", "VI-M4-05"), 4))
    R.one("NcntNoneThreeLoFive", "VI-M4-05", f"{m4src('4e', 's0500', 0)}:xgb.sh3.auc.mean",
          lambda: f(auc(m4src("4e", "s0500", 0), "sh3", "VI-M4-05")))
    R.one("NcntNoneTwoLoTen", "VI-M4-07", f"{m4src('4e', 's1000', 0)}:xgb.sh2.auc.mean [beyond policy]",
          lambda: f(auc(m4src("4e", "s1000", 0), "sh2", "VI-M4-07")))
    q = "rj/m4_quant.json"
    for size, w in SIZES.items():
        for test, tw in (("sh0_vs_sh1", "NoneOne"), ("sh1_vs_sh2", "OneTwo"), ("sh2_vs_sh3", "TwoThree")):
            key = f"p1000-{size}_{test}"
            if size == "s1000" and test == "sh2_vs_sh3":
                continue
            if size == "s1000":
                R.trip(f"NcntEst{tw}{w}", "VI-M4-08", f"{q}:tests.{key}.{{auc,auc_ci95}}" + (" [beyond policy]" if tw == "OneTwo" else ""),
                       lambda key=key: (J(q, "VI-M4-08", "tests", key, "auc"), *J(q, "VI-M4-08", "tests", key, "auc_ci95")),
                       signed=False, kind="bootstrap")
            else:
                R.one(f"NcntEst{tw}{w}", "VI-M4-08", f"{q}:tests.{key}.auc", lambda key=key: f(J(q, "VI-M4-08", "tests", key, "auc")))
    R.one("NcntRuleFlagOneTen", "VI-M4-15", f"{q}:rules.p1000-s1000.flagged.sh1.99",
          lambda: pct(J(q, "VI-M4-15", "rules", "p1000-s1000", "flagged", "sh1", "99"), 1))
    R.one("NcntRuleFlagTwoTen", "VI-M4-15", f"{q}:rules.p1000-s1000.flagged.sh2.99 [beyond policy]",
          lambda: pct(J(q, "VI-M4-15", "rules", "p1000-s1000", "flagged", "sh2", "99"), 1))
    R.one("NcntRuleFalseTen", "VI-M4-15", f"{q}:rules.p1000-s1000.flagged.sh0.99",
          lambda: pct(J(q, "VI-M4-15", "rules", "p1000-s1000", "flagged", "sh0", "99"), 1))
    R.one("NcntRuleFlagOneSixtyFour", "VI-M4-15", f"{q}:rules.p1000-b64.flagged.sh1.99",
          lambda: pct(J(q, "VI-M4-15", "rules", "p1000-b64", "flagged", "sh1", "99"), 1))
    R.one("NcntRuleNVal", "VI-M4-15", f"{q}:n_val", lambda: count(J(q, "VI-M4-15", "n_val")))
    # VI-M4-20 (W3, 2026-12-11): the estimator's accuracy on the validation images, in bpnzAC (stored x 0.01)
    R.one("NcntEstReadCover", "VI-M4-20", f"{q}:accuracy.cover.mean/100",
          lambda: f(J(q, "VI-M4-20", "accuracy", "cover", "mean") / 100))
    R.one("NcntEstReadTen", "VI-M4-20", f"{q}:accuracy.p1000.mean/100",
          lambda: f(J(q, "VI-M4-20", "accuracy", "p1000", "mean") / 100))
    R.one("NcntEstReadTwenty", "VI-M4-20", f"{q}:accuracy.p2000.mean/100",
          lambda: f(J(q, "VI-M4-20", "accuracy", "p2000", "mean") / 100))
    INPOL = ("p0200", "p0500", "p1000", "p2000")
    R.one("NcntEstMaeLo", "VI-M4-20", f"{q}:min over 0.02-0.20 of accuracy.<p>.mae/100",
          lambda: f(min(J(q, "VI-M4-20", "accuracy", c_, "mae") for c_ in INPOL) / 100))
    R.one("NcntEstMaeHi", "VI-M4-20", f"{q}:max over 0.02-0.20 of accuracy.<p>.mae/100",
          lambda: f(max(J(q, "VI-M4-20", "accuracy", c_, "mae") for c_ in INPOL) / 100))
    # VI-M4-09 / -10: the informed coercer (key-derived statistics)
    wb, fu = "rj/m4_whitebox_auc.json", "rj/m4_whitebox_fusion.json"

    def stats(group: str, pair_filter=lambda k: True):
        out = []
        for pk, pv in J(wb, "VI-M4-09", "pairs").items():
            if not pair_filter(pk):
                continue
            for sk, sv in pv["stats"].items():
                if sv["group"] == group:
                    out.append((sk, pk, sv))
        return out
    R.one("NcntKeyN", "VI-M4-09", f"{wb}:number of pairs.*.stats with group 'attack'", lambda: count(len(stats("attack"))))
    R.one("NcntKeyAucLo", "VI-M4-09", f"{wb}:min auc of the attack statistics", lambda: f(min(v["auc"] for _, _, v in stats("attack"))))
    R.one("NcntKeyAucHi", "VI-M4-09", f"{wb}:max auc of the attack statistics", lambda: f(max(v["auc"] for _, _, v in stats("attack"))))
    R.one("NcntKeyOffHalf", "VI-M4-09", f"{wb}:attack statistics whose auc_ci95 excludes 0.5",
          lambda: count(sum(1 for _, _, v in stats("attack") if v["auc_ci95"][0] > 0.5 or v["auc_ci95"][1] < 0.5)))

    def fusion():
        d = L(fu, "VI-M4-09")
        vals = [abs(v["dauc"]) for cell in d.values() for k, v in cell.items() if k != "score" and isinstance(v, dict) and "dauc" in v]
        return max(vals), len(d)
    R.one("NcntFusionMax", "VI-M4-09", f"{fu}:max |dauc| over cells and fused variants", lambda: f(fusion()[0], 4))
    R.one("NcntFusionN", "VI-M4-09", f"{fu}:number of cells", lambda: count(fusion()[1]))
    for nm, filt in (("NoneOne", lambda k: "sh0_vs_sh1" in k), ("OneTwo", lambda k: "sh1_" in k and "_vs_sh2" in k)):
        R.one(f"NcntOracle{nm}Lo", "VI-M4-09", f"{wb}:min pairs.<{nm}>.stats.OR_total_changes_over_pred.auc",
              lambda filt=filt: f(min(v["auc"] for sk, _, v in stats("oracle", filt) if sk == "OR_total_changes_over_pred"), 2))
        R.one(f"NcntOracle{nm}Hi", "VI-M4-09", f"{wb}:max of the same",
              lambda filt=filt: f(max(v["auc"] for sk, _, v in stats("oracle", filt) if sk == "OR_total_changes_over_pred"), 2))
    R.one("NcntOracleExcessLo", "VI-M4-09", f"{wb}:min pairs.*.stats.OR_primary_excess.auc",
          lambda: f(min(v["auc"] for sk, _, v in stats("oracle") if sk == "OR_primary_excess"), 2))
    R.one("NcntOracleExcessHi", "VI-M4-09", f"{wb}:max of the same",
          lambda: f(max(v["auc"] for sk, _, v in stats("oracle") if sk == "OR_primary_excess"), 2))
    for size, w in (("b64", "SixtyFour"), ("s1000", "Ten")):
        R.one(f"NcntArtifact{w}Lo", "VI-M4-10", f"{wb}:min auc of group 'artifact' in the {size} pairs",
              lambda size=size: f(min(v["auc"] for _, _, v in stats("artifact", lambda k: k.startswith(size + ":"))), 2))
        R.one(f"NcntArtifact{w}Hi", "VI-M4-10", f"{wb}:max of the same",
              lambda size=size: f(max(v["auc"] for _, _, v in stats("artifact", lambda k: k.startswith(size + ":"))), 2))
    # VI-M4-11: SRNet one vs two (one seed)
    t = "srnet/srnet_m3m4_tail_stats.json"
    for size, w in (("s1000", "Ten"), ("s0500", "Five"), ("b64", "SixtyFour")):
        run = f"m4-sh1v2-{size}-s42"
        R.trip(f"NcntSrnetOneTwo{w}", "VI-M4-11", f"{t}:runs.{run}.{{auc,auc_ci}}" + (" [beyond policy]" if size == "s1000" else ""),
               lambda run=run: (J(t, "VI-M4-11", "runs", run, "auc"), *J(t, "VI-M4-11", "runs", run, "auc_ci")),
               signed=False, kind="bootstrap")
        R.one(f"NcntSrnetOneTwoPe{w}", "VI-M4-11", f"{t}:runs.{run}.pe_min", lambda run=run: f(J(t, "VI-M4-11", "runs", run, "pe_min")))
        R.one(f"NcntSrnetOneTwoTpr{w}", "VI-M4-11", f"{t}:runs.{run}.tpr_1e-2", lambda run=run: f(J(t, "VI-M4-11", "runs", run, "tpr_1e-2")))
    # VI-M4-12
    for k, nm in ((1, "NcntMlpOneTwoTen"), (0, "NcntMlpNoneOneTen")):
        src = f"rj/m4_4emlp_p1000-s1000_ref{k}.json"
        arm = "sh2" if k == 1 else "sh1"
        R.one(nm, "VI-M4-12", f"{src}:mlp.{arm}.auc.mean", lambda src=src, arm=arm: f(auc(src, arm, "VI-M4-12")))
    # VI-M4-16 / -17 (PENDING-COUNT): JIN-SRNet none vs one
    for size, w, row in (("s1000", "Ten", "VI-M4-16"), ("b64", "SixtyFour", "VI-M4-17")):
        run = f"m4-sh0v1-p1000-{size}-s42"
        R.trip(f"NcntJinNoneOne{w}", row, f"{JS}:runs.{run}.{{auc,auc_ci}}",
               lambda run=run, row=row: (fut("jin-count", row, "runs", run, "auc"), *fut("jin-count", row, "runs", run, "auc_ci")),
               signed=False, kind="bootstrap")
    # VI-M4-18 (PENDING-COUNT): DCTR+GFR count tests
    for size, w in SIZES.items():
        for k, arm, tw in ((0, "sh1", "NoneOne"), (1, "sh2", "OneTwo")):
            src = m4src("dctrgfr", size, k)
            R.one(f"NcntDg{tw}{w}", "VI-M4-18", f"{src}:ens.{arm}.auc.mean",
                  lambda src=src, arm=arm: f(float(get(ps.future("dg-count", "VI-M4-18", src), "ens", arm, "auc", "mean",
                                                       status="PENDING-COUNT", row="VI-M4-18", src=src))))
    # VI-M4-19 (PENDING-COUNT): change-rate coercer
    for size, w in SIZES.items():
        key = f"p1000-{size}_sh0_vs_sh1"
        R.one(f"NcntRateNoneOne{w}", "VI-M4-19", f"rj/m4_changerate.json:tests.{key}.auc",
              lambda key=key: f(float(fut("changerate", "VI-M4-19", "tests", key, "auc"))))


def macros_m5() -> None:
    R.head("VI-M5: other covers and mismatch")
    for code in ("p0500", "p1000", "p2000"):
        src = f"rj/qf95_dctrgfr_{code}.json"
        R.one(f"NcovQfNinetyFiveDgAuc{WORD[code]}", "VI-M5-01", f"{src}:ens.phasm.auc.mean", lambda src=src: f(auc(src, "phasm", "VI-M5-01")))
    R.one("NcovQfNinetyFiveGfrAucForty", "VI-M5-01", "rj/qf95_gfr_p4000.json:ens.phasm.auc.mean",
          lambda: f(auc("rj/qf95_gfr_p4000.json", "phasm", "VI-M5-01")))
    R.one("NcovQfNinetyFiveDgPeTwenty", "VI-M5-01", "rj/qf95_dctrgfr_p2000.json:ens.phasm.pe_min.mean",
          lambda: f(auc("rj/qf95_dctrgfr_p2000.json", "phasm", "VI-M5-01", "pe_min")))
    R.one("NcovQfNinetyFiveDgTprTwenty", "VI-M5-01", "rj/qf95_dctrgfr_p2000.json:ens.phasm.tpr.mean",
          lambda: f(auc("rj/qf95_dctrgfr_p2000.json", "phasm", "VI-M5-01", "tpr")))

    # VI-M5-02 / -03 (PENDING-G1)
    def qf95_diffs(code: str):
        dets = ("dctr", "gfr", "dctrgfr") if code != "p4000" else ("dctr", "gfr")
        return [NB(f"dr/qf95_{det}_{code}.json", "phasm", "juni-pub", "VI-M5-02", flip=True)[0] for det in dets]
    for code in ("p1000", "p2000", "p4000"):
        R.one(f"NcovQfNinetyFiveDiff{WORD[code]}Lo", "VI-M5-02", f"dr/qf95_{{dctr,gfr,dctrgfr}}_{code}.json:min of Phasm - juni-pub over detectors",
              lambda code=code: s(min(qf95_diffs(code))))
        R.one(f"NcovQfNinetyFiveDiff{WORD[code]}Hi", "VI-M5-02", "same:max", lambda code=code: s(max(qf95_diffs(code))))
    for code in ("p0500", "p1000", "p2000"):
        src = f"dr/qf95_dctrgfr_{code}.json"
        R.trip(f"NcovQfNinetyFiveDgDiff{WORD[code]}", "VI-M5-02", f"{src}:ens.paired_vs_phasm.juni-pub.dauc",
               lambda src=src: NB(src, "phasm", "juni-pub", "VI-M5-02", flip=True))

    def excess_ratio(qf: str):
        r = []
        if qf == "95":
            # in policy only (maintainer 2026-12-11: beyond-policy cells are never used in a claim)
            files = [f"dr/qf95_{det}_{code}.json" for det in ("dctr", "gfr", "dctrgfr") for code in ("p1000", "p2000")]
        else:
            files = [f"dr/{det}10k_sim_{code}.json" for det in ("dctr", "gfr") for code in ("p1000", "p2000")]
        for src in files:
            r.append((auc(src, "juni-pub", "VI-M5-03") - 0.5) / (auc(src, "phasm", "VI-M5-03") - 0.5))
        return r
    for qf, qw in (("95", "QfNinetyFive"), ("75", "QfSeventyFive")):
        R.one(f"NcovExcessRatio{qw}Lo", "VI-M5-03", f"dr/ files at 0.10 and 0.20 (QF{qf}):min (auc_pub - 0.5)/(auc_phasm - 0.5)",
              lambda qf=qf: f(min(excess_ratio(qf)), 2))
        R.one(f"NcovExcessRatio{qw}Hi", "VI-M5-03", "same:max", lambda qf=qf: f(max(excess_ratio(qf)), 2))
    # VI-M5-04 / -05: JIN at QF95
    run, prun, pair = "qf95/phasm-p2000-s42", "qf95/juni-pub-p2000-s42", "qf95/juni-pub-p2000-s42 - phasm-p2000-s42"
    R.trip("NcovJinQfNinetyFiveAuc", "VI-M5-04", f"{JS}:runs.{run}.{{auc,auc_ci}}",
           lambda: (J(JS, "VI-M5-04", "runs", run, "auc"), *J(JS, "VI-M5-04", "runs", run, "auc_ci")), signed=False, kind="bootstrap")
    R.one("NcovJinQfNinetyFivePe", "VI-M5-04", f"{JS}:runs.{run}.pe_min", lambda: f(J(JS, "VI-M5-04", "runs", run, "pe_min")))
    R.one("NcovJinQfNinetyFiveTpr", "VI-M5-04", f"{JS}:runs.{run}.tpr_1e-2", lambda: f(J(JS, "VI-M5-04", "runs", run, "tpr_1e-2")))
    R.one("NcovJinQfNinetyFiveTprMilli", "VI-M5-04", f"{JS}:runs.{run}.tpr_1e-3", lambda: f(J(JS, "VI-M5-04", "runs", run, "tpr_1e-3")))
    R.trip("NcovJinQfNinetyFivePubAuc", "VI-M5-04", f"{JS}:runs.{prun}.{{auc,auc_ci}}",
           lambda: (J(JS, "VI-M5-04", "runs", prun, "auc"), *J(JS, "VI-M5-04", "runs", prun, "auc_ci")), signed=False, kind="bootstrap")
    R.trip("NcovJinQfNinetyFiveDiff", "VI-M5-04", f"{JS}:paired.{pair}.{{dauc,dauc_ci}}",
           lambda: neg3((J(JS, "VI-M5-04", "paired", pair, "dauc"), *J(JS, "VI-M5-04", "paired", pair, "dauc_ci"))), kind="bootstrap")
    R.one("NcovJinDrop", "VI-M5-05", f"{JS}:runs.phasm-p2000-s42.auc - runs.{run}.auc",
          lambda: f(J(JS, "VI-M5-05", "runs", "phasm-p2000-s42", "auc") - J(JS, "VI-M5-05", "runs", run, "auc")))
    R.one("NcovRichDrop", "VI-M5-05", f"{DG_PHASM['p2000']}:ens.phasm.auc.mean - rj/qf95_dctrgfr_p2000.json:ens.phasm.auc.mean",
          lambda: f(auc(DG_PHASM["p2000"], "phasm", "VI-M5-05") - auc("rj/qf95_dctrgfr_p2000.json", "phasm", "VI-M5-05")))
    # VI-M5-06 / -07: ALASKA-2 and cross-source
    for code in ("p0500", "p1000", "p2000"):
        w = WORD[code]
        src = f"rj/dctrgfr_alaska75_{code}.json"
        R.one(f"NcovAlaskaAuc{w}", "VI-M5-06", f"{src}:ens.phasm.auc.mean", lambda src=src: f(auc(src, "phasm", "VI-M5-06")))
        R.trip(f"NcovAlaskaDiff{w}", "VI-M5-06", f"{src}:ens.paired_vs_phasm.juni-pub.dauc", lambda src=src: NB(src, "phasm", "juni-pub", "VI-M5-06", flip=True))
        for direction, dw in (("boss2alaska", "BossAlaska"), ("alaska2boss", "AlaskaBoss")):
            x = f"rj/xsrc_{direction}_{code}.json"
            R.trip(f"NcovXsrc{dw}Diff{w}", "VI-M5-07", f"{x}:arms.juni-pub.paired_vs_ref.{{dauc,dauc_ci95}}",
                   lambda x=x: neg3((J(x, "VI-M5-07", "arms", "juni-pub", "paired_vs_ref", "dauc"),
                                     *J(x, "VI-M5-07", "arms", "juni-pub", "paired_vs_ref", "dauc_ci95"))), kind="bootstrap")
    # VI-M5-08: mismatch
    R.one("NcovXsrcDgAlaskaTwenty", "VI-M5-08", "rj/xsrc_boss2alaska_p2000.json:arms.phasm.auc",
          lambda: f(J("rj/xsrc_boss2alaska_p2000.json", "VI-M5-08", "arms", "phasm", "auc")))
    m5 = "rj/m5_cnn.json"
    R.one("NcovSrnetMatchedTwenty", "VI-M5-08", f"{SR}:runs.phasm-p2000-s42.auc (the model applied elsewhere)",
          lambda: f(J(SR, "VI-M5-08", "runs", "phasm-p2000-s42", "auc")))
    R.one("NcovSrnetAlaskaTwenty", "VI-M5-08", f"{m5}:srnet/phasm-p2000-s42/alaska75.auc",
          lambda: f(J(m5, "VI-M5-08", "srnet/phasm-p2000-s42/alaska75", "auc")))
    R.one("NcovJinAlaskaTwenty", "VI-M5-08", f"{m5}:jin/phasm-p2000-s42/alaska75.auc",
          lambda: f(J(m5, "VI-M5-08", "jin/phasm-p2000-s42/alaska75", "auc")))

    # VI-M5-09: QF75-trained CNNs on QF95
    def qf95cnn(net: str):
        return [v["auc"] for k, v in J(m5, "VI-M5-09").items() if k.startswith(net + "/") and k.endswith("/boss95")]
    for net, nw in (("srnet", "Srnet"), ("jin", "Jin")):
        R.one(f"NcovCnnQfNinetyFive{nw}Lo", "VI-M5-09", f"{m5}:min {net}/*/boss95.auc", lambda net=net: f(min(qf95cnn(net))))
        R.one(f"NcovCnnQfNinetyFive{nw}Hi", "VI-M5-09", f"{m5}:max {net}/*/boss95.auc", lambda net=net: f(max(qf95cnn(net))))
    # VI-M5-10: the cross test (a J-UNIWARD-trained detector on Phasm)
    for code in ("p2000", "p1000", "p0500"):
        w = WORD[code]
        R.one(f"NcovCrossSrnet{w}", "VI-M5-10", f"{m5}:srnet/juni-pub-{code}-s42/boss75x.auc",
              lambda code=code: f(J(m5, "VI-M5-10", f"srnet/juni-pub-{code}-s42/boss75x", "auc")))
        R.one(f"NcovMatchedSrnet{w}", "VI-M5-10", f"{SR}:runs.phasm-{code}-s42.auc",
              lambda code=code: f(J(SR, "VI-M5-10", "runs", f"phasm-{code}-s42", "auc")))
        jk = f"jin/juni-pub-{code}-s42/boss75x" if code != "p0500" else "jin/juni-pub-p0500-from-p1000-s42/boss75x"
        R.one(f"NcovCrossJin{w}", "VI-M5-10", f"{m5}:{jk}.auc", lambda jk=jk: f(J(m5, "VI-M5-10", jk, "auc")))


BANDS = [("comfort", "Comfort"), ("caution", "Caution"), ("p0250", "TwoHalf"), ("p0500", "Five"), ("p1000", "Ten"), ("max", "Max")]


def macros_m6() -> None:
    R.head("VI-M6: large photos and the square-root law")
    man = "m0/manifests/photos_commons-phones.json"

    def photos():
        return load(man, "FINAL", "VI-M6-01")
    R.one("NphN", "VI-M6-01", f"{man}:len", lambda: count(len(photos())))
    R.one("NphModels", "VI-M6-01", f"{man}:distinct model_key", lambda: count(len({p["model_key"] for p in photos()})))
    R.one("NphUploaders", "VI-M6-01", f"{man}:distinct user", lambda: count(len({p["user"] for p in photos()})))
    mp = lambda: [p["width"] * p["height"] / 1e6 for p in photos()]  # noqa: E731
    R.one("NphMpLo", "VI-M6-01", f"{man}:min width*height/1e6", lambda: f(min(mp()), 1))
    R.one("NphMpHi", "VI-M6-01", f"{man}:max width*height/1e6", lambda: f(max(mp()), 1))
    R.one("NphMpMedian", "VI-M6-01", f"{man}:median width*height/1e6", lambda: f(st.median(mp()), 1))
    m6 = "rj/m6_stats.json"
    for arm in ("A", "B"):
        row = "VI-M6-02" if arm == "A" else "VI-M6-03"
        for band, bw in BANDS:
            key = f"{arm}_{band}"
            R.trip(f"Nph{arm}{bw}Auc", row, f"{m6}:{key}.{{choice_auc,choice_auc_ci95}}",
                   lambda key=key, row=row: (J(m6, row, key, "choice_auc"), *J(m6, row, key, "choice_auc_ci95")),
                   signed=False, kind="bootstrap within folds")
            R.one(f"Nph{arm}{bw}Pe", row, f"{m6}:{key}.choice_pe", lambda key=key, row=row: f(J(m6, row, key, "choice_pe")))
            R.one(f"Nph{arm}{bw}Kb", row, f"{m6}:{key}.payload.kb_median x 1.024 (m6_stats gives KiB; the paper uses kB)",
                  lambda key=key, row=row: f(J(m6, row, key, "payload", "kb_median") * 1.024, 1))
            R.one(f"Nph{arm}{bw}TileAuc", "VI-M6-05", f"{m6}:{key}.tile_auc", lambda key=key: f(J(m6, "VI-M6-05", key, "tile_auc")))

    def kb(key):
        return J(m6, "VI-M6-04", key, "payload", "kb_median")

    def ratio_max():  # B max vs A at the same AUC, A's payload interpolated linearly between its bands
        b_auc, b_kb = J(m6, "VI-M6-04", "B_max", "choice_auc"), kb("B_max")
        pts = sorted((J(m6, "VI-M6-04", f"A_{b}", "choice_auc"), kb(f"A_{b}")) for b, _ in BANDS)
        for (a0, k0), (a1, k1) in zip(pts, pts[1:]):
            if a0 <= b_auc <= a1:
                return b_kb / (k0 + (b_auc - a0) / (a1 - a0) * (k1 - k0))
        raise Pending("MISSING-FINAL", "VI-M6-04", m6, "B max AUC outside arm A's range")
    R.one("NphRatioTenTwoHalf", "VI-M6-04", f"{m6}:B_p1000.payload.kb_median / A_p0250.payload.kb_median",
          lambda: f(kb("B_p1000") / kb("A_p0250"), 1))
    R.one("NphRatioFiveCaution", "VI-M6-04", f"{m6}:B_p0500.payload.kb_median / A_caution.payload.kb_median",
          lambda: f(kb("B_p0500") / kb("A_caution"), 1))
    R.one("NphRatioMax", "VI-M6-04", f"{m6}:B_max kb / A kb interpolated (linear in AUC) at B_max.choice_auc", lambda: f(ratio_max(), 1))
    for pool, pw in (("top10", "TopTen"), ("max", "MaxPool")):
        R.one(f"NphA{pw}Lo", "VI-M6-05", f"{m6}:min over bands of A_<band>.photo_auc.{pool}",
              lambda pool=pool: f(min(J(m6, "VI-M6-05", f"A_{b}", "photo_auc", pool) for b, _ in BANDS)))
        R.one(f"NphA{pw}Hi", "VI-M6-05", f"{m6}:max of the same",
              lambda pool=pool: f(max(J(m6, "VI-M6-05", f"A_{b}", "photo_auc", pool) for b, _ in BANDS)))
    for key, nm in (("A_comfort", "NphAUpComfort"), ("A_max", "NphAUpMax"), ("B_comfort", "NphBUpComfort")):
        R.one(nm, "VI-M6-06", f"{m6}:{key}.same_photo_up", lambda key=key: pct(J(m6, "VI-M6-06", key, "same_photo_up"), 1))
    # VI-M6-08: nested crops
    sides = {256: "TwoFiftySix", 512: "FiveTwelve", 1024: "TenTwentyFour", 2048: "TwentyFortyEight"}
    for side, sw in sides.items():
        src = f"rj/m6sqrt_{side}.json"
        for arm, aw in (("s3", "Sthree"), ("s6", "Ssix"), ("c05", "Cfive")):
            R.one(f"NphSqrt{aw}{sw}", "VI-M6-08", f"{src}:ens.{arm}.auc.mean", lambda src=src, arm=arm: f(auc(src, arm, "VI-M6-08")))

    def factors():
        out = []
        for arm in ("s3", "s6"):
            v = [auc(f"rj/m6sqrt_{sd}.json", arm, "VI-M6-08") for sd in sides]
            out += [(v[i + 1] - 0.5) / (v[i] - 0.5) for i in range(3)]
        return out
    R.one("NphSqrtFactorLo", "VI-M6-08", "rj/m6sqrt_*.json:min step ratio of (auc - 0.5), arms s3, s6", lambda: f(min(factors()), 2))
    R.one("NphSqrtFactorHi", "VI-M6-08", "same:max", lambda: f(max(factors()), 2))
    R.trip("NphSqrtDiff", "VI-M6-08", "rj/m6sqrt_2048.json:ens.paired_vs_s3.c05.dauc", lambda: NB("rj/m6sqrt_2048.json", "s3", "c05", "VI-M6-08"))
    R.one("NphSqrtN", "VI-M6-08", "rj/m6sqrt_2048.json:n_pairs", lambda: count(J("rj/m6sqrt_2048.json", "VI-M6-08", "n_pairs")))
    R.one("NphSqrtPeSthree", "VI-M6-08", "rj/m6sqrt_2048.json:ens.s3.pe_min.mean",
          lambda: f(auc("rj/m6sqrt_2048.json", "s3", "VI-M6-08", "pe_min"), 4))
    R.one("NphSqrtNull", "VI-M6-08", "rj/m6sqrt_2048.json:ens.s3.pe_min.null_floor",
          lambda: f(auc("rj/m6sqrt_2048.json", "s3", "VI-M6-08", "null"), 4))
    rj = "rj/m6_rjca.json"
    R.one("NphRjcaN", "VI-M6-10", f"{rj}:n", lambda: count(J(rj, "VI-M6-10", "n")))
    for band, bw in (("comfort", "Comfort"), ("max", "Max")):
        R.one(f"NphRjcaAuc{bw}", "VI-M6-10", f"{rj}:{band}.auc", lambda band=band: f(J(rj, "VI-M6-10", band, "auc")))
        R.one(f"NphRjcaPe{bw}", "VI-M6-10", f"{rj}:{band}.p_e", lambda band=band: f(J(rj, "VI-M6-10", band, "p_e")))
    # VI-M6-11: capacity on phone photos (F8 rule: guard-flagged PNG rows excluded)
    cap = "campaign/f8/capacity.tsv"

    def rows(kind: str, mpv: str | None = None):
        r = [x for x in ps.capacity_rows("VI-M6-11") if x["kind"] == kind and (mpv is None or x["mp"] == mpv)]
        if not r:
            raise Pending("MISSING-FINAL", "VI-M6-11", cap, f"no rows {kind} {mpv}")
        return r

    def med(kind, field, mpv=None):
        return st.median(float(x[field]) for x in rows(kind, mpv))
    R.one("NphCapNativeN", "VI-M6-11", f"{cap}:rows kind=native", lambda: count(len(rows("native"))))
    R.one("NphCapNativeMpLo", "VI-M6-11", f"{cap}:min mp (native)", lambda: f(min(float(x["mp"]) for x in rows("native")), 1))
    R.one("NphCapNativeMpHi", "VI-M6-11", f"{cap}:max mp (native)", lambda: f(max(float(x["mp"]) for x in rows("native")), 1))
    R.one("NphCapNativeMpMedian", "VI-M6-11", f"{cap}:median mp (native)", lambda: f(med("native", "mp"), 2))
    R.one("NphCapNativeNzac", "VI-M6-11", f"{cap}:median nzac (native), millions", lambda: f(med("native", "nzac") / 1e6, 1))
    for fld, bw in (("ghostComfort", "Comfort"), ("ghostCaution", "Caution"), ("ghostMax", "Max")):
        R.one(f"NphCapNative{bw}", "VI-M6-11", f"{cap}:median {fld} (native), bytes", lambda fld=fld: count(med("native", fld)))
        R.one(f"NphCapWriterTwelve{bw}", "VI-M6-11", f"{cap}:median {fld} (jpeg, mp 12), bytes", lambda fld=fld: count(med("jpeg", fld, "12")))
        R.one(f"NphCapSiTwelve{bw}", "VI-M6-11", f"{cap}:median {fld} (png with exact-SI bands, mp 12), bytes",
              lambda fld=fld: count(med("png", fld, "12")))
    R.one("NphCapWriterTwelveNzac", "VI-M6-11", f"{cap}:median nzac (jpeg, mp 12), millions", lambda: f(med("jpeg", "nzac", "12") / 1e6, 1))
    R.one("NphCapWriterTwelveN", "VI-M6-11", f"{cap}:rows jpeg mp 12", lambda: count(len(rows("jpeg", "12"))))
    R.one("NphCapSiTwelveN", "VI-M6-11", f"{cap}:rows png mp 12 with exact-SI bands", lambda: count(len(rows("png", "12"))))
    R.one("NphCapSiExcluded", "VI-M6-11", f"{cap}:png rows without exact-SI bands (guard-flagged, excluded)",
          lambda: count(sum(1 for x in ps.read_tsv(cap, "VI-M6-11") if x["kind"] == "png" and x["ghostDeepCoverBands"] != "True")))

    def si_ratios():
        allr = ps.capacity_rows("VI-M6-11")
        jp = {(x["photo"], x["mp"]): x for x in allr if x["kind"] == "jpeg"}
        meds = []
        for fld in ("ghostComfort", "ghostCaution", "ghostMax"):
            by = defaultdict(list)
            for x in allr:
                if x["kind"] == "png" and (x["photo"], x["mp"]) in jp:
                    by[x["mp"]].append(float(x[fld]) / float(jp[(x["photo"], x["mp"])][fld]))
            meds += [st.median(v) for v in by.values()]
        return meds
    R.one("NphCapSiRatioLo", "VI-M6-11", f"{cap}:min over sizes and bands of the median per-photo png/jpeg ratio", lambda: f(min(si_ratios())))
    R.one("NphCapSiRatioHi", "VI-M6-11", f"{cap}:max of the same", lambda: f(max(si_ratios())))
    # VII-01: the bands for a user, in KB (1,000 bytes)
    R.head("VII: discussion")
    R.one("NdiscComfortKb", "VII-01", f"{cap}:median ghostComfort (native) / 1000", lambda: f(med("native", "ghostComfort") / 1000, 1))
    R.one("NdiscMaxKb", "VII-01", f"{cap}:median ghostMax (native) / 1000", lambda: f(med("native", "ghostMax") / 1000, 0))


VARIANTS = [("rclamp", "RoundClamp"), ("round", "Round"), ("nomix", "OneWidth"), ("nopair", "Unkeyed")]


def macros_m7() -> None:
    R.head("VI-M7: design ablations (Diff = variant - Phasm)")
    m7 = "rj/dctrgfr10k_m7_p2000.json"
    for arm, aw in VARIANTS:
        R.trip(f"NablDiff{aw}", "VI-M7-01", f"{m7}:ens.paired_vs_phasm.{arm}.dauc", lambda arm=arm: NB(m7, "phasm", arm, "VI-M7-01"),
               nd=4)  # W3b: four decimals, as T11a prints them
    R.one("NablPeOneWidth", "VI-M7-01", f"{m7}:ens.nomix.pe_min.mean - ens.phasm.pe_min.mean",
          lambda: s(auc(m7, "nomix", "VI-M7-01", "pe_min") - auc(m7, "phasm", "VI-M7-01", "pe_min"), 4))
    s7 = "srnet/srnet_m7_stats.json"
    for arm, aw in VARIANTS:
        key = f"m7-{arm}-p2000-s42"
        R.trip(f"NablSrnetDiff{aw}", "VI-M7-02", f"{s7}:paired_vs_release.{key}.{{dauc,dauc_ci}}",
               lambda key=key: (J(s7, "VI-M7-02", "paired_vs_release", key, "dauc"), *J(s7, "VI-M7-02", "paired_vs_release", key, "dauc_ci")),
               kind="bootstrap")
    R.one("NablSrnetTprUnkeyed", "VI-M7-02", f"{s7}:paired_vs_release.m7-nopair-p2000-s42.dtpr_1e-2",
          lambda: s(J(s7, "VI-M7-02", "paired_vs_release", "m7-nopair-p2000-s42", "dtpr_1e-2")))

    # VI-M7-03: the 10k re-pricing (m0 §4.3) prices the ablation arms at 0.20 only; the
    # 1,500 subset had all three payloads (claims sheet rev 3: 0.20 only once 10k exists)
    def rp(arms, key):
        codes = ("p2000",) if ps.exists("rj/m7_reprice_10k.json") else ("p0500", "p1000", "p2000")
        return [reprice(f"{a}/{c}", key, "VI-M7-03") for a in arms for c in codes]
    src = reprice_src()
    R.one("NablDistRoundLo", "VI-M7-03", f"{src}:min arms.{{rclamp,round}}/p*.ratio_to_ref_unr", lambda: f(min(rp(("rclamp", "round"), "ratio_to_ref_unr"))))
    R.one("NablDistRoundHi", "VI-M7-03", f"{src}:max of the same", lambda: f(max(rp(("rclamp", "round"), "ratio_to_ref_unr"))))
    R.one("NablDistRoundRndLo", "VI-M7-03", f"{src}:min arms.{{rclamp,round}}/p*.ratio_to_ref_rnd", lambda: f(min(rp(("rclamp", "round"), "ratio_to_ref_rnd"))))
    R.one("NablDistRoundRndHi", "VI-M7-03", f"{src}:max of the same", lambda: f(max(rp(("rclamp", "round"), "ratio_to_ref_rnd"))))
    R.one("NablPhasmCostlierLo", "VI-M7-03", f"{src}:1/max(ratio_to_ref_rnd) - 1, rounded variants (percent)",
          lambda: pct_num(1 / max(rp(("rclamp", "round"), "ratio_to_ref_rnd")) - 1, 1))
    R.one("NablPhasmCostlierHi", "VI-M7-03", f"{src}:1/min(ratio_to_ref_rnd) - 1 (percent)",
          lambda: pct_num(1 / min(rp(("rclamp", "round"), "ratio_to_ref_rnd")) - 1, 1))
    for arm, aw in (("rclamp", "RoundClamp"), ("round", "Round")):
        R.one(f"NablDistRnd{aw}Twenty", "VI-M7-03", f"{src}:arms.{arm}/p2000.ratio_to_ref_rnd",
              lambda arm=arm: f(reprice(f"{arm}/p2000", "ratio_to_ref_rnd", "VI-M7-03")))
    R.one("NablDistOneWidthLo", "VI-M7-03", f"{src}:min arms.nomix/p*.ratio_to_ref_unr", lambda: f(min(rp(("nomix",), "ratio_to_ref_unr"))))
    R.one("NablDistOneWidthHi", "VI-M7-03", f"{src}:max of the same", lambda: f(max(rp(("nomix",), "ratio_to_ref_unr"))))
    R.one("NablDistUnkeyedLo", "VI-M7-03", f"{src}:min arms.nopair/p*.ratio_to_ref_unr", lambda: f(min(rp(("nopair",), "ratio_to_ref_unr"))))
    R.one("NablDistUnkeyedHi", "VI-M7-03", f"{src}:max of the same", lambda: f(max(rp(("nopair",), "ratio_to_ref_unr"))))
    for code in ("p0200", "p2000", "p4000"):
        R.one(f"NablLayerTwo{WORD[code]}", "VI-M7-04", f"{reprice_src()}:layer_split.{code}.layer2_share",
              lambda code=code: pct(J(reprice_src(), "VI-M7-04", "layer_split", code, "layer2_share"), 1))
    # VI-M7-06: layer balance without the key (campaign scratch gaps/g5a; no results/ JSON yet)
    g5 = "gaps/g5a/g5a_layers.json"
    for code in ("p0500", "p1000", "p2000"):
        w = WORD[code]
        for stat, sw in (("L1minusL2_share", "A"), ("zero_up_vs_down", "Z")):
            R.one(f"NablKeyless{sw}{w}", "VI-M7-06", f"{g5}:keyless.phasm/{code}.{stat}.mean",
                  lambda code=code, stat=stat: s(J(g5, "VI-M7-06", "keyless", f"phasm/{code}", stat, "mean"), 4))
            R.one(f"NablKeyless{sw}{w}Se", "VI-M7-06", f"{g5}:keyless.phasm/{code}.{stat}.se",
                  lambda code=code, stat=stat: f(J(g5, "VI-M7-06", "keyless", f"phasm/{code}", stat, "se"), 4))
    for arm, aw in (("nopair", "Unkeyed"), ("rclamp", "RoundClamp"), ("round", "Round")):
        for stat, sw in (("L1minusL2_share", "A"), ("zero_up_vs_down", "Z")):
            R.one(f"Nabl{aw}{sw}", "VI-M7-06", f"{g5}:keyless.{arm}/p2000.{stat}.mean",
                  lambda arm=arm, stat=stat: s(J(g5, "VI-M7-06", "keyless", f"{arm}/p2000", stat, "mean"), 4))
    # VI-M7-07 / -09: constraint height
    hs = "rj/m7_hsweep.json"
    for code in ("p0500", "p1000", "p2000"):
        w = WORD[code]
        R.one(f"NablHSeven{w}", "VI-M7-07", f"{hs}:by_payload.{code}.h7.dist_ratio_to_h9_median",
              lambda code=code: f(J(hs, "VI-M7-07", "by_payload", code, "h7", "dist_ratio_to_h9_median")))
        R.one(f"NablHTwelve{w}", "VI-M7-07", f"{hs}:by_payload.{code}.h12.dist_ratio_to_h9_median",
              lambda code=code: f(J(hs, "VI-M7-07", "by_payload", code, "h12", "dist_ratio_to_h9_median")))
        R.one(f"NablHNineOverSeven{w}", "VI-M7-09", f"{hs}:by_payload.{code}.h9.dist_ratio_to_h7_median",
              lambda code=code: f(J(hs, "VI-M7-09", "by_payload", code, "h9", "dist_ratio_to_h7_median")))
    for h, hw in (("h7", "Seven"), ("h9", "Nine"), ("h12", "Twelve")):
        R.one(f"NablDbH{hw}", "VI-M7-07", f"{hs}:by_payload.p2000.{h}.d_over_bound_median",
              lambda h=h: f(J(hs, "VI-M7-07", "by_payload", "p2000", h, "d_over_bound_median")))
    R.one("NablHTwelveGain", "VI-M7-07", f"{hs}:1 - by_payload.p2000.h12.dist_ratio_to_h9_median (percent)",
          lambda: pct_num(1 - J(hs, "VI-M7-07", "by_payload", "p2000", "h12", "dist_ratio_to_h9_median"), 1))
    R.one("NablHTwelveAboveBound", "VI-M7-07", f"{hs}:by_payload.p2000.h12.d_over_bound_median - 1 (percent)",
          lambda: pct_num(J(hs, "VI-M7-07", "by_payload", "p2000", "h12", "d_over_bound_median") - 1))
    R.one("NablHN", "VI-M7-07", f"{hs}:by_payload.p2000.n", lambda: count(J(hs, "VI-M7-07", "by_payload", "p2000", "n")))
    R.one("NablIdleRows", "VI-M7-10", f"{hs}:checks.rows (h-sweep encodes)", lambda: count(J(hs, "VI-M7-10", "checks", "rows")))
    R.one("NablIdle", "VI-M7-10", f"{hs}:checks.idle_positions_all_rows", lambda: count(J(hs, "VI-M7-10", "checks", "idle_positions_all_rows")))
    # VI-M7-11: cost cross-check (campaign scratch gaps/g5c; no results/ JSON yet)
    g5c = "gaps/g5c/g5c_costs.json"
    R.one("NablCostN", "VI-M7-11", f"{g5c}:n_images", lambda: count(J(g5c, "VI-M7-11", "n_images")))
    R.one("NablCostCoeffs", "VI-M7-11", f"{g5c}:sum per_image.*.unrounded.n_ac, millions",
          lambda: f(sum(v["unrounded"]["n_ac"] for v in J(g5c, "VI-M7-11", "per_image").values()) / 1e6, 1))
    R.one("NablCostDecileLo", "VI-M7-11", f"{g5c}:min summary.unrounded.decile_median_of_image_medians",
          lambda: f(min(J(g5c, "VI-M7-11", "summary", "unrounded", "decile_median_of_image_medians"))))
    R.one("NablCostDecileHi", "VI-M7-11", f"{g5c}:max of the same",
          lambda: f(max(J(g5c, "VI-M7-11", "summary", "unrounded", "decile_median_of_image_medians"))))
    R.one("NablCostMaxDev", "VI-M7-11", f"{g5c}:summary.unrounded.max_rel_err_over_images (x 1e-3)",
          lambda: f(J(g5c, "VI-M7-11", "summary", "unrounded", "max_rel_err_over_images") * 1e3, 1))
    R.one("NablCostRoundedLo", "VI-M7-11", f"{g5c}:min summary.rounded.decile_median_of_image_medians",
          lambda: f(min(J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_medians")), 2))
    R.one("NablCostRoundedHi", "VI-M7-11", f"{g5c}:max of the same",
          lambda: f(max(J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_medians")), 2))
    # W3b number audit 3: the maximum is the ninth decile; the costliest (tenth) decile is lower
    R.one("NablCostRoundedTop", "VI-M7-11", f"{g5c}:summary.rounded.decile_median_of_image_medians[9] (costliest decile)",
          lambda: f(J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_medians")[9], 2))
    R.one("NablCostRoundedHiDecile", "VI-M7-11", f"{g5c}:1-based index of the max of decile_median_of_image_medians (ordinal word)",
          lambda: ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"][
              max(range(10), key=lambda k: J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_medians")[k])])
    R.one("NablCostRoundedPTen", "VI-M7-11", f"{g5c}:min summary.rounded.decile_median_of_image_p10",
          lambda: f(min(J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_p10")), 2))
    R.one("NablCostRoundedPNinety", "VI-M7-11", f"{g5c}:max summary.rounded.decile_median_of_image_p90",
          lambda: f(max(J(g5c, "VI-M7-11", "summary", "rounded", "decile_median_of_image_p90")), 2))


def trailer_table(row: str) -> dict:
    """m0 RESULTS §15.2 prose table (the only source of the trailer breakdown, claims VI-M9-03)."""
    t = ps.read_text("m0/RESULTS.md", row)
    out = {}
    pats = {"mpf": r"\|\s*a second JPEG \(MPF[^|]*\|\s*(\d+)\s*\|", "sef": r"\|\s*Samsung SEF trailer\s*\|\s*(\d+)\s*\|",
            "other": r"\|\s*other:[^|]*\|\s*(\d+)\s*\|", "median_kb": r"have something; median (\d+) kB",
            "past_eof": r"So in (\d+) photos the stego's MPF index points"}
    for k, p in pats.items():
        m = re.search(p, t)
        if not m:
            raise Pending("MISSING-FINAL", row, "m0/RESULTS.md §15.2", f"pattern for {k} not found")
        out[k] = int(m.group(1))
    return out


def macros_m9() -> None:
    R.head("VI-M9: side channels outside the coefficients")
    m9 = "rj/m9_stats.json"

    def sets():
        return J(m9, "VI-M9-01", "m9a_sets")

    def tot(key, fld):
        return sum(v[fld] for v in sets()[key].values())
    R.one("NscMaskImages", "VI-M9-01", f"{m9}:sum of m9a_sets.mask-*.*.images", lambda: count(sum(tot(k, "images") for k in sets() if k.startswith("mask-"))))
    R.one("NscMaskTells", "VI-M9-01", f"{m9}:sum of m9a_sets.mask-*.*.with_tell", lambda: count(sum(tot(k, "with_tell") for k in sets() if k.startswith("mask-"))))
    R.one("NscPhoneImages", "VI-M9-01", f"{m9}:sum of m9a_m6.*.images", lambda: count(sum(v["images"] for v in J(m9, "VI-M9-01", "m9a_m6").values())))
    R.one("NscPhoneChanged", "VI-M9-01", f"{m9}:sum of m9a_m6.*.dummy_coeffs_changed",
          lambda: count(sum(v["dummy_coeffs_changed"] for v in J(m9, "VI-M9-01", "m9a_m6").values())))
    for key, nm in (("nomask-plain_p0500", "NscNoMaskPlainFive"), ("nomask-plain_p1000", "NscNoMaskPlainTen"),
                    ("nomask-plain_p2000", "NscNoMaskPlainTwenty"), ("nomask-si_p1000", "NscNoMaskSiTen"),
                    ("nomask-si_p2000", "NscNoMaskSiTwenty"), ("nomask-si_p2500", "NscNoMaskSiTwentyFive"),
                    ("nomask-sh_sh3_p2000", "NscNoMaskShadows")):
        R.one(nm, "VI-M9-01", f"{m9}:m9a_sets.{key}: with_tell / images", lambda key=key: pct(tot(key, "with_tell") / tot(key, "images"), 1))
    R.one("NscDummyPhotos", "VI-M9-02", f"{m9}:m9a_m6.A_comfort.with_dummy_blocks", lambda: count(J(m9, "VI-M9-02", "m9a_m6", "A_comfort", "with_dummy_blocks")))
    R.one("NscDummyContent", "VI-M9-02", f"{m9}:m9a_m6.A_comfort.cover_dummy_ac_nonzero_images",
          lambda: count(J(m9, "VI-M9-02", "m9a_m6", "A_comfort", "cover_dummy_ac_nonzero_images")))
    R.one("NscTrailerDropped", "VI-M9-03", f"{m9}:m9c.m6-A_comfort.differing_kinds.TRAILER",
          lambda: count(J(m9, "VI-M9-03", "m9c", "m6-A_comfort", "differing_kinds", "TRAILER")))
    for k, nm in (("mpf", "NscTrailerMpf"), ("sef", "NscTrailerSef"), ("other", "NscTrailerOther"), ("median_kb", "NscTrailerMedianKb"),
                  ("past_eof", "NscMpfPastEof")):
        R.one(nm, "VI-M9-03", f"m0/RESULTS.md §15.2 (prose table; no JSON):{k}", lambda k=k: count(trailer_table("VI-M9-03")[k]))
    R.one("NscDhtComfort", "VI-M9-03", f"{m9}:m9c.m6-A_comfort.differing_kinds.DHT", lambda: count(J(m9, "VI-M9-03", "m9c", "m6-A_comfort", "differing_kinds", "DHT")))
    R.one("NscDhtMax", "VI-M9-03", f"{m9}:m9c.m6-A_max.differing_kinds.DHT", lambda: count(J(m9, "VI-M9-03", "m9c", "m6-A_max", "differing_kinds", "DHT")))

    def pad(prefix, fld="stego_above_own_cover"):
        return [v[fld] for k, v in J(m9, "VI-M9-04", "m9b").items() if k.startswith(prefix) and isinstance(v, dict)]
    for prefix, nm in (("mask-plain", "Plain"), ("mask-si", "Si"), ("juni-same", "Same")):
        R.one(f"NscPad{nm}Lo", "VI-M9-04", f"{m9}:min m9b.{prefix}_*.stego_above_own_cover", lambda prefix=prefix: pct_num(min(pad(prefix)), 1))
        R.one(f"NscPad{nm}Hi", "VI-M9-04", f"{m9}:max of the same", lambda prefix=prefix: pct_num(max(pad(prefix)), 1))
    R.one("NscPadAucLo", "VI-M9-04", f"{m9}:min m9b.*.auc", lambda: f(min(pad("", "auc"))))
    R.one("NscPadAucHi", "VI-M9-04", f"{m9}:max m9b.*.auc", lambda: f(max(pad("", "auc"))))


def macros_ab() -> None:
    R.head("Abstract: AB-05 in two decimals (the other abstract numbers use the section macros)")

    # claims rev 3 (2026-12-11): the abstract quotes the strongest count test, matched JIN-SRNet (VI-M4-16 / -17)
    R.one("NabsCountLo", "AB-05", "jin results/jin_stats.json:runs.m4-sh0v1-p1000-b64-s42.auc (2 decimals)",
          lambda: f(float(fut("jin-count", "VI-M4-17", "runs", "m4-sh0v1-p1000-b64-s42", "auc")), 2))
    R.one("NabsCountHi", "AB-05", "jin results/jin_stats.json:runs.m4-sh0v1-p1000-s1000-s42.auc (2 decimals)",
          lambda: f(float(fut("jin-count", "VI-M4-16", "runs", "m4-sh0v1-p1000-s1000-s42", "auc")), 2))
    R.one("NabsCountRichLo", "AB-05", "rj/m4_{dctr,gfr}_p1000-b64_ref0.json:min ens.sh1.auc.mean (2 decimals)",
          lambda: f(min(auc(m4src(d, "b64", 0), "sh1", "AB-05") for d in ("dctr", "gfr")), 2))
    R.one("NabsCountRichHi", "AB-05", "rj/m4_{dctr,gfr}_p1000-s1000_ref0.json:max ens.sh1.auc.mean (2 decimals)",
          lambda: f(max(auc(m4src(d, "s1000", 0), "sh1", "AB-05") for d in ("dctr", "gfr")), 2))


# =============================================================================================
# Tables
# =============================================================================================
def cell(fn, row: str) -> str:
    """A table cell: fn() -> formatted string; pending -> \\TBD{row}."""
    try:
        return fn()
    except Pending as p:
        LEDGER.add(p)
        return tbd(row)


def fmt_tri(t, nd=3, signed=True) -> str:
    m, lo, hi = t
    return f"{(s if signed else f)(m, nd)} {ci(lo, hi, nd, signed)}"


def write_tab(name: str, body: list[str], notes: list[str], size: str = r"\scriptsize", sep: str = "3pt") -> None:
    txt = [f"% {name}: generated by phasm/eval/scripts/build_paper_tables.py; do not edit.",
           "% Wrap in a table float with the caption before this \\input (IEEE order).",
           size, f"\\setlength{{\\tabcolsep}}{{{sep}}}", *body]
    if notes:
        txt += ["", "\\medskip", "\\footnotesize", "\\raggedright"]
        txt += [n + "\\par" for n in notes]
    (OUT / name).write_text("\n".join(txt) + "\n")


PLAIN_MAX, SI_MAX = 0.20, 0.25
DAG = "$^{\\dagger}$"
BEYOND_NOTE = (r"$^{\dagger}$Beyond policy (above the maximum, $p = 0.20$ plain / 0.25 with exact side information): "
               r"reported, not used in any claim.")


def plab(code: str, cap: float = PLAIN_MAX) -> str:
    """Payload label, daggered above the policy maximum."""
    return ps.rate_label(code) + (DAG if ps.RATE[code] > cap + 1e-9 else "")


def tab_t3() -> None:
    rows = []
    cols = r"@{}llccccccc@{}"
    head = [f"\\begin{{tabular}}{{{cols}}}", r"\toprule",
            r" & & \multicolumn{4}{c}{\phasm{}} & \multicolumn{3}{c}{$\Delta$AUC, \phasm{} $-$ comparison$^{b}$} \\",
            r"\cmidrule(lr){3-6}\cmidrule(l){7-9}",
            r"Detector & $p$ & AUC [95\,\%] & \PE{} & TPR$_{10^{-2}}$ & TPR$_{10^{-3}}$ & published J-UNIWARD & J-UNIWARD, \phasm{} costs & UERD \\",
            r"\midrule"]

    def xgb_block(label: str, srcmap: dict, row: str, foot: str):
        out = []
        for i, code in enumerate(M1_CODES):
            src = srcmap[code]
            a = cell(lambda: fmt_tri(auc_ci(src, "phasm", row), signed=False), row)
            pe = cell(lambda: f(auc(src, "phasm", row, "pe_min")), row)
            tp = cell(lambda: f(auc(src, "phasm", row, "tpr")), row)
            d = []
            for arm in ("juni-pub", "juni-same", "uerd"):
                d.append(cell(lambda arm=arm: fmt_tri(NB(src, "phasm", arm, row, flip=True)), row) if arm in L(src, row)["arms"] else DASH)
            out.append(f"{label + foot if i == 0 else ''} & {plab(code)} & {a} & {pe} & {tp} & {DASH} & {' & '.join(d)} \\\\")
        return out

    rows += xgb_block("Histogram", HIST_SRC, "VI-M1-11", "$^{c}$")
    rows.append(r"\midrule")
    rows += xgb_block("Low-order", LO_SRC, "VI-M1-11", "$^{c}$")
    for det, label in (("dctr", "DCTR"), ("gfr", "GFR")):
        rows.append(r"\midrule")
        for i, code in enumerate(M1_CODES):
            ph = f"rj/{det}10k_sim_{code}.json"
            dr = f"dr/{det}10k_sim_{code}.json"
            a = cell(lambda: fmt_tri(auc_ci(ph, "phasm", "VI-M1-02"), signed=False), "VI-M1-02")
            pe = cell(lambda: f(auc(ph, "phasm", "VI-M1-02", "pe_min")), "VI-M1-02")
            tp = cell(lambda: f(auc(ph, "phasm", "VI-M1-02", "tpr")), "VI-M1-02")
            d = [cell(lambda arm=arm: fmt_tri(NB(dr, "phasm", arm, "VI-M1-07", flip=True)), "VI-M1-07") if arm in SIM_ARMS[code] else DASH
                 for arm in ("juni-pub", "juni-same", "uerd")]
            rows.append(f"{label + '$^{d}$' if i == 0 else ''} & {plab(code)} & {a} & {pe} & {tp} & {DASH} & {' & '.join(d)} \\\\")
    rows.append(r"\midrule")
    for i, code in enumerate(M1_CODES):
        ph = DG_PHASM[code]
        a = cell(lambda: fmt_tri(auc_ci(ph, "phasm", "VI-M1-01"), signed=False), "VI-M1-01")
        pe = cell(lambda: f(auc(ph, "phasm", "VI-M1-01", "pe_min")), "VI-M1-01")
        tp = cell(lambda: f(auc(ph, "phasm", "VI-M1-01", "tpr")), "VI-M1-01")
        cmp_src, arms = DG_CMP[code]
        d = []
        for arm in ("juni-pub", "juni-same", "uerd"):
            if code == "p2000" and arm == "juni-same":
                d.append(cell(lambda: fmt_tri(NB(DG_SAME_2000, "phasm", "juni-same", "VI-M1-05", flip=True)), "VI-M1-05"))
            elif arm in arms:
                rr = "VI-M1-06" if arm == "juni-pub" else ("VI-M1-08" if arm == "uerd" else "VI-M1-05")
                d.append(cell(lambda arm=arm, rr=rr: fmt_tri(NB(cmp_src, "phasm", arm, rr, flip=True)), rr))
            else:
                d.append(DASH)
        rows.append(f"{'DCTR+GFR$^{d}$' if i == 0 else ''} & {plab(code)} & {a} & {pe} & {tp} & {DASH} & {' & '.join(d)} \\\\")
    rows.append(r"\midrule")
    for i, code in enumerate(("p0500", "p1000", "p2000")):
        ph, dr = f"rj/sca10k_{code}.json", f"dr/sca10k_{code}.json"
        a = cell(lambda: fmt_tri(auc_ci(ph, "phasm", "VI-M1-03"), signed=False), "VI-M1-03")
        pe = cell(lambda: f(auc(ph, "phasm", "VI-M1-03", "pe_min")), "VI-M1-03")
        tp = cell(lambda: f(auc(ph, "phasm", "VI-M1-03", "tpr")), "VI-M1-03")
        d = [cell(lambda arm=arm: fmt_tri(NB(dr, "phasm", arm, "VI-M1-07", flip=True)), "VI-M1-07") for arm in ("juni-pub", "juni-same", "uerd")]
        rows.append(f"{'SCA-GFR$^{d}$' if i == 0 else ''} & {plab(code)} & {a} & {pe} & {tp} & {DASH} & {' & '.join(d)} \\\\")
    rows.append(r"\midrule")
    for i, code in enumerate(M1_CODES):
        row = "VI-M1-14"
        if code == "p0200":
            a = cell(lambda: fmt_tri((J(SR, row, "runs", "phasm-p0200-s42", "auc"), *J(SR, row, "runs", "phasm-p0200-s42", "auc_ci")), signed=False), row)
            pe = cell(lambda: f(J(SR, row, "runs", "phasm-p0200-s42", "pe_min")), row)
            tp = cell(lambda: f(J(SR, row, "runs", "phasm-p0200-s42", "tpr_1e-2")), row)
            tm = cell(lambda: f(J(SR, row, "runs", "phasm-p0200-s42", "tpr_1e-3")), row)
            dp = cell(lambda: fmt_tri(neg3((J(SR, row, "paired_vs_release", "p0200-s42", "juni-pub", "dauc"),
                                            *J(SR, row, "paired_vs_release", "p0200-s42", "juni-pub", "dauc_ci")))) + "$^{e}$", row)
            ds = DASH
            a = a + "$^{e}$"  # one seed at 0.02
        else:
            a = cell(lambda: pm(*mean_sd(srnet_seeds("phasm", code, "auc", row))), row)
            pe = cell(lambda: pm(*mean_sd(srnet_seeds("phasm", code, "pe_min", row))), row)
            tp = cell(lambda: pm(*mean_sd(srnet_seeds("phasm", code, "tpr_1e-2", row))), row)
            tm = cell(lambda: pm(*mean_sd(srnet_seeds("phasm", code, "tpr_1e-3", row))), row)
            dp = cell(lambda: pm(*mean_sd([-J(SR, "VI-M1-15", "paired_vs_release", f"{code}-s{sd}", "juni-pub", "dauc") for sd in SEEDS]),
                                 signed=True), "VI-M1-15")
            dm = J(SR, "VI-CL-10", "dmatch")
            seeds = [sd for sd in SEEDS if f"{code}-s{sd}" in dm]
            if len(seeds) == 3:
                ds = cell(lambda: pm(*mean_sd([dm[f"{code}-s{sd}"]["gap_juni-same"]["dauc"] for sd in seeds]), signed=True), "VI-CL-10")
            elif seeds:
                g = dm[f"{code}-s{seeds[0]}"]["gap_juni-same"]
                ds = fmt_tri(ps.boot(g["dauc"], g["dauc_ci"], flip=False)) + "$^{e}$"
            else:
                ds = DASH
        rows.append(f"{'SRNet$^{f}$' if i == 0 else ''} & {plab(code)} & {a} & {pe} & {tp} & {tm} & {dp} & {ds} & {DASH} \\\\")
    rows.append(r"\midrule")
    jin = [("p0500", "phasm-p0500-from-p1000-s42", "juni-pub-p0500-from-p1000-s42 - phasm-p0500-from-p1000-s42"),
           ("p1000", "phasm-p1000-s42", "juni-pub-p1000-s42 - phasm-p1000-s42"),
           ("p2000", "phasm-p2000-s42", "juni-pub-p2000-s42 - phasm-p2000-s42")]
    for i, (code, run, pair) in enumerate(jin):
        row = "VI-M1-17"
        a = cell(lambda: fmt_tri((J(JS, row, "runs", run, "auc"), *J(JS, row, "runs", run, "auc_ci")), signed=False), row)
        pe = cell(lambda: f(J(JS, row, "runs", run, "pe_min")), row)
        tp = cell(lambda: f(J(JS, row, "runs", run, "tpr_1e-2")), row)
        tm = cell(lambda: f(J(JS, row, "runs", run, "tpr_1e-3")), row)
        dp = cell(lambda: fmt_tri(neg3((J(JS, "VI-M1-18", "paired", pair, "dauc"), *J(JS, "VI-M1-18", "paired", pair, "dauc_ci")))), "VI-M1-18")
        lab = plab(code) + ("$^{h}$" if code == "p0500" else "")
        rows.append(f"{'JIN-SRNet$^{g}$' if i == 0 else ''} & {lab} & {a} & {pe} & {tp} & {tm} & {dp} & {DASH} & {DASH} \\\\")
    body = head + rows + [r"\bottomrule", r"\end{tabular}"]
    notes = [
        r"BOSSbase 1.01, 512$\times$512 gray, QF\,75. $p$: frame bits per non-zero AC coefficient. AUC: 0.5 = chance. "
        r"\PE{}: mean of the false-alarm and missed-detection rates at the best threshold on the test fold (biased low; null floor NULLFLOOR, NULLTWO at $p = 0.02$). "
        r"TPR$_{10^{-k}}$: detection rate at false-alarm rate $10^{-k}$. --: arm not run.",
        r"$^{b}$Positive: \phasm{} is the more detectable. Feature detectors: mean over 5 folds $\times$ 3 seeds with the "
        r"Nadeau--Bengio 95\,\% interval; all arms paired on the same images; FLD-ensemble rows fitted at one $d_{\mathrm{sub}}$ "
        r"(absolute ensemble AUCs carry about $\pm$0.01 from the $d_{\mathrm{sub}}$ search). J-UNIWARD and UERD are "
        r"simulated at \phasm{}'s per-image frame size; they change DC coefficients, \phasm{} does not.",
        r"$^{c}$First-order 92-d $|c|$ histogram / 3,694-d low-order set (SPAM, DCT histograms, LSB statistics), gradient-boosted trees.",
        r"$^{d}$Kodovsk\'y FLD ensemble; SCA-GFR is selection-channel-aware (the public cost function).",
        r"$^{e}$One seed, image bootstrap.",
        r"$^{f}$Matched SRNet, mean $\pm$ sd over three training seeds; NTRAIN training pairs, no augmentation.",
        r"$^{g}$Fine-tuned from the authors' JIN weights, one seed, image bootstrap.",
        r"$^{h}$Both arms trained from their own $p = 0.10$ model (J-UNIWARD did not learn from the JIN weights at 0.05).",
        BEYOND_NOTE,
    ]
    nf = cell(lambda: f(auc(DG_PHASM["p0500"], "phasm", "VI-SET-09", "null")), "VI-SET-09")
    nf2 = cell(lambda: f(auc(DG_PHASM["p0200"], "phasm", "VI-SET-09", "null")), "VI-SET-09")
    ntr = cell(lambda: count(len(ps.load("srnet-split/boss10k_srnet_split.json", "FINAL", "VI-SET-11")["train"])), "VI-SET-11")
    notes = [n.replace("NULLFLOOR", nf).replace("NULLTWO", nf2).replace("NTRAIN", ntr) for n in notes]
    write_tab("tab_t3_main.tex", body, notes, sep="2.4pt")


def tab_t4() -> None:
    # (a) grid
    body = [r"\begin{tabular}{@{}lcccccccc@{}}", r"\toprule",
            r" & \multicolumn{3}{c}{DCTR} & \multicolumn{3}{c}{GFR} & \multicolumn{2}{c}{GFR, TPR$_{10^{-2}}$} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9}",
            r"$p$ & plain & exact SI & $\Delta$AUC [NB] & plain & exact SI & $\Delta$AUC [NB] & plain & exact SI \\"]
    for qw, pat, qlab, row in (("75", "dr/m2_si75_{det}_{code}.json", "QF\\,75 (BOSSbase, cover writer)", "VI-M2-01"),
                                ("92", "rj/m2qf_si92_{det}_{code}.json", "QF\\,92 (BOSSbase, cover writer)", "VI-M2-02")):
        body += [r"\midrule", f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{qlab}}}}} \\\\"]
        for code in ps.CODES:
            c = [ps.rate_label(code)]
            mn = DAG if ps.RATE[code] > PLAIN_MAX + 1e-9 else ""   # plain beyond its maximum
            mx = DAG if ps.RATE[code] > SI_MAX + 1e-9 else ""      # exact SI beyond its maximum
            md = mn or mx                                           # a difference with a beyond-policy arm
            for det in ("dctr", "gfr"):
                src = pat.format(det=det, code=code)
                c.append(cell(lambda: f(auc(src, "N", row)) + mn, row))
                c.append(cell(lambda: f(auc(src, "X", row)) + mx, row))
                c.append(cell(lambda: fmt_tri(NB(src, "N", "X", row)) + md, row))
            src = pat.format(det="gfr", code=code)
            c.append(cell(lambda: f(auc(src, "N", "VI-M2-04", "tpr")) + mn, "VI-M2-04"))
            c.append(cell(lambda: f(auc(src, "X", "VI-M2-04", "tpr")) + mx, "VI-M2-04"))
            body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    notes = [r"Plain: \phasm{} on the cover JPEG (maximum $p = 0.20$). Exact SI: the same cover written by \phasm{}'s writer from "
             r"the raw pixels, embedded with exact side information (maximum $p = 0.25$); $p$ above a maximum is beyond policy. "
             r"$\Delta$AUC = exact SI $-$ plain, paired, Nadeau--Bengio 95\,\% interval; one $d_{\mathrm{sub}}$ per comparison "
             r"(if that size suits exact SI worse, its AUC is understated and the advantage overstated; not checked on these sets). QF\,92 GFR quantisation steps are interpolated.", BEYOND_NOTE]
    write_tab("tab_t4a_si_grid.tex", body, notes, sep="2.4pt")

    # (b) guard block
    body = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
            r"Detector & $p$ & guarded & unguarded & $\Delta$AUC [NB] \\", r"\midrule"]
    for det, label, pat in (("hist", "First-order histogram", "rj/m2_gD_hist_{code}.json"), ("4e", "Low-order features", "rj/m2_gD_4e_{code}.json"),
                            ("dctr", "DCTR", "rj/m2qf_gD_dctr_{code}.json"), ("gfr", "GFR$^{a}$", "rj/m2qf_gD_gfr_{code}.json")):
        for i, code in enumerate(("p0500", "p1000", "p2000")):
            src = pat.format(code=code)
            row = "VI-M2-10" if code == "p2000" else "VI-M2-14"
            gmark = "$^{\\dagger}$" if code == "p2000" else ""  # guarded at 0.20 > the guard version's maximum 0.10
            c = [label if i == 0 else "", ps.rate_label(code), cell(lambda gmark=gmark: f(auc(src, "Dg", row)) + gmark, row),
                 cell(lambda: f(auc(src, "D", row)), row), cell(lambda gmark=gmark: fmt_tri(NB(src, "Dg", "D", row)) + gmark, row)]
            body.append(" & ".join(c) + r" \\")
        body.append(r"\midrule" if det != "gfr" else "")
    body = [b for b in body if b] + [r"\bottomrule", r"\end{tabular}"]
    gc = {}
    for name in ("boss-pgm", "dec75", "dec95", "og75-40_pgm", "og75-33_pgm", "og75-44_pgm", "og95-33_pgm", "rs95_pgm"):
        gc[name] = cell(lambda name=name: "{} of {}".format(*(count(x) for x in ps.guard_count(name, "VI-M2-09"))), "VI-M2-09")
    notes = [r"BOSSbase QF\,95 JPEGs decoded at the same size and used as precovers (QF\,92 re-encode). The measured build "
             r"gives such a cover no side information; the current code realigns it instead (not measured on these covers). Guarded: the decoded-JPEG "
             r"test fires and the encode runs without side information; unguarded: test removed, the decoded pixels used as "
             r"side information. $\Delta$AUC = unguarded $-$ guarded, Nadeau--Bengio 95\,\%. "
             r"Test firing: raw pixels " + gc["boss-pgm"] + r"; QF\,75 decodes " + gc["dec75"] + r"; QF\,95 decodes " + gc["dec95"]
             + r"; shift (4,\,0) " + gc["og75-40_pgm"] + r"; shifts (3,\,3) / (4,\,4) " + gc["og75-33_pgm"] + " / " + gc["og75-44_pgm"]
             + r"; QF\,95 shift (3,\,3) " + gc["og95-33_pgm"] + r"; resampled " + gc["rs95_pgm"] + ".",
             r"$^{\dagger}$Beyond policy: the measured build caps a flagged cover at $p = 0.10$ (nzAC/10). "
             r"$^{a}$GFR does not see the unguarded encode (its changes point back toward the decoded image); the verdict uses the strongest detector."]
    write_tab("tab_t4b_si_guard.tex", body, notes)

    # (c) off-grid decodes
    body = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
            r"Source & & plain & $\Delta$, SI 0.20 & $\Delta$, SI 0.25 \\", r"\midrule"]
    labels = {"og75-33": "75, (3,\\,3)", "og75-44": "75, (4,\\,4)", "og95-33": "95, (3,\\,3)", "rs95": "95, resampled"}
    for o, lab in labels.items():
        for i, det in enumerate(("dctr", "gfr")):
            src = f"rj/m2qf_{o}_{det}.json"
            c = [lab if i == 0 else "", det.upper(), cell(lambda: f(auc(src, "N20", "VI-M2-11")), "VI-M2-11"),
                 cell(lambda: fmt_tri(NB(src, "N20", "X20", "VI-M2-11")), "VI-M2-11"),
                 cell(lambda: fmt_tri(NB(src, "N20", "X25", "VI-M2-11")), "VI-M2-11")]
            body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    xlo = cell(lambda: f(min(auc(f"rj/m2_{o}_{d}.json", a, "VI-M2-11") for o in labels for d in ("hist", "4e") for a in ("N20", "X20", "X25"))), "VI-M2-11")
    xhi = cell(lambda: f(max(auc(f"rj/m2_{o}_{d}.json", a, "VI-M2-11") for o in labels for d in ("hist", "4e") for a in ("N20", "X20", "X25"))), "VI-M2-11")
    notes = [r"Decoded JPEGs the decoded-JPEG test does not flag, used as precovers: source quality factor and shift (rows "
             r"by pixels) or resampling. Plain: AUC of plain embedding at 0.20. $\Delta$: exact side information at 0.20 or "
             r"0.25 $-$ plain at 0.20, paired, Nadeau--Bengio 95\,\%. First-order histogram and low-order features: AUC " + xlo + "--" + xhi
             + r" on every arm. One crop per source quality and one resample."]
    write_tab("tab_t4c_si_offgrid.tex", body, notes, sep="2pt")

    # (d) SRNet cross-check
    sm2 = "srnet/srnet_m2_stats.json"
    body = [r"\begin{tabular}{@{}lc@{}}", r"\toprule", r"Comparison & $\Delta$AUC [95\,\%] \\", r"\midrule"]
    for key, lab in (("q75_Xp0500_vs_Np0500", "QF\\,75, exact SI $-$ plain, 0.05"), ("q75_Xp1000_vs_Np1000", "QF\\,75, exact SI $-$ plain, 0.10"),
                     ("q75_Xp2000_vs_Np2000", "QF\\,75, exact SI $-$ plain, 0.20"), ("q92_Xp2000_vs_Np2000", "QF\\,92, exact SI $-$ plain, 0.20"),
                     ("q75_Xp2500_vs_Np2000", "QF\\,75, exact SI 0.25 $-$ plain 0.20"), ("q92_Xp2500_vs_Np2000", "QF\\,92, exact SI 0.25 $-$ plain 0.20")):
        body.append(f"{lab} & " + cell(lambda key=key: fmt_tri((J(sm2, "VI-M2-08", "paired", key, "dauc"), *J(sm2, "VI-M2-08", "paired", key, "dauc_ci"))),
                                       "VI-M2-08") + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    notes = [r"Matched SRNet, one seed, image bootstrap. Direction only: the exact-SI runs barely left the plain initialisation."]
    write_tab("tab_t4d_si_srnet.tex", body, notes)


def tab_t5() -> None:
    body = [r"\begin{tabular}{@{}llccc@{}}", r"\toprule",
            r"$p$ & & alone & $\Delta$, one shadow & $\Delta$, three shadows \\", r"\midrule"]
    m3s = "srnet/srnet_m3_stats.json"
    for j, code in enumerate(("p2000", "p1000", "p0500")):
        dets = [("dctr", "DCTR", "dr"), ("gfr", "GFR", "dr")] + ([("dctrgfr", "DCTR+GFR", "dr")] if code == "p2000" else []) + \
               [("4e", "Low-ord.", "rj"), ("hist", "Hist.", "rj")]
        for i, (det, lab, pre) in enumerate(dets):
            src = f"{pre}/m3_{det}_{code}.json"
            row = "VI-M3-02" if det == "dctrgfr" else ("VI-M3-04" if pre == "rj" else "VI-M3-03")
            has3 = code != "p0500"
            c = [ps.rate_label(code) if i == 0 else "", lab, cell(lambda: f(auc(src, "sh0", row)), row),
                 cell(lambda: fmt_tri(NB(src, "sh0", "sh1", row)), row),
                 cell(lambda: fmt_tri(NB(src, "sh0", "sh3", row)), row) if has3 else DASH]
            body.append(" & ".join(c) + r" \\")
        has3 = code != "p0500"
        c = ["", "SRNet$^{a}$", cell(lambda: f(J(m3s, "VI-M3-06", "runs", f"m3-sh0-{code}-s42", "auc")), "VI-M3-06"),
             cell(lambda: fmt_tri((J(m3s, "VI-M3-06", "paired", code, "m3-sh1_vs_m3-sh0", "dauc"),
                                   *J(m3s, "VI-M3-06", "paired", code, "m3-sh1_vs_m3-sh0", "dauc_ci"))), "VI-M3-06"),
             cell(lambda: fmt_tri((J(m3s, "VI-M3-06", "paired", code, "m3-sh3_vs_m3-sh0", "dauc"),
                                   *J(m3s, "VI-M3-06", "paired", code, "m3-sh3_vs_m3-sh0", "dauc_ci"))), "VI-M3-06") if has3 else DASH]
        body.append(" & ".join(c) + r" \\")
        if j < 2:
            body.append(r"\midrule")
    body += [r"\bottomrule", r"\end{tabular}"]
    t = "srnet/srnet_m3m4_tail_stats.json"
    three = cell(lambda: pm(J(t, "VI-M3-05", "m3_seed_summary", "dauc_mean"), J(t, "VI-M3-05", "m3_seed_summary", "dauc_sd"), signed=True), "VI-M3-05")
    notes = [r"The same total payload $p$ in one message (alone: its AUC), a primary plus one shadow, or a primary plus three shadows (BOSSbase "
             r"QF\,75; covers with too few non-zero AC coefficients for every layer dropped from all arms, so the 0.10 and 0.05 sets lean to covers with many). "
             r"$\Delta$AUC = with shadows $-$ alone; DCTR, GFR, DCTR+GFR (FLD ensembles), low-order features and first-order histogram (gradient-boosted trees): Nadeau--Bengio 95\,\%.",
             r"$^{a}$One seed, image bootstrap; one shadow at 0.20 over three seeds: " + three + r" (mean $\pm$ sd)."]
    write_tab("tab_t5a_shadows.tex", body, notes, sep="2pt")

    # (b) count tests
    tests = [("0 vs 1", 0, "sh1"), ("0 vs 2", 0, "sh2"), ("0 vs 3", 0, "sh3"), ("1 vs 2", 1, "sh2"), ("2 vs 3", 2, "sh3")]
    sizes = [("b64", "64\\,B"), ("s0250", "0.025"), ("s0500", "0.05"), ("s1000", "0.10")]
    body = [r"\begin{tabular}{@{}llccccccccc@{}}", r"\toprule",
            r"Test & Shadow & DCTR & GFR & DCTR+GFR$^{b}$ & Low-order & Histogram & Estimator$^{c}$ & SRNet$^{d}$ & JIN-SRNet$^{d}$ & Key-derived$^{e}$ \\",
            r"\midrule"]
    q = "rj/m4_quant.json"
    wb = "rj/m4_whitebox_auc.json"
    srt = "srnet/srnet_m3m4_tail_stats.json"
    for ti, (tlab, k, arm) in enumerate(tests):
        for si, (size, slab) in enumerate(sizes):
            if size == "s1000" and arm == "sh3":
                continue
            beyond = (size, k, arm) in BEYOND
            mark = "$^{\\dagger}$" if beyond else ""

            def m4(det, size=size, k=k, arm=arm):
                src = m4src(det, size, k)
                return cell(lambda: f(auc(src, arm, "VI-M4-03" if k == 0 else ("VI-M4-02" if k == 1 else "VI-M4-04"))) + mark, "VI-M4-03")
            c = [tlab if si == 0 else "", slab, m4("dctr"), m4("gfr")]
            if k in (0, 1):  # W3b: ref0 holds 0 vs 1 / 2 / 3, ref1 holds 1 vs 2 (run_m4_dctrgfr.py)
                src = m4src("dctrgfr", size, k)
                c.append(cell(lambda src=src: f(float(get(ps.future("dg-count", "VI-M4-18", src), "ens", arm, "auc", "mean",
                                                          status="PENDING-COUNT", row="VI-M4-18", src=src))) + mark, "VI-M4-18"))
            else:
                c.append(DASH)
            c += [m4("4e"), m4("hist") if not (size == "s1000" and k == 2) else DASH]
            qkey = f"p1000-{size}_sh{k}_vs_{arm}"
            adjacent = (k, arm) in ((0, "sh1"), (1, "sh2"), (2, "sh3"))
            c.append(cell(lambda qkey=qkey: f(J(q, "VI-M4-08", "tests", qkey, "auc")) + mark, "VI-M4-08") if adjacent else DASH)
            if k == 1 and size != "s0250":
                run = f"m4-sh1v2-{size}-s42"
                c.append(cell(lambda run=run: f(J(srt, "VI-M4-11", "runs", run, "auc")) + mark, "VI-M4-11"))
            else:
                c.append(DASH)
            if k == 0 and arm == "sh1" and size in ("b64", "s1000"):
                run = f"m4-sh0v1-p1000-{size}-s42"
                row = "VI-M4-16" if size == "s1000" else "VI-M4-17"
                c.append(cell(lambda run=run, row=row: f(fut("jin-count", row, "runs", run, "auc")), row))
            else:
                c.append(DASH)
            pk = f"{size}:sh{k}_vs_{arm}_{size}" if k == 0 else f"{size}:sh{k}_{size}_vs_{arm}_{size}"

            def keyaware(pk=pk):
                st_ = J(wb, "VI-M4-09", "pairs", pk, "stats")
                v = [x["auc"] for x in st_.values() if x["group"] == "attack"]
                return f(min(v)) + "--" + f(max(v))
            c.append(cell(lambda: keyaware() + mark, "VI-M4-09") if (k, arm) in ((0, "sh1"), (1, "sh2"), (2, "sh3")) else DASH)
            body.append(" & ".join(c) + r" \\")
        if ti < len(tests) - 1:
            body.append(r"\midrule")
    body += [r"\bottomrule", r"\end{tabular}"]
    dg_pending = any("\\TBD{VI-M4-18}" in b_ for b_ in body)
    note_b = (r"$^{b}$Pending (queued after the one-$d_{\mathrm{sub}}$ re-run). " if dg_pending
              else r"$^{b}$FLD ensemble on the DCTR and GFR features together, own $d_{\mathrm{sub}}$ search. ")
    notes = [r"Count tests on BOSSbase QF\,75: every arm carries the same primary (\phasm{} at 0.10); shadows of 64\,B or "
             r"0.025 / 0.05 / 0.10 bits per non-zero AC coefficient. Each entry is the AUC of its own classifier "
             r"(feature detectors: own $d_{\mathrm{sub}}$ search, $\pm$0.01). $^{\dagger}$Beyond policy: the shadows exceed the policy maximum on every cover (two of 0.10, three of 0.05); "
             r"two / three 64\,B shadows exceed it on 11\,\% / 27\,\% of the covers (not marked).",
             note_b + r"$^{c}$Payload estimator trained on \phasm{} alone (no shadow data), image bootstrap. "
             r"$^{d}$One seed. $^{e}$Range over the seven key-derived statistics of the informed coercer."]
    write_tab("tab_t5b_count.tex", body, notes)


def tab_t6() -> None:
    body = [r"\begin{tabular}{@{}llcccccc@{}}", r"\toprule",
            r"Detector & $p$ & AUC [95\,\%] & \PE{} & TPR$_{10^{-2}}$ & $\Delta$AUC J-UNIWARD$^{a}$ & share closed$^{b}$ & rest$^{b}$ \\",
            r"\midrule"]
    for di, (det, lab) in enumerate((("dctr", "DCTR"), ("gfr", "GFR"), ("dctrgfr", "DCTR+GFR"))):
        codes = ("p0500", "p1000", "p2000", "p4000") if det != "dctrgfr" else ("p0500", "p1000", "p2000")
        for i, code in enumerate(codes):
            ph, dr = f"rj/qf95_{det}_{code}.json", f"dr/qf95_{det}_{code}.json"
            c = [lab if i == 0 else "", plab(code), cell(lambda: fmt_tri(auc_ci(ph, "phasm", "VI-M5-01"), signed=False), "VI-M5-01"),
                 cell(lambda: f(auc(ph, "phasm", "VI-M5-01", "pe_min")), "VI-M5-01"), cell(lambda: f(auc(ph, "phasm", "VI-M5-01", "tpr")), "VI-M5-01"),
                 cell(lambda: fmt_tri(NB(dr, "phasm", "juni-pub", "VI-M5-02", flip=True)), "VI-M5-02")]
            if code in ("p1000", "p2000"):
                cl = f"dr/qf95cl_{det}_{code}.json"
                c.append(cell(lambda: pct(1 + NB(cl, "phasm", "juni-dmatch", "VI-CL-11", flip=True)[0] / NB(cl, "phasm", "juni-same", "VI-CL-11")[0]), "VI-CL-11"))
                c.append(cell(lambda: fmt_tri(NB(cl, "phasm", "juni-dmatch", "VI-CL-11", flip=True)), "VI-CL-11"))
            else:
                c += [DASH, DASH]
            body.append(" & ".join(c) + r" \\")
        body.append(r"\midrule")
    run, pair = "qf95/phasm-p2000-s42", "qf95/juni-pub-p2000-s42 - phasm-p2000-s42"
    c = ["JIN-SRNet$^{c}$", "0.20", cell(lambda: fmt_tri((J(JS, "VI-M5-04", "runs", run, "auc"), *J(JS, "VI-M5-04", "runs", run, "auc_ci")), signed=False), "VI-M5-04"),
         cell(lambda: f(J(JS, "VI-M5-04", "runs", run, "pe_min")), "VI-M5-04"), cell(lambda: f(J(JS, "VI-M5-04", "runs", run, "tpr_1e-2")), "VI-M5-04"),
         cell(lambda: fmt_tri(neg3((J(JS, "VI-M5-04", "paired", pair, "dauc"), *J(JS, "VI-M5-04", "paired", pair, "dauc_ci")))), "VI-M5-04"), DASH, DASH]
    body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    notes = [r"BOSSbase QF\,95. $^{a}$\phasm{} $-$ published J-UNIWARD, paired (positive: \phasm{} more detectable); feature detectors Nadeau--Bengio 95\,\% at one $d_{\mathrm{sub}}$. "
             r"$^{b}$Coding loss: share of the gap to J-UNIWARD with \phasm{}'s costs (not shown) closed by J-UNIWARD at \phasm{}'s distortion, and the rest "
             r"(\phasm{} $-$ that arm). $^{c}$One seed, image bootstrap.", BEYOND_NOTE]
    write_tab("tab_t6a_qf95.tex", body, notes)

    body = [r"\begin{tabular}{@{}lcccccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{ALASKA-2, matched$^{a}$} & \multicolumn{2}{c}{BOSSbase $\rightarrow$ ALASKA-2$^{b}$} & \multicolumn{2}{c}{ALASKA-2 $\rightarrow$ BOSSbase$^{b}$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
            r"$p$ & AUC & $\Delta$AUC [NB] & AUC & $\Delta$AUC [boot] & AUC & $\Delta$AUC [boot] \\", r"\midrule"]
    for code in ("p0500", "p1000", "p2000"):
        a = f"rj/dctrgfr_alaska75_{code}.json"
        c = [ps.rate_label(code), cell(lambda: f(auc(a, "phasm", "VI-M5-06")), "VI-M5-06"), cell(lambda: fmt_tri(NB(a, "phasm", "juni-pub", "VI-M5-06", flip=True)), "VI-M5-06")]
        for d in ("boss2alaska", "alaska2boss"):
            x = f"rj/xsrc_{d}_{code}.json"
            c.append(cell(lambda x=x: f(J(x, "VI-M5-07", "arms", "phasm", "auc")), "VI-M5-07"))
            c.append(cell(lambda x=x: fmt_tri(neg3((J(x, "VI-M5-07", "arms", "juni-pub", "paired_vs_ref", "dauc"),
                                                    *J(x, "VI-M5-07", "arms", "juni-pub", "paired_vs_ref", "dauc_ci95")))), "VI-M5-07"))
        body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    na = cell(lambda: count(J("rj/dctrgfr_alaska75_p2000.json", "VI-M5-06", "n_pairs")), "VI-M5-06")
    nt = cell(lambda: count(0.8 * J("rj/dctrgfr_alaska75_p2000.json", "VI-M5-06", "n_pairs")), "VI-M5-06")
    notes = [r"DCTR+GFR, QF\,75; AUC of \phasm{}; $\Delta$AUC = \phasm{} $-$ published J-UNIWARD (positive: \phasm{} more detectable). "
             r"$^{a}$" + na + r" gray ALASKA-2 covers, about " + nt + r" training pairs per fold (5 folds), Nadeau--Bengio 95\,\%. "
             r"$^{b}$Trained on one source, applied to the other; image bootstrap over the target images."]
    write_tab("tab_t6b_alaska.tex", body, notes)

    m5 = "rj/m5_cnn.json"
    body = [r"\begin{tabular}{@{}llcccc@{}}", r"\toprule",
            r"Detector & $p$ & matched & on ALASKA-2 & on QF\,95 & trained on J-UNIWARD \\", r"\midrule"]
    for ni, (net, lab) in enumerate((("srnet", "SRNet"), ("jin", "JIN-SRNet"))):
        for i, code in enumerate(("p0500", "p1000", "p2000")):
            run = f"phasm-{code}-s42" if not (net == "jin" and code == "p0500") else "phasm-p0500-from-p1000-s42"
            jrun = f"juni-pub-{code}-s42" if not (net == "jin" and code == "p0500") else "juni-pub-p0500-from-p1000-s42"
            mt = SR if net == "srnet" else JS
            c = [lab if i == 0 else "", ps.rate_label(code), cell(lambda: f(J(mt, "VI-M5-08", "runs", run, "auc")), "VI-M5-08"),
                 cell(lambda: f(J(m5, "VI-M5-08", f"{net}/{run}/alaska75", "auc")), "VI-M5-08"),
                 cell(lambda: f(J(m5, "VI-M5-09", f"{net}/{run}/boss95", "auc")), "VI-M5-09"),
                 cell(lambda: f(J(m5, "VI-M5-10", f"{net}/{jrun}/boss75x", "auc")), "VI-M5-10")]
            body.append(" & ".join(c) + r" \\")
        if ni == 0:
            body.append(r"\midrule")
    body += [r"\bottomrule", r"\end{tabular}"]
    notes = [r"AUC on \phasm{} stego. Matched: trained and tested on BOSSbase QF\,75 \phasm{}; the same model applied to "
             r"ALASKA-2 gray and to BOSSbase QF\,95; last column: the model trained on published J-UNIWARD at the same $p$, applied "
             r"to \phasm{}. One seed and one model per cell, unpaired."]
    write_tab("tab_t6c_cnn_transfer.tex", body, notes)


def tab_t10() -> None:
    m9 = "rj/m9_stats.json"
    body = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{wet mask (\phasm{})} & \multicolumn{2}{c}{mask removed} \\", r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
            r"Embedding, $p$ & images & changed & images & changed \\", r"\midrule"]
    for key, lab in (("plain_p0500", "plain, 0.05"), ("plain_p1000", "plain, 0.10"), ("plain_p2000", "plain, 0.20"),
                     ("si_p1000", "exact SI, 0.10"), ("si_p2000", "exact SI, 0.20"), ("si_p2500", "exact SI, 0.25"),
                     ("sh_sh3_p2000", "three shadows, 0.20 total")):
        def tot(k, fld):
            return sum(v[fld] for v in J(m9, "VI-M9-01", "m9a_sets", k).values())
        c = [lab, cell(lambda key=key: count(tot("mask-" + key, "images")), "VI-M9-01"),
             cell(lambda key=key: count(tot("mask-" + key, "with_tell")), "VI-M9-01"),
             cell(lambda key=key: count(tot("nomask-" + key, "images")), "VI-M9-01"),
             cell(lambda key=key: f"{count(tot('nomask-' + key, 'with_tell'))} ({pct(tot('nomask-' + key, 'with_tell') / tot('nomask-' + key, 'images'), 1)})", "VI-M9-01")]
        body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    ph = cell(lambda: "{} changed dummy coefficients in {} stego images; {} of the {} photos have dummy blocks, {} with content there".format(
        count(sum(v["dummy_coeffs_changed"] for v in J(m9, "VI-M9-01", "m9a_m6").values())),
        count(sum(v["images"] for v in J(m9, "VI-M9-01", "m9a_m6").values())),
        count(J(m9, "VI-M9-02", "m9a_m6", "A_comfort", "with_dummy_blocks")), count(J(m9, "VI-M9-02", "m9a_m6", "A_comfort", "images")),
        count(J(m9, "VI-M9-02", "m9a_m6", "A_comfort", "cover_dummy_ac_nonzero_images"))), "VI-M9-01")
    # verifier correction 2026-12-12: "dummy (padding)" read as the edge-block padding, which IS broken
    notes = [r"Images with at least one changed dummy luminance block (a block that only fills the grid to whole minimum "
             r"coded units; not the edge-block padding). Covers: colour 4:2:0 1000$\times$740 QF\,92 from "
             r"\phasm{}'s writer (photo crops and synthetic smooth covers). Camera JPEGs: " + ph + "."]
    write_tab("tab_t10a_dummy.tex", body, notes)

    body = [r"\begin{tabular}{@{}lcc@{}}", r"\toprule", r"Embedding, $p$ & stego above its cover & AUC [95\,\% CI] \\", r"\midrule"]
    for key, lab in (("mask-plain_p0500", "\\phasm{}, 0.05"), ("mask-plain_p1000", "\\phasm{}, 0.10"), ("mask-plain_p2000", "\\phasm{}, 0.20"),
                     ("mask-si_p1000", "\\phasm{} exact SI, 0.10"), ("mask-si_p2000", "\\phasm{} exact SI, 0.20"), ("mask-si_p2500", "\\phasm{} exact SI, 0.25"),
                     ("juni-same_p0500", "J-UNIWARD, \\phasm{} costs, 0.05"), ("juni-same_p1000", "J-UNIWARD, \\phasm{} costs, 0.10"),
                     ("juni-same_p2000", "J-UNIWARD, \\phasm{} costs, 0.20")):
        c = [lab, cell(lambda key=key: pct(J(m9, "VI-M9-04", "m9b", key, "stego_above_own_cover"), 1), "VI-M9-04"),
             cell(lambda key=key: fmt_tri((J(m9, "VI-M9-04", "m9b", key, "auc"), *J(m9, "VI-M9-04", "m9b", key, "auc_ci95")), signed=False), "VI-M9-04")]
        body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    notes = [r"Our blind statistic of the partial bottom block's padding (not the WIFS 2026 detector), on the side-channel covers of the dummy-block table. "
             r"Second column: share of stego images whose statistic rises above its own cover's."]
    write_tab("tab_t10b_padding.tex", body, notes)

    hd = lambda a, b: f"\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{a}\\\\{b}\\end{{tabular}}"  # noqa: E731
    body = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            f"Stego, cover & images & {hd('segments', 'identical')} & {hd('trailer', 'dropped')} & {hd('Huffman', 'rebuilt')} \\\\", r"\midrule"]
    for key, lab in (("m6-A_comfort", "comfort, camera JPEG"), ("m6-A_max", "max, camera JPEG"),
                     ("m6-B_comfort", "comfort, writer$^{a}$"), ("m6-B_max", "max, writer$^{a}$"),
                     ("m9-plain_p2000", "plain 0.20, writer"), ("m9-si_p2000", "exact SI 0.20, writer"),
                     ("m9-sh3_p2000", "3 shadows 0.20, writer")):
        def g(fld, key=key, default=0):
            return J(m9, "VI-M9-03", "m9c", key).get("differing_kinds", {}).get(fld, default)
        c = [lab, cell(lambda key=key: count(J(m9, "VI-M9-03", "m9c", key, "images")), "VI-M9-03"),
             cell(lambda key=key: count(J(m9, "VI-M9-03", "m9c", key, "identical_segments")), "VI-M9-03"),
             cell(lambda key=key: count(g("TRAILER", key)), "VI-M9-03"), cell(lambda key=key: count(g("DHT", key)), "VI-M9-03")]
        body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    tt = cell(lambda: "{mpf} a second JPEG (MPF: gain map, depth), {sef} a Samsung trailer, {other} other data; median {median_kb}\\,kB. "
                      "In {past_eof} stego files the MPF index points past the end of the file".format(**{k: count(v) for k, v in trailer_table("VI-M9-03").items()}),
              "VI-M9-03")
    notes = [r"Marker segments of each stego file compared with its cover's. Camera JPEG: the photo as the camera wrote it; "
             r"writer: a cover written by \phasm{}'s writer. Trailer: data after the end-of-image marker. What the cameras append there: " + tt + ". "
             r"A sign of rewriting, not of a message; disclosed, not fixed.",
             r"$^{a}$The camera JPEGs decoded, realigned and rewritten (side information from re-processed pixels)."]
    write_tab("tab_t10c_filestructure.tex", body, notes)


def tab_t11() -> None:
    m7, s7, ce, g5 = "rj/dctrgfr10k_m7_p2000.json", "srnet/srnet_m7_stats.json", "rj/coder_eff_10k.json", "gaps/g5a/g5a_layers.json"
    src = reprice_src()
    body = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
            r" & \multicolumn{2}{c}{distortion / \phasm{}'s$^{a}$} & \multicolumn{2}{c}{DCTR+GFR$^{b}$} & SRNet$^{c}$ & \multicolumn{2}{c}{without the key$^{d}$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(l){7-8}",
            r"Variant at $p = 0.20$ & unrounded costs & rounded costs & $\Delta$AUC [NB] & $\Delta$\PE{} & $\Delta$AUC [boot] & $A$ & $Z$ \\",
            r"\midrule"]
    c = ["\\phasm{}", "1", "1", DASH, DASH, DASH,
         cell(lambda: s(J(g5, "VI-M7-06", "keyless", "phasm/p2000", "L1minusL2_share", "mean"), 4), "VI-M7-06"),
         cell(lambda: s(J(g5, "VI-M7-06", "keyless", "phasm/p2000", "zero_up_vs_down", "mean"), 4), "VI-M7-06")]
    body.append(" & ".join(c) + r" \\")
    for arm, lab in (("rclamp", "rounded and clipped cost input"), ("round", "rounded cost input"),
                     ("nomix", "one code width per layer"), ("nopair", "fixed pairing ($s = 0$)")):
        key = f"m7-{arm}-p2000-s42"
        c = [lab, cell(lambda arm=arm: f(reprice(f"{arm}/p2000", "ratio_to_ref_unr", "VI-M7-03")), "VI-M7-03"),
             cell(lambda arm=arm: f(reprice(f"{arm}/p2000", "ratio_to_ref_rnd", "VI-M7-03")), "VI-M7-03"),
             cell(lambda arm=arm: fmt_tri(NB(m7, "phasm", arm, "VI-M7-01"), nd=4), "VI-M7-01"),
             cell(lambda arm=arm: s(auc(m7, arm, "VI-M7-01", "pe_min") - auc(m7, "phasm", "VI-M7-01", "pe_min"), 4), "VI-M7-01"),
             cell(lambda key=key: fmt_tri((J(s7, "VI-M7-02", "paired_vs_release", key, "dauc"), *J(s7, "VI-M7-02", "paired_vs_release", key, "dauc_ci")), nd=4), "VI-M7-02"),
             cell(lambda arm=arm: s(J(g5, "VI-M7-06", "keyless", f"{arm}/p2000", "L1minusL2_share", "mean"), 4), "VI-M7-06"),
             cell(lambda arm=arm: s(J(g5, "VI-M7-06", "keyless", f"{arm}/p2000", "zero_up_vs_down", "mean"), 4), "VI-M7-06")]
        body.append(" & ".join(c) + r" \\")
    body += [r"\bottomrule", r"\end{tabular}"]
    nnames = cell(lambda: count(J(src, "VI-M7-03", "arms", "nomix/p2000", "n_ratio")) if ps.exists("rj/m7_reprice_10k.json")
                  else count(J(src, "VI-M7-03", "n_names")), "VI-M7-03")
    ng = cell(lambda: count(J(g5, "VI-M7-06", "keyless", "phasm/p2000", "L1minusL2_share", "n")), "VI-M7-06")
    se = cell(lambda: "--".join(f(J(g5, "VI-M7-06", "keyless", f"{a}/p2000", st_, "se"), 4) for a, st_ in (("phasm", "L1minusL2_share"), ("phasm", "zero_up_vs_down"))), "VI-M7-06")
    notes = [r"BOSSbase QF\,75, $p = 0.20$; each variant changes one design choice of \phasm{}. "
             r"$^{a}$Median ratio of the variant's distortion to \phasm{}'s under each cost definition, on " + nnames + r" images "
             + (r"(every cover with a frame). " if ps.exists("rj/m7_reprice_10k.json") else r"(re-pricing on the full set pending). ") + r"$^{b}$Variant $-$ \phasm{}, paired, Nadeau--Bengio 95\,\%, one $d_{\mathrm{sub}}$. "
             r"$^{c}$Matched SRNet per variant, one seed, image bootstrap. $^{d}$Mean per-image asymmetry with a fixed (keyless) "
             r"bit-plane assignment: $A$ = layer-1 minus layer-2 share of the changes, $Z$ = 0$\to$+1 minus 0$\to$$-$1 share "
             r"(standard errors " + se + r" for \phasm{}; " + ng + " images)."]
    write_tab("tab_t11a_ablations.tex", body, notes)

    hs = "rj/m7_hsweep.json"
    body = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
            r" & \multicolumn{3}{c}{distortion / ($h = 9$)} & distortion / bound \\", r"\cmidrule(lr){2-4}\cmidrule(l){5-5}",
            r"$h$ & $p = 0.05$ & 0.10 & 0.20 & $p = 0.20$ \\", r"\midrule"]
    for h in ("h7", "h8", "h9", "h10", "h11", "h12"):
        c = [h[1:] + (" (\\phasm{})" if h == "h9" else "")]
        for code in ("p0500", "p1000", "p2000"):
            c.append(cell(lambda code=code, h=h: f(J(hs, "VI-M7-07", "by_payload", code, h, "dist_ratio_to_h9_median")), "VI-M7-07"))
        c.append(cell(lambda h=h: f(J(hs, "VI-M7-07", "by_payload", "p2000", h, "d_over_bound_median")), "VI-M7-07"))
        body.append(" & ".join(c) + r" \\")
    body += [r"\midrule",
             "one width per layer ($h = 9$) & -- & -- & -- & " + cell(lambda: f(J(ce, "VI-CL-01", "arms_p2000_10k", "nomix", "d_over_bound_median")), "VI-CL-01") + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    n = cell(lambda: count(J(hs, "VI-M7-07", "by_payload", "p2000", "n")), "VI-M7-07")
    nmix = cell(lambda: count(J(ce, "VI-CL-01", "arms_p2000_10k", "nomix", "n")), "VI-CL-01")
    rows_ = cell(lambda: count(J(hs, "VI-M7-10", "checks", "rows")), "VI-M7-10")
    idle = cell(lambda: count(J(hs, "VI-M7-10", "checks", "idle_positions_all_rows")), "VI-M7-10")
    l2 = cell(lambda: ", ".join(f"{pct(J('rj/m7_reprice.json', 'VI-M7-04', 'layer_split', c_, 'layer2_share'), 1)} ({ps.rate_label(c_)})"
                                for c_ in ("p0200", "p2000", "p4000")), "VI-M7-04")
    notes = [r"Median paired ratio over " + n + r" random BOSSbase QF\,75 covers; the costs do not depend on $h$, so the ratios "
             r"compare the coder only. Output at $h \neq 9$ is a measurement knob \phasm{}'s decoder cannot read. Last row: "
             + nmix + r" covers. Idle lane positions: " + idle + r" in " + rows_ + r" sweep encodes. Share of changes in the second "
             r"layer (every cover that carries the payload): " + l2 + "."]
    write_tab("tab_t11b_coder.tex", body, notes)


# =============================================================================================
def main() -> int:
    print(f"[build_paper_tables] OUT = {OUT}")
    for fn in (macros_set, macros_m1, macros_cl, macros_m2, macros_m3, macros_m4, macros_m5, macros_m6, macros_m7, macros_m9, macros_ab):
        fn()
    n = R.write(OUT / "numbers.tex")
    tbd_n = sum(1 for it in R.items if it[0] and it[4] is not None)
    print(f"numbers.tex: {n} macros, {tbd_n} pending (\\TBD)")
    for fn in (tab_t3, tab_t4, tab_t5, tab_t6, tab_t10, tab_t11):
        fn()
    print("tables: " + ", ".join(sorted(p.name for p in OUT.glob("tab_*.tex"))))
    rep = LEDGER.report("build_paper_tables")
    by_row = defaultdict(list)
    for it in R.items:
        if it[0] and it[4] is not None:
            by_row[it[1]].append(it[0])
    rep += "\n\npending macros by claims row:\n" + "\n".join(f"  {r}: {len(v)} ({', '.join(v[:4])}{', ...' if len(v) > 4 else ''})"
                                                               for r, v in sorted(by_row.items()))
    (OUT / "pending_tables.txt").write_text(rep + "\n")
    print(rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())
