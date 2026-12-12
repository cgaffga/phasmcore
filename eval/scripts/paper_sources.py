"""Shared data access for the paper v3.1 build scripts (build_paper_figures.py, build_paper_tables.py).

Every number the paper prints comes from a result file named in the approved claims sheet
(`marketing/research/paper-v3.1-claims.md`). This module knows where those files live, how a
claims-sheet status maps onto a file, and how to format a number for LaTeX. It holds no data
values.

Status handling (claims sheet, "How to read the rows"):
- FINAL rows read their file; a FINAL file that is missing is an error the scripts report loudly.
- PENDING-G1 rows read only the one-d_sub re-run, `m0 results/dsub_rule/<same name>.json`. When
  that file is missing the number is pending; the per-arm interim file is never used.
- PENDING-COUNT / -RK / -RP / -CI rows read the future file named in FUTURE below. The claims
  sheet does not name most of these files: the names are chosen here (and documented in
  `paper/generated/README.md`); the scripts that will produce them must write there, or this table
  is updated. A missing future file, or one whose layout differs from the assumed keys, leaves the
  number pending.
A pending number raises `Pending`; the callers turn it into `\\TBD{<row id>}` (tables, macros) or
a visible placeholder (figures) and list it at the end of the run.

Short source names (used in every LaTeX comment): `rj/` = m0 results/, `dr/` = m0
results/dsub_rule/, `srnet/` = srnet results/, `jin/` = jin results/, `m0/` = the m0 run directory,
`campaign/` = the campaign scratch (`$PHASM_CAMPAIGN`), `gaps/` = the gap-check scratch
(`$PHASM_GAPS`).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent          # eval/scripts/
EVAL = SCRIPT_DIR.parent                               # eval/
REPO = EVAL.parent                                     # monorepo root
RUNS = EVAL / "runs"
M0 = RUNS / "2026-11-09-paper-m0"
SRNET_RUN = RUNS / "2026-11-15-paper-srnet"
JIN_RUN = RUNS / "2026-11-27-paper-jin"
CAMP = Path(os.environ.get("PHASM_CAMPAIGN", "/Volumes/EXTDISK/tmp/phasm-marketing/campaign"))
GAPS = Path(os.environ.get("PHASM_GAPS", "/Volumes/EXTDISK/tmp/phasm-marketing/gaps"))

PREFIX = {
    "rj/": M0 / "results",
    "dr/": M0 / "results" / "dsub_rule",
    "srnet/": SRNET_RUN / "results",
    "srnet-scores/": SRNET_RUN / "scores",
    "srnet-split/": SRNET_RUN / "split",
    "jin/": JIN_RUN / "results",
    "m0/": M0,
    "campaign/": CAMP,
    "gaps/": GAPS,
}


def out_dir() -> Path:
    """$PHASM_PAPER_GENERATED, else marketing/research/paper/generated/, else eval/paper-generated/."""
    env = os.environ.get("PHASM_PAPER_GENERATED")
    if env:
        p = Path(env).resolve()
    elif (REPO / "marketing" / "research" / "paper").is_dir():
        p = REPO / "marketing" / "research" / "paper" / "generated"
    else:
        p = EVAL / "paper-generated"
    p.mkdir(parents=True, exist_ok=True)
    return p


def resolve(short: str) -> Path:
    for pre, base in PREFIX.items():
        if short.startswith(pre):
            return base / short[len(pre):]
    raise ValueError(f"unknown source prefix: {short}")


# ---------------------------------------------------------------------------------------------
# Future files (claims-sheet statuses PENDING-COUNT / -RK / -RP / -CI). Names marked "chosen here"
# are not fixed by the sheet; see the module docstring.
# ---------------------------------------------------------------------------------------------
FUTURE = {
    # VI-M4-16 / -17: JIN-SRNet none vs one shadow (run_jin_m4_count.sh writes the run dirs
    # campaign/jin/runs/m4-sh0v1-<code>-s42/; chosen here: jin_stats.json aggregates them under
    # runs.<name>, as srnet_m3m4_tail_stats.json does for the SRNet count runs).
    "jin-count": ("PENDING-COUNT", "jin/jin_stats.json", "runs.m4-sh0v1-p1000-<size>-s42.{auc,auc_ci,pe_min,tpr_1e-2}"),
    # VI-M4-18: DCTR+GFR count tests, queue_m4.py naming m4_<fs>_<code>_ref<k> (chosen here).
    "dg-count": ("PENDING-COUNT", "rj/m4_dctrgfr_p1000-<size>_ref<k>.json", "ens.sh<k+1>.auc"),
    # VI-M4-19: change-rate coercer (chosen here; layout as m4_quant.json).
    "changerate": ("PENDING-COUNT", "rj/m4_changerate.json", "tests.p1000-<size>_sh0_vs_sh1.{auc,auc_ci95}"),
    # VI-SET-15: random-key SRNet check (randomkey_stats.py, srnet scripts; named there).
    "randomkey": ("FINAL", "srnet/srnet_randomkey_check.json", "paired.rk_minus_fixed.{dauc,dauc_ci}"),
    # VI-M7-08: 10k re-pricing (chosen here: m7_reprice.py --out results/m7_reprice_10k.json).
    "reprice10k": ("PENDING-RP", "rj/m7_reprice_10k.json", "arms.<arm>/<code>.ratio_to_ref_{unr,rnd}"),
    # VI-SET-13: Holm over the primary comparisons (chosen here).
    "holm": ("PENDING-CI", "rj/holm_primary.json", "comparisons.<finding>-<code>.{p_holm,reject}"),
    # VI-CL-14: intervals on the shares closed (chosen here).
    "share-ci": ("PENDING-CI", "rj/cl_share_ci.json", "<code>.{share,ci95}"),
    # VI-M1-09: difference-in-differences SCA-GFR gain (chosen here).
    "sca-did": ("PENDING-CI", "rj/sca_did.json", "<code>.{did,ci95}"),
}


class Pending(Exception):
    """A number whose canonical source does not exist yet (or whose future layout is unknown)."""

    def __init__(self, status: str, row: str, src: str, note: str = ""):
        super().__init__(f"{status} {row} {src} {note}".strip())
        self.status, self.row, self.src, self.note = status, row, src, note


class Ledger:
    """Collects what is pending and what was read, for the end-of-run report."""

    def __init__(self) -> None:
        self.pending: dict[tuple[str, str], set[str]] = defaultdict(set)  # (status, src) -> rows
        self.notes: dict[tuple[str, str], str] = {}
        self.used: set[str] = set()
        self.warnings: list[str] = []

    def add(self, p: Pending) -> None:
        self.pending[(p.status, p.src)].add(p.row)
        if p.note:
            self.notes[(p.status, p.src)] = p.note

    def warn(self, msg: str) -> None:
        if msg not in self.warnings:
            self.warnings.append(msg)
            print(f"WARNING: {msg}")

    def report(self, title: str) -> str:
        lines = [f"{title}: pending numbers (status, expected source, claims rows)"]
        if not self.pending:
            lines.append("  none")
        order = {"MISSING-FINAL": 0, "PENDING-G1": 1, "PENDING-COUNT": 2, "PENDING-RK": 3,
                 "PENDING-RP": 4, "PENDING-CI": 5, "LAYOUT": 6}
        for (status, src), rows in sorted(self.pending.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
            note = self.notes.get((status, src), "")
            lines.append(f"  {status:14s} {src}  [{', '.join(sorted(rows))}]" + (f"  ({note})" if note else ""))
        if self.warnings:
            lines.append("warnings:")
            lines += [f"  {w}" for w in self.warnings]
        return "\n".join(lines)


LEDGER = Ledger()
_CACHE: dict[str, object] = {}


def exists(short: str) -> bool:
    return resolve(short).exists()


def load(short: str, status: str = "FINAL", row: str = "?"):
    """Load a JSON source; raise Pending when it is missing."""
    if short in _CACHE:
        return _CACHE[short]
    p = resolve(short)
    if not p.exists():
        if status == "FINAL":
            LEDGER.warn(f"FINAL source missing: {short} ({p}) needed by {row}")
            raise Pending("MISSING-FINAL", row, short)
        raise Pending(status, row, short)
    d = json.loads(p.read_text())
    _CACHE[short] = d
    LEDGER.used.add(short)
    return d


def g1(name: str, row: str):
    """The one-d_sub re-run of an ensemble file (claims status PENDING-G1)."""
    return load(f"dr/{name}", "PENDING-G1", row)


def future(key: str, row: str, short: str | None = None):
    status, default_short, _layout = FUTURE[key]
    return load(short or default_short, status, row)


def get(d, *keys, status: str = "FINAL", row: str = "?", src: str = "?"):
    """Nested access; a missing key in a FINAL file is a warning plus Pending, in a future file LAYOUT."""
    cur = d
    for k in keys:
        try:
            cur = cur[k]
        except (KeyError, IndexError, TypeError):
            if status == "FINAL":
                LEDGER.warn(f"key {'.'.join(map(str, keys))} missing in {src} ({row})")
                raise Pending("MISSING-FINAL", row, src, f"key {'.'.join(map(str, keys))}")
            raise Pending(status, row, src, f"file present, key {'.'.join(map(str, keys))} not found yet")
    return cur


def read_text(short: str, row: str) -> str:
    p = resolve(short)
    if not p.exists():
        LEDGER.warn(f"FINAL source missing: {short} ({p}) needed by {row}")
        raise Pending("MISSING-FINAL", row, short)
    LEDGER.used.add(short)
    return p.read_text()


def read_tsv(short: str, row: str) -> list[dict]:
    with resolve(short).open() as f:
        LEDGER.used.add(short)
        return list(csv.DictReader(f, delimiter="\t"))


# ---------------------------------------------------------------------------------------------
# Payload codes
# ---------------------------------------------------------------------------------------------
CODES = ["p0200", "p0500", "p1000", "p1500", "p2000", "p2500", "p3000", "p4000"]
RATE = {"empty": 0.0, "p0200": 0.02, "p0500": 0.05, "p1000": 0.10, "p1500": 0.15, "p2000": 0.20,
        "p2500": 0.25, "p3000": 0.30, "p4000": 0.40}
WORD = {"empty": "Empty", "p0200": "Two", "p0500": "Five", "p1000": "Ten", "p1500": "Fifteen",
        "p2000": "Twenty", "p2500": "TwentyFive", "p3000": "Thirty", "p4000": "Forty"}


def rate_label(code: str) -> str:
    return "empty" if code == "empty" else f"{RATE[code]:.2f}"


# ---------------------------------------------------------------------------------------------
# Statistics on stored values (claims sheet: "Derived" = trivial arithmetic on stored values)
# ---------------------------------------------------------------------------------------------
NB_Q95 = 2.1447866879169273  # Student t, 0.975, 14 df: NB intervals over 15 fold-level differences
#   (Nadeau & Bengio 2003); decision 19 (maintainer 2026-12-11) replaced the normal 1.96


def nb(dd: dict, flip: bool = False) -> tuple[float, float, float]:
    """(mean, lo, hi) of a stored paired difference with its Nadeau-Bengio 95 % interval."""
    m, se = float(dd["mean"]), float(dd["se_nadeau_bengio"])
    lo, hi = m - NB_Q95 * se, m + NB_Q95 * se
    return (-m, -hi, -lo) if flip else (m, lo, hi)


def boot(m: float, ci, flip: bool = False) -> tuple[float, float, float]:
    lo, hi = float(ci[0]), float(ci[1])
    return (-m, -hi, -lo) if flip else (float(m), lo, hi)


def mean_sd(v: list[float]) -> tuple[float, float]:
    n = len(v)
    m = sum(v) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1)) if n > 1 else float("nan")
    return m, sd


T975_DF2 = 4.302652729911275  # Student t quantile, 0.975, 2 degrees of freedom (3 seeds)


# ---------------------------------------------------------------------------------------------
# LaTeX formatting (guide §4.11: three decimals for AUC and error rates; signed differences)
# ---------------------------------------------------------------------------------------------
MINUS = r"\ensuremath{-}"


def _num(x: float, nd: int) -> str:
    s = f"{x:.{nd}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def f(x: float, nd: int = 3) -> str:
    s = _num(x, nd)
    return MINUS + s[1:] if s.startswith("-") else s


def s(x: float, nd: int = 3) -> str:
    """Signed: +0.040 / -0.012 (LaTeX minus). A value that rounds to zero keeps its true sign
    (-0.0003 -> -0.000), so an interval bound never looks as if it excluded zero (W3 consistency 9b)."""
    t = _num(x, nd)
    if t.startswith("-") or (x < 0 and float(t) == 0.0):
        return MINUS + t.lstrip("-")
    return "+" + t


def ci(lo: float, hi: float, nd: int = 3, signed: bool = False) -> str:
    """A signed bound that rounds to zero gets one more decimal (W3b number audit: [-0.0003, ...]
    instead of [0.000, ...]), so whether an interval excludes zero can be read off."""
    g = s if signed else f

    def one(x: float) -> str:
        if signed and x != 0 and float(_num(x, nd)) == 0.0:
            return g(x, nd + 1)
        if not signed and x != 0.5 and float(_num(x, nd)) == 0.5:  # an AUC / P_E bound at chance
            return g(x, nd + 1)
        return g(x, nd)
    return f"[{one(lo)}, {one(hi)}]"


def pct(x: float, nd: int = 0) -> str:
    return f"{_num(100 * x, nd)}\\,\\%"


def pct_num(x: float, nd: int = 0) -> str:
    """Percent value without the sign (for ranges written as 'a--b\\,\\%')."""
    return _num(100 * x, nd)


def count(n: float) -> str:
    """Integer with thousands separators; halves round up (a median of an even count, e.g. 2,790.5 -> 2,791)."""
    return f"{int(math.floor(float(n) + 0.5)):,}"


def pm(m: float, sd: float, nd: int = 3, signed: bool = False) -> str:
    return f"{(s if signed else f)(m, nd)}\\,\\ensuremath{{\\pm}}\\,{_num(sd, nd)}"


def tbd(row: str) -> str:
    return f"\\TBD{{{row}}}"


# ---------------------------------------------------------------------------------------------
# Accessors for detect.py / campaign_stats.py result files
# ---------------------------------------------------------------------------------------------
def model_of(d: dict) -> str:
    for m in ("ens", "xgb", "fld", "mlp"):
        if m in d:
            return m
    raise KeyError("no model block")


def arm_metric(d: dict, arm: str, metric: str, src: str, row: str, status: str = "FINAL") -> float:
    """metric in auc / pe_min / tpr / null (pe_min null floor) / auc_ci."""
    m = model_of(d)
    if metric == "null":
        return float(get(d, m, arm, "pe_min", "null_floor", status=status, row=row, src=src))
    if metric == "auc_ci":
        return get(d, m, arm, "auc", "ci95", status=status, row=row, src=src)
    return float(get(d, m, arm, metric, "mean", status=status, row=row, src=src))


def paired(d: dict, ref: str, arm: str, src: str, row: str, status: str = "FINAL", key: str = "dauc") -> dict:
    m = model_of(d)
    return get(d, m, f"paired_vs_{ref}", arm, key, status=status, row=row, src=src)


def capacity_rows(row: str) -> list[dict]:
    """F8 / VI-M6-11 rows of campaign/f8/capacity.tsv, with the claims sheet's exclusion: PNG rows
    that did not get exact-SI bands (ghostDeepCoverBands false: the 17 guard-flagged 4000x3000
    photos at '12 MP', P-08) are left out."""
    rows = read_tsv("campaign/f8/capacity.tsv", row)
    keep = [r for r in rows if not (r["kind"] == "png" and r["ghostDeepCoverBands"] != "True")]
    return keep


def guard_count(name: str, row: str) -> tuple[int, int]:
    """'fired N of M' from campaign/logs/guard_count_<name>.txt (VI-M2-09)."""
    t = read_text(f"campaign/logs/guard_count_{name}.txt", row)
    m = re.findall(r"fired (\d+) of (\d+)", t)
    if not m:
        raise Pending("MISSING-FINAL", row, f"campaign/logs/guard_count_{name}.txt", "no 'fired N of M' line")
    return int(m[-1][0]), int(m[-1][1])
