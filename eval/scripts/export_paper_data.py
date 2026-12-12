#!/usr/bin/env python3
"""export_paper_data.py: the evaluation-data bundle that supplements the paper (paper v3.1).

Reads the campaign's result files, per-image scores and manifests (read-only) and writes a
self-contained bundle of text files (CSV, gzipped CSV for the large ones, JSON for the original
result files, Markdown, CFF). It holds no images, stego files, features, model weights or
executables, and no internal notes.

Bundle layout (written to --out, default /Volumes/EXTDISK/tmp/phasm-marketing/zenodo-data/bundle):

  README.md              what the data is, a data dictionary for every file and column, conventions
  CITATION.cff, LICENSE.txt, SHA256SUMS
  tables/                one CSV per table and figure of the paper (the printed values at full
                         precision, with interval bounds where printed) plus text_numbers.csv (every
                         number the text quotes from a result file)
  results/all_results.csv  one tidy row per measured cell of every result file the paper reads
  results/raw/           those result files as stored (local paths replaced by placeholders)
  results/*.csv          the few inputs the paper reads that are not JSON (large-photo capacity,
                         decoded-JPEG test counts)
  scores/                per-image detector scores (gzipped CSV): feature detectors per experiment,
                         CNNs per experiment group
  coder/                 coder efficiency: per-image encoder statistics, the distortion-matched
                         simulation, the constraint-height sweep, their summaries
  manifests/             cover lists with SHA-256, stego-set digests, the large photos as Commons
                         references, the SRNet split, tool and library versions

How the printed values are captured: the script imports build_paper_tables.py (the generator of the
paper's numbers.tex and tab_*.tex) and replaces its number formatters by versions that return a
marker and remember the full-precision value. It then runs every macro and table function, renders
the markers back to text, and checks that the result is byte-identical to the generator's normal
output; so every CSV value is exactly the value behind the printed number. Figures are rebuilt from
the same accessors (the logic of build_paper_figures.py, without drawing). Every read of a result
file and every key path read is recorded; that record gives the in_paper flag of all_results.csv
and the list of result files exported.

Zenodo layout (--upload, default <out>/../upload): README.md, CITATION.cff, LICENSE.txt, SHA256SUMS (of
the unpacked tree) and one deterministic ZIP per top-level folder; <upload>-MD5SUMS.txt and
<upload>-SHA256SUMS.txt beside it list the uploaded files (to compare with Zenodo's checksums).
--tag-commit SHA writes the code tag's commit into README and CITATION.cff.

Never writes into the paper: PHASM_PAPER_GENERATED is pointed at <work>/generated-check before the
generator is imported. Deterministic: same inputs give byte-identical files (sorted iteration,
gzip mtime 0, no timestamps).

Run (eval venv, low priority):
  nice -n 19 /Volumes/EXTDISK/phasm-stego/phasm/eval/.venv/bin/python -I \\
      /Volumes/EXTDISK/phasm-stego/phasm/eval/scripts/export_paper_data.py \\
      [--out DIR] [--work DIR] [--skip-scores]
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import shutil
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
EVAL = SCRIPT_DIR.parent
RUNS = EVAL / "runs"
M0 = RUNS / "2026-11-09-paper-m0"
SRNET_RUN = RUNS / "2026-11-15-paper-srnet"
JIN_RUN = RUNS / "2026-11-27-paper-jin"
CAMP = Path(os.environ.get("PHASM_CAMPAIGN", "/Volumes/EXTDISK/tmp/phasm-marketing/campaign"))
GAPS = Path(os.environ.get("PHASM_GAPS", "/Volumes/EXTDISK/tmp/phasm-marketing/gaps"))
PAPER_GEN = EVAL.parent / "marketing" / "research" / "paper" / "generated"
DEFAULT_OUT = Path("/Volumes/EXTDISK/tmp/phasm-marketing/zenodo-data/bundle")

TITLE = ("Shadow Messages: Plausibly Deniable Multi-Passphrase JPEG Steganography with a Bit-Exact "
         "Open Implementation")

DATASET_VERSION = "3.1"
DATE_RELEASED = "2026-12-12"
DOI_DATASET = "10.5281/zenodo.25125845"
DOI_PAPER = "10.5281/zenodo.25125841"          # the paper, this version
DOI_PAPER_ALL = "10.5281/zenodo.24657567"      # the paper, all versions (concept DOI)
ORCID = "0009-0006-4113-9166"
REPO = "https://github.com/cgaffga/phasmcore"
CODE_TAG = "paper-v3.1"
ZIP_TIME = (2026, 12, 12, 0, 0, 0)
ZIP_FOLDERS = ("tables", "results", "scores", "coder", "manifests")
TAG_COMMIT = ""  # --tag-commit

ps = bpt = None  # set in main() after PHASM_PAPER_GENERATED is pointed at the work dir


# =============================================================================================
# Small helpers
# =============================================================================================
def num(x) -> str:
    """Full-precision CSV text of a number: repr of a float (shortest round-trip), int as is."""
    if x is None or x == "":
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x):
            return "NaN"
        if math.isinf(x):
            return "Infinity" if x > 0 else "-Infinity"
        return repr(float(x))
    try:
        import numpy as np  # noqa: F401
        if hasattr(x, "item"):
            return num(x.item())
    except Exception:
        pass
    return str(x)


def write_csv(path: Path, header: list[str], rows, gz: bool = False) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    if gz:
        raw = open(path, "wb")
        fh = gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6)
        txt = io.TextIOWrapper(fh, encoding="utf-8", newline="")
    else:
        raw = None
        txt = open(path, "w", encoding="utf-8", newline="")
    w = csv.writer(txt, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([num(r.get(h)) if isinstance(r, dict) else num(v) for h, v in
                    (zip(header, [r.get(h) for h in header]) if isinstance(r, dict) else zip(header, r))])
        n += 1
    txt.close()
    if raw is not None:
        raw.close()
    ROWS[str(path)] = n
    return n


ROWS: dict[str, int] = {}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# Short source names of paper_sources.py -> bundle paths
def bundle_path(short: str) -> str:
    for pre, rep in (("dr/", "results/raw/m0/dsub_rule/"), ("rj/", "results/raw/m0/"),
                     ("srnet-split/", "manifests/"), ("srnet/", "results/raw/srnet/"), ("jin/", "results/raw/jin/")):
        if short.startswith(pre):
            rest = short[len(pre):]
            if pre == "srnet-split/":
                return "manifests/srnet_split.csv"
            return rep + rest
    special = {
        "campaign/f8/capacity.tsv": "results/large_photo_capacity.csv",
        "m0/manifests/photos_commons-phones.json": "manifests/large_photos.csv",
        "m0/RESULTS.md": "(run notes, not included; the values are listed in this row)",
        "gaps/g5a/g5a_layers.json": "results/raw/gaps/g5a_layers.json",
        "gaps/g5c/g5c_costs.json": "results/raw/gaps/g5c_costs.json",
    }
    if short in special:
        return special[short]
    if short.startswith("campaign/logs/guard_count_"):
        return "results/decoded_jpeg_test_counts.csv"
    m = re.fullmatch(r"campaign/sets/boss75-10k/juni-dmatch/dmatch_(p\d{4})\.tsv", short)
    if m:
        return "coder/distortion_matched_per_image.csv.gz"
    return "?" + short


def translate_src(text: str) -> str:
    """Rewrite the short names inside a source description into bundle paths."""
    def rep(m):
        return bundle_path(m.group(0))
    t = re.sub(r"(?:dr|rj|srnet|jin|campaign|gaps|m0)/[A-Za-z0-9_./{},<>*\-]+", rep, text)
    return t


CLAIM_ID = re.compile(r"\b(?:VI|VII|AB|D|P)-[A-Z0-9]+(?:-\d+)?\b:?\s*")


def scrub(text: str) -> str:
    """Remove claims-sheet ids and decision references from a free-text description."""
    t = CLAIM_ID.sub("", text)
    t = re.sub(r"\s*\((?:[^()]*\b(?:maintainer|claims sheet|claims|decision \d+)\b[^()]*)\)", "", t)
    t = re.sub(r"\bmaintainer\b[^;,.)]*", "", t)
    return re.sub(r"\s{2,}", " ", t).strip(" ;,")


# =============================================================================================
# LaTeX -> plain text
# =============================================================================================
def plain(t: str) -> str:
    t = t.replace(r"\ensuremath{-}", "-").replace(r"\ensuremath{\pm}", "±").replace(r"\ensuremath{{\pm}}", "±")
    t = re.sub(r"\\begin\{tabular\}\[b\]\{@\{\}c@\{\}\}(.*?)\\\\(.*?)\\end\{tabular\}", r"\1 \2", t)
    t = re.sub(r"\$\^\{\\dagger\}\$", "", t)
    t = re.sub(r"\$\^\{[a-h]\}\$", "", t)
    t = t.replace(r"\phasm{}", "Phasm").replace(r"\PE{}", "P_E")
    t = re.sub(r"TPR\$_\{10\^\{-(\d)\}\}\$", r"TPR at FPR 1e-\1", t)
    t = re.sub(r"\$(\d+(?:\.\d+)?)\\times10\^\{(-?\d+)\}\$", r"\1e\2", t)
    t = re.sub(r"\$<10\^\{(-?\d+)\}\$", r"<1e\1", t)
    t = re.sub(r"\\emph\{([^}]*)\}", r"\1", t)
    t = t.replace(r"\,\%", " %").replace(r"\%", "%").replace(r"\,", " ")
    t = t.replace(r"$\Delta$", "Δ").replace(r"$-$", "-").replace(r"$\rightarrow$", "->")
    t = t.replace(r"$\times$", "x").replace(r"$\pm$", "±").replace(r"$p$", "p").replace(r"$h$", "h")
    t = t.replace(r"$A$", "A").replace(r"$Z$", "Z").replace(r"$s = 0$", "s = 0")
    t = t.replace(r"$h = 9$", "h = 9").replace(r"$p = 0.05$", "p = 0.05").replace(r"$p = 0.20$", "p = 0.20")
    t = re.sub(r"\$([^$]*)\$", r"\1", t)
    t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
    t = t.replace("_{", "_").replace("{", "").replace("}", "").replace("\\", "")
    t = t.replace("--", "-")
    return re.sub(r"\s+", " ", t).strip()


# =============================================================================================
# A. Instrumented run of build_paper_tables.py
# =============================================================================================
class TF(float):
    """A float that remembers which interval it bounds (Nadeau-Bengio or bootstrap)."""
    how: str = ""


def tagged(t, how):
    out = []
    for x in t:
        v = TF(float(x))
        v.how = how
        out.append(v)
    return tuple(out)


TOK: dict[int, dict] = {}
CTX: list[set] = []
ACCESS: dict[str, set] = defaultdict(set)   # short -> set of key tuples read
LOADED: set = set()
TOKEN_RE = re.compile("\u27e6(\\d+)\u27e7")

NB_HOW = "Nadeau-Bengio 95 % (t, 14 df; 5 folds x 3 seeds)"
BOOT_HOW = "bootstrap 95 % (image resampling)"


def _tok(kind: str, vals: dict, text: str) -> str:
    i = len(TOK)
    TOK[i] = dict(kind=kind, vals=vals, text=text, srcs=set().union(*CTX) if CTX else set())
    return f"\u27e6{i}\u27e7"


def render(s: str) -> str:
    return TOKEN_RE.sub(lambda m: TOK[int(m.group(1))]["text"], s)


def install_patches():
    o = {k: getattr(ps, k) for k in ("f", "s", "ci", "pct", "pct_num", "count", "pm", "load", "get", "read_tsv", "read_text")}
    o_tex_p, o_nb, o_auc_ci, o_write_tab = bpt.tex_p, bpt.NB, bpt.auc_ci, bpt.write_tab
    o_cell, o_one, o_trip = bpt.cell, bpt.Registry.one, bpt.Registry.trip

    def rec(short):
        LOADED.add(short)
        for c in CTX:
            c.add(short)

    def load(short, status="FINAL", row="?"):
        rec(short)
        return o["load"](short, status, row)

    def read_tsv(short, row):
        rec(short)
        return o["read_tsv"](short, row)

    def read_text(short, row):
        rec(short)
        return o["read_text"](short, row)

    def get(d, *keys, status="FINAL", row="?", src="?"):
        ACCESS[src].add(tuple(str(k) for k in keys))
        return o["get"](d, *keys, status=status, row=row, src=src)

    def f(x, nd=3):
        return _tok("f", {"value": float(x), "nd": nd}, o["f"](x, nd))

    def s(x, nd=3):
        return _tok("s", {"value": float(x), "nd": nd}, o["s"](x, nd))

    def ci(lo, hi, nd=3, signed=False):
        how = getattr(lo, "how", "") or getattr(hi, "how", "")
        return _tok("ci", {"lo": float(lo), "hi": float(hi), "nd": nd, "how": how}, o["ci"](lo, hi, nd, signed))

    def pct(x, nd=0):
        return _tok("pct", {"value": float(x), "nd": nd}, o["pct"](x, nd))

    def pct_num(x, nd=0):
        return _tok("pct_num", {"value": float(x), "nd": nd}, o["pct_num"](x, nd))

    def count(n):
        return _tok("count", {"value": float(n)}, o["count"](n))

    def pm(m, sd, nd=3, signed=False):
        return _tok("pm", {"value": float(m), "sd": float(sd), "nd": nd}, o["pm"](m, sd, nd, signed))

    def tex_p(disp):
        d = str(disp).strip()
        try:
            v = float(d)
        except ValueError:
            v = None
        return _tok("p", {"value": v, "display": d}, o_tex_p(disp))

    def NB(short, ref, arm, row, flip=False):
        return tagged(o_nb(short, ref, arm, row, flip), NB_HOW)

    def auc_ci(short, arm, row):
        return tagged(o_auc_ci(short, arm, row), BOOT_HOW)

    def cell(fn, row):
        CTX.append(set())
        try:
            return o_cell(fn, row)
        finally:
            CTX.pop()

    def one(self, name, row, src, fn):
        CTX.append(set())
        try:
            o_one(self, name, row, src, fn)
        finally:
            CTX.pop()

    def trip(self, name, row, src, fn, nd=3, signed=True, kind="NB"):
        CTX.append(set())
        try:
            o_trip(self, name, row, src, fn, nd=nd, signed=signed, kind=kind)
            KIND[name] = kind
        finally:
            CTX.pop()

    def write_tab(name, body, notes, size=r"\scriptsize", sep="3pt"):
        CAPTURED[name] = dict(body=list(body), notes=list(notes))
        o_write_tab(name, [render(b) for b in body], [render(n) for n in notes], size=size, sep=sep)

    for k, v in (("load", load), ("read_tsv", read_tsv), ("read_text", read_text), ("get", get)):
        setattr(ps, k, v)
    for k, v in (("f", f), ("s", s), ("ci", ci), ("pct", pct), ("pct_num", pct_num), ("count", count),
                 ("pm", pm), ("tex_p", tex_p), ("NB", NB), ("auc_ci", auc_ci), ("cell", cell),
                 ("write_tab", write_tab), ("load", load), ("get", get)):
        setattr(bpt, k, v)
    bpt.Registry.one = one
    bpt.Registry.trip = trip
    return o


KIND: dict[str, str] = {}
CAPTURED: dict[str, dict] = {}


def run_generator(work: Path) -> dict:
    """Run every macro and table function under the patches; write the rendered files to the work
    dir and compare them with the paper's generated/ folder."""
    for fn in (bpt.macros_set, bpt.macros_m1, bpt.macros_cl, bpt.macros_m2, bpt.macros_m3, bpt.macros_m4,
               bpt.macros_m5, bpt.macros_m6, bpt.macros_m7, bpt.macros_m9, bpt.macros_ab):
        fn()
    tokenized = list(bpt.R.items)
    bpt.R.items = [(n, r, s_, render(v), p) for n, r, s_, v, p in tokenized]
    bpt.R.write(bpt.OUT / "numbers.tex")
    bpt.R.items = tokenized
    for fn in (bpt.tab_t3, bpt.tab_t4, bpt.tab_t5, bpt.tab_t6, bpt.tab_t10, bpt.tab_t11):
        fn()
    pending = [it for it in tokenized if it[0] and it[4] is not None]
    if pending:
        raise SystemExit(f"{len(pending)} macros are pending (\\TBD); the bundle needs a complete paper build")
    same = {}
    for p in sorted(bpt.OUT.glob("*.tex")):
        ref = PAPER_GEN / p.name
        same[p.name] = ref.exists() and ref.read_bytes() == p.read_bytes()
    return dict(tokenized=tokenized, same=same)


# =============================================================================================
# B. From markers to rows: number groups, macros, tables
# =============================================================================================
def groups(s: str) -> list[dict]:
    """The number groups of a tokenized string: an estimate with the interval that follows it, a
    mean +- sd, or a single number. Each group carries its printed text (plain) and its values."""
    toks = [(m.start(), m.end(), TOK[int(m.group(1))]) for m in TOKEN_RE.finditer(s)]
    out, i = [], 0
    while i < len(toks):
        a, b, t = toks[i]
        g = dict(value=None, lo=None, hi=None, sd=None, how="", printed_as="number", srcs=set(t["srcs"]), start=a)
        k = t["kind"]
        if k in ("f", "s") and i + 1 < len(toks) and toks[i + 1][2]["kind"] == "ci" \
                and s[b:toks[i + 1][0]].strip() == "":
            t2 = toks[i + 1][2]
            g.update(value=t["vals"]["value"], lo=t2["vals"]["lo"], hi=t2["vals"]["hi"], how=t2["vals"]["how"])
            g["srcs"] |= t2["srcs"]
            b = toks[i + 1][1]
            i += 2
        else:
            if k == "ci":
                g.update(lo=t["vals"]["lo"], hi=t["vals"]["hi"], how=t["vals"]["how"])
            elif k == "pm":
                g.update(value=t["vals"]["value"], sd=t["vals"]["sd"], how="mean ± sd over training seeds",
                         printed_as="mean ± sd")
            elif k in ("pct", "pct_num"):
                g.update(value=t["vals"]["value"], printed_as="percent (value is a fraction)")
            elif k == "count":
                g.update(value=t["vals"]["value"], printed_as="count")
            elif k == "p":
                g.update(value=t["vals"]["value"], printed_as="p-value")
            else:
                g.update(value=t["vals"]["value"])
            i += 1
        if k == "count" and g["value"] is not None and float(g["value"]).is_integer():
            g["value"] = int(g["value"])
        g["printed"] = plain(render(s[a:b]))
        g["end"] = b
        out.append(g)
    # pct ranges written "[a %, b %]" (two pct tokens inside brackets) stay two groups
    return out


def src_text(srcs: set) -> str:
    return "; ".join(sorted({bundle_path(x) for x in srcs}))


def macro_rows(tokenized) -> list[dict]:
    rows, section = [], ""
    for name, _row, src, val, _p in tokenized:
        if not name:
            section = re.sub(r"^(?:VI|VII)(?:-[A-Z0-9]+)?:\s*", "", scrub(src))
            if section.lower().startswith("abstract"):
                section = "abstract"
            continue
        gs = groups(val)
        base = name[:-2] if name.endswith("CI") and name[:-2] in KIND else name
        kind = KIND.get(base, "")
        for j, g in enumerate(gs, 1):
            how = g["how"]
            if (g["lo"] is not None) and not how:
                how = {"NB": NB_HOW, "bootstrap": BOOT_HOW}.get(kind, kind)
                if not how:
                    how = "t interval, 2 df (three seeds)" if "t interval" in src else BOOT_HOW
            rows.append(dict(macro=name, item=j if len(gs) > 1 else "", section=section, printed=g["printed"],
                             value=g["value"], ci_low=g["lo"], ci_high=g["hi"], interval=how, sd=g["sd"],
                             printed_as=g["printed_as"], source=scrub(translate_src(src)),
                             source_files=src_text(g["srcs"])))
        if not gs:  # a word (ordinal), no number
            rows.append(dict(macro=name, item="", section=section, printed=plain(render(val)), value="",
                             printed_as="text", source=scrub(translate_src(src)), source_files=""))
    return rows


TABLES = {
    # file: (paper label, short name, label columns, printed in the paper)
    "tab_t3_main.tex": ("tab:main", "table_main", 2, True),
    "tab_t4a_si_grid.tex": ("tab:si-grid", "table_si-grid", 1, True),
    "tab_t4b_si_guard.tex": ("tab:si-guard", "table_si-guard", 2, True),
    "tab_t4c_si_offgrid.tex": ("tab:si-offgrid", "table_si-offgrid", 2, True),
    "tab_t4d_si_srnet.tex": ("tab:si-cnn", "table_si-cnn", 1, True),
    "tab_t5a_shadows.tex": ("tab:shadow-outsider", "table_shadow-outsider", 2, True),
    "tab_t5b_count.tex": ("tab:count", "table_count", 2, True),
    "tab_t6a_qf95.tex": ("tab:covers-qf95", "table_covers-qf95", 2, True),
    "tab_t6b_alaska.tex": ("tab:covers-alaska", "table_covers-alaska", 1, True),
    "tab_t10a_dummy.tex": ("tab:sidechannels", "table_sidechannels-dummy", 1, True),
    "tab_t10c_filestructure.tex": ("tab:sidechannels", "table_sidechannels-filestructure", 1, True),
    "tab_t11a_ablations.tex": ("tab:ablations", "table_ablations", 1, True),
    "tab_t6c_cnn_transfer.tex": ("(not printed)", "extra_cnn-transfer", 2, False),
    "tab_t10b_padding.tex": ("(not printed)", "extra_padding", 1, False),
    "tab_t11b_coder.tex": ("(not printed)", "extra_coder", 1, False),
}
TABLE_HEADER = ["table", "generated_file", "part", "row", "column", "item", "printed", "value", "ci_low", "ci_high",
                "interval", "sd", "printed_as", "beyond_policy", "source_files"]


def split_cells(line: str) -> list[str]:
    line = re.sub(r"\\\\\s*$", "", line.strip())
    return [c.strip() for c in re.split(r"(?<!\\)&", line)]


def header_columns(lines: list[str], ncols: int) -> list[str]:
    """Column names from the header rows (between \\toprule and the first \\midrule)."""
    layers = []
    for ln in lines:
        if ln.startswith(r"\cmidrule") or ln.startswith(r"\toprule"):
            continue
        ln = re.sub(r"\\begin\{tabular\}\[b\]\{@\{\}c@\{\}\}(.*?)\\\\(.*?)\\end\{tabular\}", r"\1 \2", ln)
        cols = []
        for c in split_cells(ln):
            m = re.match(r"\\multicolumn\{(\d+)\}\{(?:[^{}]|\{[^{}]*\})*\}\{(.*)\}$", c)
            if m:
                cols += [plain(m.group(2))] * int(m.group(1))
            else:
                cols.append(plain(c))
        layers.append(cols)
    names = []
    for j in range(ncols):
        parts = [lay[j] for lay in layers if j < len(lay) and lay[j]]
        names.append(" | ".join(parts))
    return names


def table_rows(fname: str, cap: dict) -> list[dict]:
    label, _short, nlab, _printed = TABLES[fname]
    body = cap["body"]
    ncols = len(re.match(r"\\begin\{tabular\}\{@\{\}([^@]*)@\{\}\}", render(body[0])).group(1))
    i_top = body.index(r"\toprule")
    i_mid = next(i for i, b in enumerate(body) if b == r"\midrule")
    cols = header_columns(body[i_top + 1:i_mid], ncols)
    rows, carry, group = [], [""] * nlab, ""
    for ln in body[i_mid + 1:]:
        if ln in (r"\midrule", r"\bottomrule", r"\end{tabular}", "") or ln.startswith(r"\cmidrule"):
            continue
        m = re.match(r"\\multicolumn\{(\d+)\}\{(?:[^{}]|\{[^{}]*\})*\}\{(.*)\}\s*\\\\$", ln)
        if m and int(m.group(1)) == ncols:
            group = plain(m.group(2))
            continue
        cells = split_cells(ln)
        if len(cells) != ncols:
            raise SystemExit(f"{fname}: {len(cells)} cells, header has {ncols}: {plain(render(ln))[:120]}")
        for j in range(nlab):
            if plain(render(cells[j])):
                carry[j] = plain(render(cells[j]))
                for k in range(j + 1, nlab):
                    carry[k] = ""
        rowkey = " | ".join([group] + carry if group else carry)
        for j in range(nlab, ncols):
            gs = groups(cells[j])
            beyond = r"\dagger" in cells[j]
            for k, g in enumerate(gs, 1):
                rows.append(dict(table=label, generated_file=fname, part="body", row=rowkey, column=cols[j],
                                 item=k if len(gs) > 1 else "", printed=g["printed"], value=g["value"],
                                 ci_low=g["lo"], ci_high=g["hi"],
                                 interval=g["how"] or (BOOT_HOW if g["lo"] is not None else ""), sd=g["sd"],
                                 printed_as=g["printed_as"], beyond_policy=beyond, source_files=src_text(g["srcs"])))
    for n in cap["notes"]:
        gs = groups(n)
        for k, g in enumerate(gs, 1):
            before = plain(render(n[:g["start"]]))
            ctx = re.split(r"[.;:]\s", before)[-1].strip()
            ctx = " ".join(ctx.split()[-8:])
            rows.append(dict(table=label, generated_file=fname, part="note", row="note", column=ctx, item=k,
                             printed=g["printed"], value=g["value"], ci_low=g["lo"], ci_high=g["hi"],
                             interval=g["how"] or (BOOT_HOW if g["lo"] is not None else ""), sd=g["sd"],
                             printed_as=g["printed_as"], beyond_policy=False, source_files=src_text(g["srcs"])))
    return rows


# =============================================================================================
# C. Figures: the plotted values (the logic of build_paper_figures.py, without drawing)
# =============================================================================================
FIG_HEADER = ["figure", "panel", "series", "x_label", "x", "y", "error_low", "error_high", "error",
              "beyond_policy", "source_files"]
FIGURES = {  # paper label -> (csv name, generator file)
    "fig:detect": ("figure_detect", "fig_f3_detectability"),
    "fig:codingloss": ("figure_codingloss", "fig_f4_coding_loss"),
    "fig:si": ("figure_si", "fig_f5_side_information"),
    "fig:count": ("figure_count", "fig_f6_count"),
    "fig:photoauc": ("figure_photoauc", "fig_f9_photo_auc"),
    "fig:capacity": ("figure_capacity", "fig_f8_capacity"),
}


def point(fig, panel, series, xlab, x, fn, beyond=False):
    """fn() -> y or (y, lo, hi, kind); sources read inside fn are recorded."""
    CTX.append(set())
    try:
        r = fn()
        srcs = set(CTX[-1])
    except ps.Pending:
        CTX.pop()
        return None
    CTX.pop()
    y, lo, hi, kind = (r if isinstance(r, tuple) else (r, None, None, ""))
    return dict(figure=fig, panel=panel, series=series, x_label=xlab, x=x, y=float(y),
                error_low=None if lo is None else float(lo), error_high=None if hi is None else float(hi),
                error=kind, beyond_policy=beyond, source_files=src_text(srcs))


def figure_rows() -> dict[str, list[dict]]:
    RATE, J, auc = ps.RATE, bpt.J, bpt.auc
    out = {}
    P = "payload p (bpnzAC)"
    # ---- F3 (fig:detect)
    rows = []
    M1 = ["p0200", "p0500", "p1000", "p2000", "p4000"]
    M1X = ["p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]
    DG_PH = {"p0200": "rj/dctrgfr10k_sim_p0200.json", "p0500": "rj/dctrgfr10k_rule_p0500.json",
             "p1000": "rj/dctrgfr10k_rule_p1000.json", "p2000": "rj/dctrgfr10k_m7_p2000.json",
             "p4000": "rj/dctrgfr10k_sim_p4000.json"}
    DG_CMP = {"p0200": "rj/dctrgfr10k_sim_p0200.json", "p0500": "rj/dctrgfr10k_rule_p0500.json",
              "p1000": "rj/dctrgfr10k_rule_p1000.json", "p2000": "dr/dctrgfr10k_sim_p2000.json",
              "p4000": "rj/dctrgfr10k_sim_p4000.json"}
    sca = ["p0500", "p1000", "p2000"]
    for panel, ph, cmp_, codes in (("(a) DCTR+GFR", DG_PH, DG_CMP, M1),
                                   ("(b) SCA-GFR", {c: f"rj/sca10k_{c}.json" for c in sca},
                                    {c: f"dr/sca10k_{c}.json" for c in sca}, sca)):
        for c in codes:
            rows.append(point("fig:detect", panel, "Phasm", P, RATE[c], lambda c=c: auc(ph[c], "phasm", "F3"),
                              RATE[c] > 0.2 + 1e-9))
        for arm, name in (("juni-pub", "published J-UNIWARD"), ("uerd", "UERD")):
            for c in codes:
                d_ = bpt.L(cmp_[c], "F3")
                if arm in (d_.get("arms") or d_[ps.model_of(d_)]["arms"]):
                    rows.append(point("fig:detect", panel, name, P, RATE[c],
                                      lambda c=c, arm=arm: auc(cmp_[c], arm, "F3"), RATE[c] > 0.2 + 1e-9))
    SR, JS = "srnet/srnet_stats.json", "jin/jin_stats.json"
    for arm, name in (("phasm", "Phasm"), ("juni-pub", "published J-UNIWARD")):
        for c in M1X:
            def srn(arm=arm, c=c):
                if c == "p0200":
                    v = [J(SR, "F3", "runs", f"{arm}-p0200-s42", "auc")]
                    return (v[0], v[0], v[0], "one seed (42), no error bar")
                v = [J(SR, "F3", "runs", f"{arm}-{c}-s{sd}", "auc") for sd in (42, 43, 44)]
                m, sd_ = ps.mean_sd(v)
                return (m, m - sd_, m + sd_, "mean ± sd over three training seeds")
            rows.append(point("fig:detect", "(c) SRNet, matched", name, P, RATE[c], srn, RATE[c] > 0.2 + 1e-9))
        for c, suf in (("p0500", "-p0500-from-p1000-s42"), ("p1000", "-p1000-s42"), ("p2000", "-p2000-s42")):
            def jin(arm=arm, suf=suf):
                r = J(JS, "F3", "runs", arm + suf)
                return (r["auc"], r["auc_ci"][0], r["auc_ci"][1], BOOT_HOW + ", one seed")
            rows.append(point("fig:detect", "(d) JIN-SRNet, matched", name, P, RATE[c], jin))
    out["fig:detect"] = rows
    # ---- F4 (fig:codingloss)
    ce, hs = "rj/coder_eff_10k.json", "rj/m7_hsweep.json"
    rows = []
    for c in ["p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]:
        def co(c=c):
            r = J(ce, "F4", "release", c)
            return (r["d_over_bound_median"], r["d_over_bound_iqr"][0], r["d_over_bound_iqr"][1], "interquartile range")
        rows.append(point("fig:codingloss", "main", "Phasm (h = 9), median distortion / bound", P, RATE[c], co))
    em = J(ce, "F4", "release", "empty")

    def emp():
        r = J(ce, "F4", "release", "empty")
        return (r["d_over_bound_median"], r["d_over_bound_iqr"][0], r["d_over_bound_iqr"][1], "interquartile range")
    rows.append(point("fig:codingloss", "main", "empty message (smallest frame); x = median rate", P,
                      em["rate_median"], emp))
    rows.append(point("fig:codingloss", "main", "one code width per layer", P, 0.20,
                      lambda: J(ce, "F4", "arms_p2000_10k", "nomix", "d_over_bound_median")))
    for c in ("p0500", "p1000", "p2000"):
        for h in (7, 8, 9, 10, 11, 12):
            rows.append(point("fig:codingloss", "inset", f"p = {RATE[c]:.2f}, median distortion / (h = 9)",
                              "constraint height h", h,
                              lambda c=c, h=h: J(hs, "F4", "by_payload", c, f"h{h}", "dist_ratio_to_h9_median")))
    out["fig:codingloss"] = rows
    # ---- F5 (fig:si)
    rows = []
    for panel, pat in (("(a) QF 75", "dr/m2_si75_{det}_{code}.json"), ("(b) QF 92", "rj/m2qf_si92_{det}_{code}.json")):
        for det in ("dctr", "gfr"):
            for arm, lab, cap in (("N", "plain", 0.20), ("X", "exact side information", 0.25)):
                for c in ps.CODES:
                    src = pat.format(det=det, code=c)
                    rows.append(point("fig:si", panel, f"{det.upper()}, {lab}", P, RATE[c],
                                      lambda src=src, arm=arm: auc(src, arm, "F5"), RATE[c] > cap + 1e-9))
    out["fig:si"] = rows
    # ---- F6 (fig:count)
    rows = []
    SIZES = [("b64", "64 B"), ("s0250", "0.025"), ("s0500", "0.05"), ("s1000", "0.10")]
    q, wb, srt = "rj/m4_quant.json", "rj/m4_whitebox_auc.json", "srnet/srnet_m3m4_tail_stats.json"
    for k, arm, panel in ((0, "sh1", "(a) primary alone vs + one shadow"), (1, "sh2", "(b) one vs two shadows")):
        for s_, lab in SIZES:
            bey = (k == 1 and s_ == "s1000")
            for det in ("dctr", "gfr"):
                rows.append(point("fig:count", panel, det.upper(), "shadow size", lab,
                                  lambda det=det, s_=s_: auc(f"rj/m4_{det}_p1000-{s_}_ref{k}.json", arm, "F6"), bey))
            test = "sh0_vs_sh1" if k == 0 else "sh1_vs_sh2"
            rows.append(point("fig:count", panel, "payload estimator", "shadow size", lab,
                              lambda s_=s_, test=test: J(q, "F6", "tests", f"p1000-{s_}_{test}", "auc"), bey))
            if k == 1 and s_ != "s0250":
                rows.append(point("fig:count", panel, "SRNet", "shadow size", lab,
                                  lambda s_=s_: J(srt, "F6", "runs", f"m4-sh1v2-{s_}-s42", "auc"), bey))
            if k == 0 and s_ in ("b64", "s1000"):
                r = point("fig:count", panel, "JIN-SRNet", "shadow size", lab,
                          lambda s_=s_: bpt.fut("jin-count", "F6", "runs", f"m4-sh0v1-p1000-{s_}-s42", "auc"), bey)
                if r:
                    rows.append(r)
            pk = f"{s_}:sh0_vs_sh1_{s_}" if k == 0 else f"{s_}:sh1_{s_}_vs_sh2_{s_}"
            rows.append(point("fig:count", panel, "key-derived statistics (best)", "shadow size", lab,
                              lambda pk=pk: max(v["auc"] for v in J(wb, "F6", "pairs", pk, "stats").values()
                                                if v["group"] == "attack"), bey))
    out["fig:count"] = rows
    # ---- F8 (fig:capacity)
    rows = []
    CTX.append(set())
    caprows = ps.capacity_rows("F8")
    csrc = set(CTX.pop())
    by = defaultdict(list)
    for r in caprows:
        by[(r["kind"], "native" if r["kind"] == "native" else r["mp"])].append(r)
    sizes = sorted({float(m) for k_, m in by if k_ == "jpeg"})
    for fld, lab in (("ghostComfort", "comfort"), ("ghostCaution", "caution"), ("ghostMax", "maximum")):
        for kind, klab in (("jpeg", "cover from the writer"), ("png", "exact side information")):
            for sz in sizes:
                key = (kind, f"{sz:g}")
                if key not in by:
                    continue
                rows.append(dict(figure="fig:capacity", panel="main", series=f"{lab}, {klab} (median bytes)",
                                 x_label="image size (megapixels)", x=sz,
                                 y=st.median(float(r[fld]) for r in by[key]), error_low=None, error_high=None,
                                 error=f"median over {len(by[key])} photos", beyond_policy=False,
                                 source_files=src_text(csrc)))
        nat = by[("native", "native")]
        rows.append(dict(figure="fig:capacity", panel="main", series=f"{lab}, the JPEG as the camera wrote it (median bytes)",
                         x_label="image size (megapixels); x = median size", x=st.median(float(r["mp"]) for r in nat),
                         y=st.median(float(r[fld]) for r in nat), error_low=None, error_high=None,
                         error=f"median over {len(nat)} photos", beyond_policy=False, source_files=src_text(csrc)))
    out["fig:capacity"] = rows
    # ---- F9 (fig:photoauc)
    rows = []
    m6 = "rj/m6_stats.json"
    BANDS = [("comfort", "comfort"), ("caution", "caution"), ("p0250", "0.025"), ("p0500", "0.05"),
             ("p1000", "0.10"), ("max", "max")]
    for arm, lab in (("A", "the JPEG as the camera wrote it"), ("B", "side information from re-processed pixels")):
        for b, blab in BANDS:
            def ph(b=b):
                r = J(m6, "F9", f"{arm}_{b}")
                return (r["choice_auc"], r["choice_auc_ci95"][0], r["choice_auc_ci95"][1],
                        "bootstrap 95 % within folds")
            rows.append(point("fig:photoauc", "main", f"{lab}, per photo", "payload limit (comfort, caution, max) or fixed payload (bpnzAC)", blab, ph))
            rows.append(point("fig:photoauc", "main", f"{lab}, per tile", "payload limit (comfort, caution, max) or fixed payload (bpnzAC)", blab,
                              lambda b=b: J(m6, "F9", f"{arm}_{b}", "tile_auc")))
            rows.append(point("fig:photoauc", "(alt text)", f"{lab}, median payload (kB = 1,000 bytes)",
                              "payload limit (comfort, caution, max) or fixed payload (bpnzAC)", blab,
                              lambda b=b: J(m6, "F9", f"{arm}_{b}", "payload", "kb_median") * 1.024))
    out["fig:photoauc"] = rows
    for k_ in out:
        out[k_] = [r for r in out[k_] if r]
    return out


# =============================================================================================
# D. Result files: raw copies, the tidy table all_results.csv, the non-JSON inputs
# =============================================================================================
ARM = {
    "phasm": "Phasm", "juni-pub": "published J-UNIWARD", "juni-same": "J-UNIWARD with Phasm's costs",
    "juni-dmatch": "J-UNIWARD at Phasm's distortion", "juni-ac": "J-UNIWARD with Phasm's costs, AC only",
    "uerd": "UERD", "rclamp": "Phasm, rounded and clamped cost input", "round": "Phasm, rounded cost input",
    "nomix": "Phasm, one code width per layer", "nopair": "Phasm, fixed pairing (s = 0)",
    "N": "Phasm, plain (cover JPEG)", "X": "Phasm, exact side information",
    "N20": "Phasm, plain at 0.20", "X20": "Phasm, exact side information at 0.20",
    "X25": "Phasm, exact side information at 0.25",
    "Dg": "Phasm, decoded-JPEG test on (guarded)", "D": "Phasm, decoded-JPEG test removed (unguarded)",
    "P": "Phasm, plain on the QF 95 original",
    "sh0": "Phasm, primary alone", "sh1": "Phasm, primary + one shadow", "sh2": "Phasm, primary + two shadows",
    "sh3": "Phasm, primary + three shadows",
    "s3": "Phasm, 3 x 10.68 x sqrt(nzAC) bits", "s6": "Phasm, 6 x 10.68 x sqrt(nzAC) bits",
    "c05": "Phasm, constant rate 0.05",
    "release": "Phasm",
}
COMPARISON = {"juni-pub", "juni-same", "juni-dmatch", "juni-ac", "uerd"}
DET = {"dctr": "DCTR", "gfr": "GFR", "dctrgfr": "DCTR+GFR", "sca": "SCA-GFR", "hist": "first-order histogram (92-d)",
       "4e": "low-order features (SPAM, DCT histograms, LSB statistics)", "4emlp": "low-order features",
       "lite": "lite rich features (GFR-lite, SRMQ1-lite, DCTR-lite; 2,124-d)"}
MODEL = {"ens": "FLD ensemble (Kodovsky)", "xgb": "gradient-boosted trees (XGBoost)", "fld": "FLD", "mlp": "MLP"}
METRIC = {"auc": "AUC", "pe": "P_E_rule", "tpr": "TPR at FPR 1e-2", "pe_min": "P_E", "dauc": "dAUC",
          "dpe": "dP_E_rule", "dpe_min": "dP_E", "dtpr": "dTPR at FPR 1e-2", "tpr_1e-2": "TPR at FPR 1e-2",
          "tpr_1e-3": "TPR at FPR 1e-3", "dtpr_1e-2": "dTPR at FPR 1e-2", "dtpr_1e-3": "dTPR at FPR 1e-3"}
BOSS75 = "BOSSbase 1.01, gray 512x512, JPEG QF 75 (Pillow)"
BOSS95 = "BOSSbase 1.01, gray 512x512, JPEG QF 95 (Pillow)"
LARGE = "600 large camera photos (Wikimedia Commons; the JPEG as the camera wrote it)"
ALL_HEADER = ["experiment", "dataset", "qf", "detector", "model", "arm", "arm_code", "comparison_arm",
              "comparison_arm_code", "difference", "payload_bpnzac", "payload_code", "shadows", "shadow_size", "seed",
              "metric", "estimate", "ci_low", "ci_high", "interval_method", "alt_ci_low", "alt_ci_high",
              "alt_interval_method", "se_nadeau_bengio", "sd", "n_images", "folds_x_seeds", "d_sub", "beyond_policy",
              "in_paper", "source_file", "source_key"]
M4_BEYOND = {("s1000", 1, "sh2"), ("s1000", 0, "sh2"), ("s0500", 0, "sh3"), ("s0500", 2, "sh3")}
SIZE = {"b64": "64 B", "s0250": "0.025 bpnzAC", "s0500": "0.05 bpnzAC", "s1000": "0.10 bpnzAC"}


def rate(code):
    if code == "empty":
        return 0.0
    if code and re.fullmatch(r"p\d{4}", code):
        return int(code[1:]) / 10000
    return ""


def file_meta(short: str) -> dict:
    """Experiment, dataset, detector and payload of a result file, from its name."""
    stem = Path(short).stem
    rerun = short.startswith("dr/")
    m = {"experiment": "", "dataset": "", "qf": "", "detector": "", "payload_code": "", "shadow_size": "",
         "ref_k": None}
    r = re.fullmatch(r"(dctr|gfr|dctrgfr|hist|4e)10k_(sim|simgrid|m1|rule|dmatch|ac|ac-vs-same|dmatch-vs-same|m7|val|d13)_"
                     r"(empty|p\d{4})(?:_(fld|xgb))?(?:_fixed(\d+))?", stem)
    if r:
        det, kind, code, sfx = r.group(1), r.group(2), r.group(3), r.group(4)
        exp = {"dmatch": "coding loss (J-UNIWARD at Phasm's distortion)", "ac": "embedding domain (AC-only J-UNIWARD)",
               "ac-vs-same": "embedding domain (AC-only vs all-coefficient J-UNIWARD)",
               "dmatch-vs-same": "coding loss (distortion-matched vs same-cost J-UNIWARD)",
               "m7": "design ablations", "val": "pipeline check (published J-UNIWARD at 0.40)",
               "d13": "rounded cost input"}.get(kind, "one message, Phasm vs comparison methods")
        m.update(experiment=exp, dataset=BOSS75, qf=75, detector=DET["lite"] if sfx or (det == "gfr" and False) else DET[det],
                 payload_code=code)
        return m
    r = re.fullmatch(r"sca10k_(p\d{4})(?:_(.+))?", stem)
    if r:
        m.update(experiment="one message, Phasm vs comparison methods (selection-channel-aware)", dataset=BOSS75, qf=75,
                 detector="SCA-GFR (each arm with its own cost map)", payload_code=r.group(1))
        return m
    r = re.fullmatch(r"dctrgfr_alaska75_(p\d{4})", stem)
    if r:
        m.update(experiment="other covers: ALASKA-2", dataset="ALASKA-2, gray 512x512, JPEG QF 75 (484 covers)", qf=75,
                 detector="DCTR+GFR", payload_code=r.group(1))
        return m
    r = re.fullmatch(r"(qf95|qf95cl)_(dctr|gfr|dctrgfr|hist|4e)_(empty|p\d{4})", stem)
    if r:
        m.update(experiment="other covers: QF 95" + (" (coding-loss arms)" if r.group(1) == "qf95cl" else ""),
                 dataset=BOSS95, qf=95, detector=DET[r.group(2)], payload_code=r.group(3))
        return m
    r = re.fullmatch(r"(m2|m2qf)_(si75|si92|gD|gP|og75-33|og75-44|og95-33|rs95)_(dctr|gfr|hist|4e)(?:_(p\d{4}))?", stem)
    if r:
        src, det, code = r.group(2), r.group(3), r.group(4) or "p2000"
        ds = {"si75": ("BOSSbase 1.01 raw pixels; covers written by Phasm's cover writer at QF 75", 75),
              "si92": ("BOSSbase 1.01 raw pixels; covers written by Phasm's cover writer at QF 92", 92),
              "gD": ("BOSSbase QF 95 JPEGs decoded at the same size and re-encoded at QF 92 (decoded-JPEG precovers)", 92),
              "gP": ("BOSSbase QF 95 JPEGs decoded at the same size and re-encoded at QF 92 (decoded-JPEG precovers)", 92),
              "og75-33": ("BOSSbase QF 75 decodes shifted by (3, 3) pixels, re-encoded at QF 92", 92),
              "og75-44": ("BOSSbase QF 75 decodes shifted by (4, 4) pixels, re-encoded at QF 92", 92),
              "og95-33": ("BOSSbase QF 95 decodes shifted by (3, 3) pixels, re-encoded at QF 92", 92),
              "rs95": ("BOSSbase QF 95 decodes resampled, re-encoded at QF 92", 92)}[src]
        exp = ("exact side information vs plain" if src.startswith("si") else
               "decoded-JPEG precovers, test on vs off" if src in ("gD", "gP") else "decodes the decoded-JPEG test misses")
        detn = DET[det] + (" (colour variant, 11,214-d)" if det == "4e" else "")
        if r.group(1) == "m2qf" and det in ("dctr", "gfr"):
            detn += " (quantisation steps of the cover QF)"
        m.update(experiment=exp, dataset=ds[0], qf=ds[1], detector=detn, payload_code=code)
        return m
    r = re.fullmatch(r"m3_(dctr|gfr|dctrgfr|hist|4e)_(p\d{4})", stem)
    if r:
        m.update(experiment="shadow messages, outsider (same total payload)", dataset=BOSS75, qf=75,
                 detector=DET[r.group(1)], payload_code=r.group(2))
        return m
    r = re.fullmatch(r"m4_(dctr|gfr|dctrgfr|hist|4e|4emlp)_p1000-(b64|s\d{4})_ref(\d)", stem)
    if r:
        m.update(experiment="shadow messages, coercer's count test (primary 0.10)", dataset=BOSS75, qf=75,
                 detector=DET[r.group(1)], payload_code="p1000", shadow_size=SIZE[r.group(2)], ref_k=int(r.group(3)),
                 size=r.group(2))
        return m
    r = re.fullmatch(r"m6sqrt_(\d+)", stem)
    if r:
        m.update(experiment=f"square-root law, nested gray crops {r.group(1)}x{r.group(1)}",
                 dataset="Wikimedia Commons secondary photos (1,000), gray crops, covers by Phasm's writer at QF 92",
                 qf=92, detector="DCTR+GFR")
        return m
    r = re.fullmatch(r"dsub_q(75|95)_(dctr|gfr|dctrgfr)_(p\d{4})_d(\d+)", stem)
    if r:
        m.update(experiment=f"ensemble subspace size fixed at {r.group(4)} for all arms",
                 dataset=BOSS75 if r.group(1) == "75" else BOSS95, qf=int(r.group(1)), detector=DET[r.group(2)],
                 payload_code=r.group(3))
        return m
    r = re.fullmatch(r"xsrc_(boss2alaska|alaska2boss)_(p\d{4})", stem)
    if r:
        m.update(experiment="cross-source: trained on " + ("BOSSbase, applied to ALASKA-2" if r.group(1) == "boss2alaska"
                                                           else "ALASKA-2, applied to BOSSbase"),
                 dataset="BOSSbase 1.01 QF 75 and ALASKA-2 QF 75", qf=75, detector="DCTR+GFR", payload_code=r.group(2))
        return m
    names = {
        "srnet_stats": ("matched SRNet, one message", BOSS75, "SRNet (matched)"),
        "srnet_m2_stats": ("matched SRNet, exact side information vs plain", "BOSSbase raw pixels, writer covers", "SRNet (matched)"),
        "srnet_m3_stats": ("matched SRNet, shadow messages (outsider)", BOSS75, "SRNet (matched)"),
        "srnet_m3m4_tail_stats": ("matched SRNet, shadow messages (outsider seeds; count test)", BOSS75, "SRNet (matched)"),
        "srnet_m7_stats": ("matched SRNet, design ablations", BOSS75, "SRNet (matched)"),
        "srnet_randomkey_check": ("matched SRNet, fixed vs random key", BOSS75, "SRNet (matched)"),
        "jin_stats": ("matched JIN-SRNet (fine-tuned from the authors' weights)", "BOSSbase 1.01 QF 75 / QF 95", "JIN-SRNet"),
        "m5_cnn": ("CNN transfer (models applied to other covers)", "ALASKA-2 QF 75; BOSSbase QF 95; BOSSbase QF 75", "SRNet / JIN-SRNet"),
        "aletheia_offshelf": ("off-the-shelf detector (aletheia EfficientNet)", BOSS75, "aletheia EfficientNet"),
        "coder_eff_10k": ("coder efficiency (distortion / bound)", BOSS75, ""),
        "m7_hsweep": ("constraint-height sweep", BOSS75 + ", random 400", ""),
        "m7_reprice": ("re-pricing of every arm's changes (1,500 covers)", BOSS75, ""),
        "m7_reprice_10k": ("re-pricing of every arm's changes", BOSS75, ""),
        "m6_stats": ("large photos, JIN-SRNet per photo", LARGE, "JIN-SRNet on 512x512 tiles"),
        "m6_rjca": ("large photos, reverse JPEG compatibility attack (QF 100)", "the 109 large photos the camera wrote at QF 100", "reverse JPEG compatibility"),
        "m9_stats": ("side channels outside the coefficients", "writer covers 1000x740 colour QF 92; large photos", ""),
        "m4_quant": ("count test: payload-estimating coercer", BOSS75, "ridge payload estimator on DCTR+GFR"),
        "m4_whitebox_auc": ("count test: informed coercer (key-derived statistics)", BOSS75, "key-derived statistics"),
        "m4_whitebox_fusion": ("count test: trained detectors fused with key-derived statistics", BOSS75, ""),
        "m3_changes_p0500": ("shadow messages: changes and pixel energy", BOSS75, ""),
        "m3_changes_p1000": ("shadow messages: changes and pixel energy", BOSS75, ""),
        "m3_changes_p2000": ("shadow messages: changes and pixel energy", BOSS75, ""),
        "ci_check": ("interval check: bootstrap vs Nadeau-Bengio", "", ""),
        "holm_primary": ("Holm correction over the primary comparisons", "", ""),
        "cl_share_ci": ("coding loss: interval on the share closed", BOSS75, "DCTR+GFR"),
        "sca_did": ("selection-channel awareness: difference in differences", BOSS75, "SCA-GFR vs GFR"),
        "g5a_layers": ("layer balance without the key", BOSS75, ""),
        "g5c_costs": ("cost cross-check against the reference J-UNIWARD", BOSS75, ""),
    }
    if stem in names:
        e, ds, det = names[stem]
        m.update(experiment=e, dataset=ds, detector=det)
    else:
        m.update(experiment=stem)
    if rerun:
        m["experiment"] += " [one ensemble d_sub for all arms]"
    return m


def in_paper(short: str, key: tuple) -> bool:
    if short in FULL_USE:
        return True
    for a in ACCESS.get(short, ()):
        if a and (a[:len(key)] == key or key[:len(a)] == a):
            return True
    return False


FULL_USE = {"rj/m4_whitebox_fusion.json"}


def dsub_of(d: dict, model: str, arm: str) -> str:
    fits = d.get(f"{model}_fits", {}).get(f"{model}_{arm}")
    if not fits:
        return ""
    v = sorted({f.get("d_sub") for f in fits if isinstance(f, dict) and f.get("d_sub") is not None})
    if not v:
        return ""
    return str(v[0]) if len(v) == 1 else f"{v[0]}-{v[-1]} (per fold)"


def beyond(meta: dict, arm: str, code: str) -> bool:
    rt = rate(code)
    if rt == "" or rt is None:
        return False
    if meta.get("ref_k") is not None:
        return (meta["size"], meta["ref_k"], arm) in M4_BEYOND
    if arm in ("X", "X20", "X25"):
        return rt > 0.25 + 1e-9
    if arm == "Dg" and code == "p2000":
        return True
    return rt > 0.20 + 1e-9


def flatten_detector(short: str, d: dict) -> list[dict]:
    meta = file_meta(short)
    rows = []
    code = meta["payload_code"]
    for model in ("ens", "xgb", "fld", "mlp"):
        if model not in d:
            continue
        blk = d[model]
        n = blk.get("n_images", d.get("n_pairs", ""))
        fs = f"5 x {len(d.get('seeds', [2026, 12345, 99]))}"
        arms = blk.get("arms") or [k for k, v in blk.items() if isinstance(v, dict) and "auc" in v]
        base = dict(experiment=meta["experiment"], dataset=meta["dataset"], qf=meta["qf"], detector=meta["detector"],
                    model=MODEL[model], payload_bpnzac=rate(code), payload_code=code, shadow_size=meta["shadow_size"],
                    n_images=n, folds_x_seeds=fs, source_file=bundle_path(short))
        for arm in arms:
            a = blk[arm]
            for mk in ("auc", "pe", "tpr", "pe_min"):
                if mk not in a:
                    continue
                v = a[mk]
                row = dict(base, arm=ARM.get(arm, arm), arm_code=arm, metric=METRIC[mk], estimate=v.get("mean"),
                           sd=v.get("sd_folds"), d_sub=dsub_of(d, model, arm), beyond_policy=beyond(meta, arm, code),
                           in_paper=in_paper(short, (model, arm, mk)), source_key=f"{model}.{arm}.{mk}")
                if "ci95" in v:
                    row.update(ci_low=v["ci95"][0], ci_high=v["ci95"][1], interval_method=BOOT_HOW)
                rows.append(row)
                if mk == "pe_min" and "null_floor" in v:
                    rows.append(dict(base, arm=ARM.get(arm, arm), arm_code=arm,
                                     metric="P_E null floor (a blind detector's expected P_E)",
                                     estimate=v["null_floor"], beyond_policy=False,
                                     in_paper=in_paper(short, (model, arm, "pe_min", "null_floor")),
                                     source_key=f"{model}.{arm}.pe_min.null_floor"))
        for pk, pv in blk.items():
            if not pk.startswith("paired_vs_"):
                continue
            ref = pk[len("paired_vs_"):]
            for arm, dd in pv.items():
                for dm, v in dd.items():
                    if not isinstance(v, dict) or "mean" not in v:
                        continue
                    flip = ref == "phasm" and arm in COMPARISON
                    mval, se = v["mean"], v.get("se_nadeau_bengio")
                    lo = hi = blo = bhi = None
                    if se is not None:
                        lo, hi = mval - ps.NB_Q95 * se, mval + ps.NB_Q95 * se
                    if "ci95" in v:
                        blo, bhi = v["ci95"]
                    if flip:
                        mval = -mval
                        lo, hi = (None, None) if lo is None else (-hi, -lo)
                        blo, bhi = (None, None) if blo is None else (-bhi, -blo)
                        a_, b_ = ref, arm
                    else:
                        a_, b_ = arm, ref
                    rows.append(dict(base, arm=ARM.get(a_, a_), arm_code=a_, comparison_arm=ARM.get(b_, b_),
                                     comparison_arm_code=b_, difference=f"{ARM.get(a_, a_)} - {ARM.get(b_, b_)}",
                                     metric=METRIC.get(dm, dm), estimate=mval, ci_low=lo, ci_high=hi,
                                     interval_method=NB_HOW if se is not None else "",
                                     alt_ci_low=blo, alt_ci_high=bhi, alt_interval_method=BOOT_HOW if blo is not None else "",
                                     se_nadeau_bengio=se, d_sub=f"{dsub_of(d, model, a_)} / {dsub_of(d, model, b_)}".strip(" /"),
                                     beyond_policy=beyond(meta, arm, code) or beyond(meta, ref, code),
                                     in_paper=in_paper(short, (model, pk, arm, dm)),
                                     source_key=f"{model}.{pk}.{arm}.{dm}" + (" (sign reversed)" if flip else "")))
    return rows


JOB = re.compile(r"(?:(qf95)/)?(phasm|juni-pub|juni-same|juni-dmatch|m2-q(75|92)-([NX])|m3-sh(\d)|m4-sh(\d)v(\d)|m7-(\w+)|phasm-rk)"
                 r"-(p\d{4}|b64|s\d{4})(?:-(b64|s\d{4}))?(?:-from-p1000)?-s(\d+)$")


def job_fields(job: str) -> dict:
    m = JOB.match(job)
    if not m:
        return {}
    out = {"seed": int(m.group(11))}
    g = m.group(2)
    code = m.group(9)
    if m.group(3):
        arm = m.group(4)
        out["qf"] = int(m.group(3))
    elif m.group(5):
        arm = f"sh{m.group(5)}"
    elif m.group(6):
        arm = f"sh{m.group(7)}"
        out["comparison_arm_code"] = f"sh{m.group(6)}"
        out["comparison_arm"] = ARM[f"sh{m.group(6)}"]
    elif m.group(8):
        arm = m.group(8)
    elif g == "phasm-rk":
        arm = "phasm"
    else:
        arm = g
    if m.group(6):  # m4-sh0v1-p1000-s1000 / m4-sh1v2-s1000
        size = m.group(10) or code
        out["shadow_size"] = SIZE.get(size, size)
        code = "p1000"
    out.update(arm=ARM.get(arm, arm), arm_code=arm, payload_code=code, payload_bpnzac=rate(code))
    if m.group(1):
        out["qf"] = 95
    return out


def flatten_generic(short: str, d) -> list[dict]:
    meta = file_meta(short)
    stem = Path(short).stem
    rows = []
    base = dict(experiment=meta["experiment"], dataset=meta["dataset"], qf=meta["qf"], detector=meta["detector"],
                source_file=bundle_path(short), payload_code=meta["payload_code"], payload_bpnzac=rate(meta["payload_code"]))
    cnn = stem.startswith("srnet") or stem == "jin_stats"

    def ci_of(node, k):
        for c in (f"{k}_ci", f"{k}_ci95") + (("ci95", "ci") if k in ("mean", "auc", "share", "did", "estimate") else ()):
            v = node.get(c)
            if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                return v, c
        return None, None

    def emit(path, k, v, node):
        key = path + (k,)
        civ, cik = ci_of(node, k)
        row = dict(base, metric=METRIC.get(k, k), estimate=v, source_key=".".join(key), in_paper=in_paper(short, key))
        if civ:
            row.update(ci_low=civ[0], ci_high=civ[1], interval_method=BOOT_HOW + (" (as stored)" if not cnn else ""))
        # context from the path: CNN job names, paired differences, payload codes
        for pth in path:
            jf = job_fields(pth.split(" - ")[0]) if cnn or stem == "m5_cnn" else {}
            if jf:
                row.update({kk: vv for kk, vv in jf.items() if kk not in ("comparison_arm", "comparison_arm_code")
                            or row.get("comparison_arm") in (None, "")})
                if "comparison_arm" in jf and not row.get("comparison_arm"):
                    row.update(comparison_arm=jf["comparison_arm"], comparison_arm_code=jf["comparison_arm_code"],
                               difference=f"{jf['arm']} vs {jf['comparison_arm']} (count test)")
            pc = re.search(r"(?:^|[-_/])(p\d{4})(?:$|[-_])", pth)
            if pc and not row.get("payload_code"):
                row.update(payload_code=pc.group(1), payload_bpnzac=rate(pc.group(1)))
        if stem == "m5_cnn" and path:
            parts = path[0].split("/")
            jf = job_fields(parts[1]) if len(parts) > 1 else {}
            row.update(jf)
            row["detector"] = {"srnet": "SRNet (matched, QF 75)", "jin": "JIN-SRNet (matched, QF 75)"}.get(parts[0], parts[0])
            row["dataset"] = {"alaska75": "ALASKA-2 QF 75 (484 covers)", "boss95": BOSS95,
                              "boss75x": BOSS75 + "; model trained on published J-UNIWARD, tested on Phasm"}.get(parts[-1], "")
        # sign of stored paired differences
        if k.startswith("d") and k[1:] in ("auc", "pe", "pe_min", "tpr_1e-2", "tpr_1e-3") or k in ("dauc",):
            flip, desc = False, ""
            p0 = path[0] if path else ""
            if p0 == "paired_vs_release" and len(path) >= 3 and path[2] in COMPARISON:
                flip, desc = True, f"Phasm - {ARM[path[2]]}"
                row.update(arm="Phasm", arm_code="phasm", comparison_arm=ARM[path[2]], comparison_arm_code=path[2])
            elif p0 == "paired_vs_release":
                desc = f"{row.get('arm', path[-1])} - Phasm"
                row.update(comparison_arm="Phasm", comparison_arm_code="phasm")
            elif p0 == "paired" and stem == "jin_stats":
                flip, desc = True, "Phasm - published J-UNIWARD"
                row.update(arm="Phasm", arm_code="phasm", comparison_arm=ARM["juni-pub"], comparison_arm_code="juni-pub")
            elif p0 == "dmatch" and len(path) >= 3:
                lab = {"rest": "juni-dmatch", "gap_juni-same": "juni-same", "gap_juni-pub": "juni-pub"}.get(path[2])
                if lab:
                    desc = f"Phasm - {ARM[lab]}"
                    row.update(arm="Phasm", arm_code="phasm", comparison_arm=ARM[lab], comparison_arm_code=lab)
            elif stem == "srnet_m2_stats" and p0 == "paired":
                desc = "exact side information - plain (" + path[1] + ")"
            elif stem in ("srnet_m3_stats",) and p0 == "paired" and len(path) > 2:
                desc = path[2].replace("m3-", "").replace("_vs_", " - ")
            elif stem == "srnet_m3m4_tail_stats" and p0 == "m3_paired_sh1_vs_sh0":
                desc = "primary + one shadow - primary alone"
            elif stem == "srnet_randomkey_check" and p0 == "paired":
                desc = path[1].replace("_minus_", " - ").replace("_", " ")
            elif stem.startswith("xsrc_") and "paired_vs_ref" in path:
                flip, desc = True, f"Phasm - {ARM.get(path[1], path[1])}"
                row.update(arm="Phasm", arm_code="phasm", comparison_arm=ARM.get(path[1], path[1]), comparison_arm_code=path[1])
            if flip:
                row["estimate"] = -v
                if civ:
                    row.update(ci_low=-civ[1], ci_high=-civ[0])
                row["source_key"] += " (sign reversed)"
            if desc:
                row["difference"] = desc
        if stem.startswith("xsrc_") and len(path) >= 2 and path[0] == "arms" and "paired_vs_ref" not in path:
            row.update(arm=ARM.get(path[1], path[1]), arm_code=path[1])
        if stem == "m6_stats" and path and re.fullmatch(r"[AB]_\w+", path[0]):
            a_, band = path[0].split("_", 1)
            row.update(arm={"A": "Phasm, plain, on the JPEG as the camera wrote it",
                            "B": "Phasm, side information from re-processed pixels (decoded, realigned, rewritten by the cover writer)"}[a_],
                       arm_code=a_, payload_code=band, payload_bpnzac=rate(band) if band.startswith("p") else "")
        if cnn and not row.get("qf"):
            row["qf"] = 75
        rows.append(row)

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, bool) or v is None or isinstance(v, str):
                    continue
                if isinstance(v, (int, float)):
                    emit(path, str(k), v, node)
                elif isinstance(v, list):
                    if k.endswith("_ci") or k.endswith("_ci95") or k in ("ci95", "ci"):
                        base_k = k[:-3] if k.endswith("_ci") else k[:-5] if k.endswith("_ci95") else None
                        if (base_k and base_k in node) or (k in ("ci95", "ci") and any(x in node for x in ("mean", "auc", "share", "did", "estimate"))):
                            continue
                    if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
                        for i, x in enumerate(v):
                            emit(path + (str(k),), str(i), x, {})
                    else:
                        for i, x in enumerate(v):
                            walk(x, path + (str(k), str(i)))
                elif isinstance(v, dict):
                    walk(v, path + (str(k),))
        elif isinstance(node, list):
            for i, x in enumerate(node):
                walk(x, path + (str(i),))
    walk(d, ())
    for r in rows:
        if r.get("payload_code") and "beyond_policy" not in r:
            r["beyond_policy"] = beyond({"ref_k": None}, r.get("arm_code", ""), r["payload_code"]) \
                if r.get("arm_code") or cnn else ""
    return rows


PATH_SUBS = [
    (re.compile(r"/Volumes/EXTDISK/phasm-stego/phasm/eval/"), "<eval>/"),
    (re.compile(r"/Volumes/EXTDISK/tmp/phasm-marketing/campaign/"), "<campaign>/"),
    (re.compile(r"/Volumes/EXTDISK/tmp/phasm-marketing/gaps/"), "<gaps>/"),
    (re.compile(r"/Volumes/[^\"\s]*"), "<local path>"),
    (re.compile(r"/Users/[^/\"\s]+/"), "<home>/"),
    (re.compile(r"\s*of claims VI-[A-Z]+-\d+"), ""),
    (re.compile(r"\b(?:VI|VII|AB)-[A-Z0-9]+-\d+\b"), "(paper)"),
]


def strings_of(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from strings_of(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings_of(v)
    elif isinstance(x, str):
        yield x


def numbers_of(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from numbers_of(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from numbers_of(v, path + (i,))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield path, x


def copy_raw(short: str, dst: Path, report: list) -> None:
    src = ps.resolve(short)
    txt = src.read_text()
    new = txt
    for rx, rep in PATH_SUBS:
        new = rx.sub(rep, new)
    if new != txt:
        a, b = json.loads(txt), json.loads(new)
        if list(numbers_of(a)) != list(numbers_of(b)):
            raise SystemExit(f"path normalisation changed numbers in {short}")
        changed = sorted({s_ for s_ in strings_of(a)} - {s_ for s_ in strings_of(b)})
        report.append((bundle_path(short), len(changed), changed[:3]))
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(new)


def export_results(out: Path, notes: dict) -> dict:
    used = sorted(LOADED)
    rows, raw_report, counts = [], [], {}
    for short in used:
        if not short.endswith(".json") or short.startswith(("srnet-split/", "m0/")):
            continue
        dst = out / bundle_path(short)
        copy_raw(short, dst, raw_report)
        d = json.loads(ps.resolve(short).read_text())
        fr = flatten_detector(short, d) if isinstance(d, dict) and any(m in d for m in ("ens", "xgb", "fld", "mlp")) \
            else flatten_generic(short, d)
        counts[bundle_path(short)] = len(fr)
        rows += fr
    for r in rows:
        for k in ("in_paper", "beyond_policy"):
            if r.get(k) in ("", None):
                r[k] = False
    n = write_csv(out / "results" / "all_results.csv", ALL_HEADER, rows)
    notes["raw_paths"] = raw_report
    notes["all_results_rows"] = n
    notes["raw_files"] = len(counts)
    # non-JSON inputs the paper reads
    cap = ps.resolve("campaign/f8/capacity.tsv")
    with open(cap) as fh:
        rd = list(csv.DictReader(fh, delimiter="\t"))
    ren = {"photo": "photo", "kind": "cover", "mp": "megapixels", "width": "width", "height": "height", "nzac": "nzac",
           "ghostComfort": "comfort_bytes", "ghostCaution": "caution_bytes", "ghostMax": "max_bytes",
           "ghostDeepCover": "max_bytes_exact_side_information", "ghostDeepCoverBands": "bands_from_exact_side_information"}
    kind = {"native": "the JPEG as the camera wrote it", "jpeg": "resized, written by the cover writer (JPEG input)",
            "png": "resized pixels as precover (exact side information)"}
    capr = []
    for r in rd:
        x = {ren[k]: v for k, v in r.items()}
        x["cover"] = kind[x["cover"]]
        capr.append(x)
    notes["capacity_rows"] = write_csv(out / "results" / "large_photo_capacity.csv", list(ren.values()), capr)
    gr = []
    lab = {"boss-pgm": "BOSSbase raw pixels (PGM)", "dec75": "BOSSbase QF 75 decoded at the same size",
           "dec95": "BOSSbase QF 95 decoded at the same size", "og75-40_pgm": "QF 75 decode shifted (4, 0)",
           "og75-33_pgm": "QF 75 decode shifted (3, 3)", "og75-44_pgm": "QF 75 decode shifted (4, 4)",
           "og95-33_pgm": "QF 95 decode shifted (3, 3)", "rs95_pgm": "QF 95 decode resampled"}
    for name in lab:
        fired, of = ps.guard_count(name, "export")
        gr.append(dict(input=name, description=lab[name], test_fired=fired, images=of))
    write_csv(out / "results" / "decoded_jpeg_test_counts.csv", ["input", "description", "test_fired", "images"], gr)
    return counts


# =============================================================================================
# E. Per-image scores
# =============================================================================================
FEAT_SCORE_HEADER = ["image", "detector", "model", "arm", "arm_code", "payload_bpnzac", "shadow_size", "fold", "seed",
                     "score_cover", "score_stego"]
CNN_SCORE_HEADER = ["image", "detector", "run", "arm", "arm_code", "comparison_arm_code", "payload_bpnzac", "shadow_size",
                    "qf", "seed", "score_kind", "score_cover", "score_stego"]


def score_dir(short: str) -> Path:
    stem = Path(short).stem
    if short.startswith("dr/"):
        return M0 / "scores" / "dsub_rule" / stem
    if short.startswith("rj/dsub_check/"):
        return M0 / "scores" / "dsub_check" / stem
    return M0 / "scores" / stem


def export_feature_scores(out: Path, notes: dict) -> None:
    import numpy as np
    files = []
    for short in sorted(LOADED):
        if not (short.startswith(("rj/", "dr/")) and short.endswith(".json")):
            continue
        d = json.loads(ps.resolve(short).read_text())
        if not (isinstance(d, dict) and any(m in d for m in ("ens", "xgb", "fld", "mlp"))):
            continue
        sd = score_dir(short)
        npz = sorted(sd.glob("*.npz")) if sd.is_dir() else []
        if not npz:
            notes.setdefault("no_scores", []).append(short)
            continue
        meta = file_meta(short)
        if "ALASKA" in meta["dataset"]:
            # ALASKA material is CC BY-NC-ND 4.0: no per-image material built on it, aggregates only
            notes.setdefault("alaska_scores_withheld", []).append(short)
            continue
        name = ("dsub_rule__" if short.startswith("dr/") else "dsub_check__" if "dsub_check" in short else "") + Path(short).stem
        dst = out / "scores" / "feature_detectors" / f"{name}.csv.gz"

        def gen():
            for f in npz:
                model, arm = f.stem.split("_", 1)
                z = np.load(f, allow_pickle=False)
                det = meta["detector"]
                n = len(z["names"])
                cols = (z["names"].tolist(), [det] * n, [MODEL.get(model, model)] * n, [ARM.get(arm, arm)] * n, [arm] * n,
                        [rate(meta["payload_code"])] * n, [meta["shadow_size"]] * n, z["fold"].tolist(),
                        z["seed"].tolist(), z["s_cover"].tolist(), z["s_stego"].tolist())
                yield from zip(*cols)
        n = write_csv(dst, FEAT_SCORE_HEADER, gen(), gz=True)
        files.append((f"scores/feature_detectors/{name}.csv.gz", n, bundle_path(short)))
    notes["feature_scores"] = files


CNN_GROUPS = {
    "srnet/srnet_stats.json": "srnet_one_message",
    "srnet/srnet_m2_stats.json": "srnet_side_information",
    "srnet/srnet_m3_stats.json": "srnet_shadows_outsider",
    "srnet/srnet_m3m4_tail_stats.json": "srnet_shadows_seeds_and_count",
    "srnet/srnet_m7_stats.json": "srnet_ablations",
    "srnet/srnet_randomkey_check.json": "srnet_random_key",
    "jin/jin_stats.json": "jin_srnet",
}


def cnn_run_dir(job: str) -> Path | None:
    if job.startswith("qf95/"):
        p = CAMP / "jin-qf95" / "runs" / job[5:]
        return p if p.is_dir() else None
    for base in (CAMP / "srnet" / "runs", SRNET_RUN / "scores", CAMP / "jin" / "runs"):
        if (base / job).is_dir():
            return base / job
    return None


def export_cnn_scores(out: Path, notes: dict) -> None:
    files = []
    for short, group in CNN_GROUPS.items():
        if short not in LOADED:
            continue
        d = json.loads(ps.resolve(short).read_text())
        jobs = []
        for job, r in d.get("runs", {}).items():
            j = r.get("model_run", job) if isinstance(r, dict) else job
            if short.endswith("srnet_randomkey_check.json"):
                j = {"fixed": "phasm-p2000-s42", "rk": "phasm-rk-p2000-s42"}.get(job)
                if j is None:
                    continue
            jobs.append(j)
        is_jin = short.startswith("jin/")
        rows = []
        for job in sorted(set(jobs)):
            rd = cnn_run_dir(job)
            if rd is None:
                notes.setdefault("cnn_missing", []).append(job)
                continue
            if is_jin and not str(rd).startswith(str(CAMP / "jin")):
                rd = (CAMP / "jin-qf95" / "runs" / job[5:]) if job.startswith("qf95/") else CAMP / "jin" / "runs" / job
            src = rd / "test_logits.json"
            kind = "logit difference z1 - z0 (stego minus cover logit)"
            if not src.exists():
                src, kind = rd / "test_scores.json", "softmax P(stego)"
            jf = job_fields(job)
            for name, sc, ss in json.loads(src.read_text()):
                rows.append(dict(image=name, detector="JIN-SRNet" if is_jin else "SRNet", run=job, arm=jf.get("arm", ""),
                                 arm_code=jf.get("arm_code", ""), comparison_arm_code=jf.get("comparison_arm_code", ""),
                                 payload_bpnzac=jf.get("payload_bpnzac", ""), shadow_size=jf.get("shadow_size", ""),
                                 qf=jf.get("qf", 75), seed=jf.get("seed", ""), score_kind=kind,
                                 score_cover=float(sc), score_stego=float(ss)))
        n = write_csv(out / "scores" / "cnn" / f"{group}.csv.gz", CNN_SCORE_HEADER, rows, gz=True)
        files.append((f"scores/cnn/{group}.csv.gz", n, len(set(jobs))))
    # large photos: JIN-SRNet per 512x512 luminance tile, three folds by photo, both arms
    import numpy as np
    rows = []
    base = CAMP / "m6" / "scores"
    for arm in ("A", "B"):
        for k in (0, 1, 2):
            dd = base / f"{arm}-f{k}"
            cov = np.load(dd / "cover.npz", allow_pickle=False)
            ckey = {(n, int(r), int(c)): float(z) for n, r, c, z in zip(cov["names"].tolist(), cov["r"].tolist(),
                                                                         cov["c"].tolist(), cov["z"].tolist())}
            for band in ("comfort", "caution", "p0250", "p0500", "p1000", "max"):
                z = np.load(dd / f"{band}.npz", allow_pickle=False)
                for n, r, c, v in zip(z["names"].tolist(), z["r"].tolist(), z["c"].tolist(), z["z"].tolist()):
                    rows.append(dict(photo=n, arm=arm, fold=k, band=band, tile_row=int(r), tile_col=int(c),
                                     score_cover=ckey.get((n, int(r), int(c))), score_stego=float(v)))
    n = write_csv(out / "scores" / "cnn" / "jin_srnet_large_photos.csv.gz",
                  ["photo", "arm", "fold", "band", "tile_row", "tile_col", "score_cover", "score_stego"], rows, gz=True)
    files.append(("scores/cnn/jin_srnet_large_photos.csv.gz", n, 6))
    notes["cnn_scores"] = files


# =============================================================================================
# F. Coder efficiency
# =============================================================================================
def export_coder(out: Path, notes: dict) -> None:
    rows = []
    for arm, codes in (("phasm", ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]),
                       ("nomix", ["p2000"]), ("nopair", ["p2000"]), ("rclamp", ["p2000"]), ("round", ["p2000"])):
        for c in codes:
            f = CAMP / "sets" / "boss75-10k" / arm / f"stats_{c}.tsv"
            if not f.exists():
                notes.setdefault("coder_missing", []).append(str(f.relative_to(CAMP)))
                continue
            with open(f) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    rows.append(dict(arm=ARM[arm], arm_code=arm, payload_code=c, image=r["name"], nzac=int(r["nzac"]),
                                     payload_bpnzac=float(r["p"]), target_frame_bits=int(r["target_m"]),
                                     frame_bits=int(r["m"]), message_chars=int(r["msg_len"]),
                                     changes=int(r["changes"]), changes_layer2=int(r["changes2"]),
                                     distortion=float(r["distortion"]), bound=float(r["bound"]),
                                     code_width_layer1=int(r["w1"]), code_width_layer2=int(r["w2"]), lanes=int(r["lanes"])))
    h = ["arm", "arm_code", "payload_code", "image", "nzac", "payload_bpnzac", "target_frame_bits", "frame_bits",
         "message_chars", "changes", "changes_layer2", "distortion", "bound", "code_width_layer1", "code_width_layer2", "lanes"]
    n1 = write_csv(out / "coder" / "encoder_stats_per_image.csv.gz", h, rows, gz=True)
    rows = []
    for c in ("p0500", "p1000", "p2000"):
        with open(CAMP / "sets" / "boss75-10k" / "juni-dmatch" / f"dmatch_{c}.tsv") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                rows.append(dict(payload_code=c, payload_bpnzac=rate(c), image=r["name"], nzac=int(r["nzac"]),
                                 frame_bits=int(r["m"]), ratio=float(r["ratio"]), d_opt=float(r["d_opt"]),
                                 d_target=float(r["d_target"]), d_got=float(r["d_got"]), alpha_eq=float(r["alpha_eq"])))
    n2 = write_csv(out / "coder" / "distortion_matched_per_image.csv.gz",
                   ["payload_code", "payload_bpnzac", "image", "nzac", "frame_bits", "ratio", "d_opt", "d_target", "d_got",
                    "alpha_eq"], rows, gz=True)
    ce = json.loads((M0 / "results" / "coder_eff_10k.json").read_text())
    rows = []
    for grp, arms in (("release", {"phasm": ce["release"]}), ("arms_p2000_10k", ce["arms_p2000_10k"])):
        for arm, blk in arms.items():
            items = blk.items() if grp == "release" else [("p2000", blk)]
            for c, v in items:
                rows.append(dict(arm=ARM.get(arm, arm), arm_code=arm, payload_code=c, n=v.get("n"),
                                 rate_median=v.get("rate_median"),
                                 d_over_bound_median=v.get("d_over_bound_median"),
                                 d_over_bound_median_ci_low=(v.get("d_over_bound_median_ci95") or [None, None])[0],
                                 d_over_bound_median_ci_high=(v.get("d_over_bound_median_ci95") or [None, None])[1],
                                 d_over_bound_q25=(v.get("d_over_bound_iqr") or [None, None])[0],
                                 d_over_bound_q75=(v.get("d_over_bound_iqr") or [None, None])[1],
                                 d_over_bound_p5=(v.get("d_over_bound_p5_p95") or [None, None])[0],
                                 d_over_bound_p95=(v.get("d_over_bound_p5_p95") or [None, None])[1],
                                 d_over_bound_mean=v.get("d_over_bound_mean"),
                                 d_over_bound_ratio_of_sums=v.get("d_over_bound_ratio_of_sums"),
                                 changes_per_bit_median=v.get("changes_per_bit_median"),
                                 layer2_share_median=v.get("layer2_share_median")))
    h = list(rows[0].keys())
    n3 = write_csv(out / "coder" / "coder_efficiency_summary.csv", h, rows)
    hs = json.loads((M0 / "results" / "m7_hsweep.json").read_text())
    rows = []
    for c, blk in hs["by_payload"].items():
        for hk, v in blk.items():
            if not hk.startswith("h"):
                continue
            r = dict(payload_code=c, h=int(hk[1:]), n=blk["n"])
            for k_, x in v.items():
                if k_ == "wall_s_median_sanity":
                    continue
                if isinstance(x, list):
                    r[k_ + "_ci_low"], r[k_ + "_ci_high"] = x
                else:
                    r[k_] = x
            rows.append(r)
    h = list(dict.fromkeys(k for r in rows for k in r))
    n4 = write_csv(out / "coder" / "constraint_height_summary.csv", h, rows)
    rows = []
    with open(GAPS / "hsweep" / "run" / "per_image.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(dict(h=int(r["h"]), payload_code=r["code"], image=r["name"], nzac=int(r["nzac"]),
                             target_frame_bits=int(r["target_m"]), frame_bits=int(r["m"]), message_chars=int(r["msg_len"]),
                             changes=int(r["changes"]), changes_layer2=int(r["changes2"]), distortion=float(r["distortion"]),
                             bound=float(r["bound"]), code_width_layer1=int(r["w1"]), code_width_layer2=int(r["w2"]),
                             lanes=int(r["lanes"]), idle_positions_layer1=int(r["idle1"]),
                             idle_positions_layer2=int(r["idle2"]), stego_sha256=r["sha256"]))
    n5 = write_csv(out / "coder" / "constraint_height_per_image.csv.gz", list(rows[0].keys()), rows, gz=True)
    # shadow-message sets (outsider and count tests): the generator's per-image statistics
    rows, summ = [], []
    for setdir, exp in (("boss75-10k-m3", "shadow messages, outsider (same total payload)"),
                        ("boss75-10k-m4", "shadow messages, count test (primary 0.10)")):
        for f in sorted((CAMP / "sets" / setdir).glob("stats_sh*_*.tsv")):
            arm, code = re.fullmatch(r"stats_(sh\d)_(.+)\.tsv", f.name).groups()
            n_, over = 0, 0
            with open(f) as fh:
                for r in csv.DictReader(fh, delimiter="\t"):
                    ok = int(r["app_max_ok"])
                    n_ += 1
                    over += 1 - ok
                    rows.append(dict(experiment=exp, arm=ARM[arm], arm_code=arm, set_code=code, image=r["name"],
                                     nzac=int(r["nzac"]), payload_bpnzac=float(r["p"]), target_frame_bits=int(r["target_m"]),
                                     frame_bits=int(r["m"]), primary_frame_bits=int(r["m_primary"]), layers=int(r["k"]),
                                     shadow_frame_bits=r["shadow_m"].replace(",", ";"),
                                     shadow_payload_bytes=r["shadow_P"].replace(",", ";"), message_chars=int(r["msg_len"]),
                                     shadow_message_chars=r["shadow_msg_len"].replace(",", ";"),
                                     changes_primary=int(r["changes"]), changes_primary_layer2=int(r["changes2"]),
                                     changes_shadows=int(r["shadow_changes"]), distortion_primary=float(r["distortion"]),
                                     bound_primary=float(r["bound"]), code_width_layer1=int(r["w1"]),
                                     code_width_layer2=int(r["w2"]), lanes=int(r["lanes"]), within_maximum=ok))
            summ.append(dict(experiment=exp, arm=ARM[arm], arm_code=arm, set_code=code, covers=n_,
                             covers_over_maximum=over, share_over_maximum=over / n_ if n_ else None))
    n6 = write_csv(out / "coder" / "shadow_encoder_stats_per_image.csv.gz", list(rows[0].keys()), rows, gz=True)
    write_csv(out / "results" / "shadow_sets_over_maximum.csv", list(summ[0].keys()), summ)
    notes["coder"] = dict(encoder_stats=n1, dmatch=n2, summary=n3, hsweep_summary=n4, hsweep_per_image=n5, shadow_stats=n6)


# =============================================================================================
# G. Manifests
# =============================================================================================
def read_sha_list(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        if line.strip():
            h, name = line.split("  ", 1)
            out[name] = h
    return out


def dir_digest(d: Path) -> tuple[int, int, str]:
    """The content digest of manifest.py: sha256 over '<name>  <sha256>\n' lines, sorted by name."""
    files = sorted((e for e in os.scandir(d) if e.is_file() and e.name not in ("DONE", ".DS_Store")
                    and not e.name.endswith(".log")), key=lambda e: e.name)
    lines = [f"{e.name}  {sha256_file(Path(e.path))}\n" for e in files]
    return len(files), sum(e.stat().st_size for e in files), hashlib.sha256("".join(lines).encode()).hexdigest()


def export_manifests(out: Path, work: Path, notes: dict) -> None:
    man = M0 / "manifests"
    mo = out / "manifests"
    q75 = read_sha_list(man / "inputs_files_jpeg_qf75.sha256")
    q95 = read_sha_list(man / "inputs_files_jpeg_qf95.sha256")
    pgm = read_sha_list(man / "inputs_files_m2_boss-pgm.sha256")
    names = sorted({n.rsplit(".", 1)[0] for n in q75}, key=lambda s_: int(s_))
    rows = [dict(image=n, file_qf75=f"{n}.jpg", sha256_qf75=q75.get(f"{n}.jpg"), file_qf95=f"{n}.jpg",
                 sha256_qf95=q95.get(f"{n}.jpg"), file_raw=f"{n}.pgm", sha256_raw=pgm.get(f"{n}.pgm")) for n in names]
    notes["boss_rows"] = write_csv(mo / "covers_bossbase.csv", list(rows[0].keys()), rows)
    # ALASKA-2: the 484 gray QF 75 covers used and the source files they came from (hashes only)
    ad = EVAL / "data" / "alaska2"
    rows = []
    for f in sorted((ad / "jpeg_qf75").glob("*.jpg")):
        src = ad / "cover" / f.name
        rows.append(dict(file=f.name, sha256_used=sha256_file(f), source_file=f"Cover/{f.name}",
                         sha256_source=sha256_file(src) if src.exists() else ""))
    notes["alaska_rows"] = write_csv(mo / "covers_alaska2.csv", ["file", "sha256_used", "source_file", "sha256_source"], rows)
    # directory digests of the inputs
    rows = []
    with open(man / "inputs.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(dict(input=r["name"], files=int(r["files"]), bytes=int(r["bytes"]), digest=r["digest"]))
    for nm, d in (("alaska2/jpeg_qf75 (used)", ad / "jpeg_qf75"), ("alaska2/cover (source)", ad / "cover")):
        n, b, dg = dir_digest(d)
        rows.append(dict(input=nm, files=n, bytes=b, digest=dg))
    with open(man / "photos.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(dict(input="photos/" + r["name"] + " (.jpg files only)", files=int(r["files"]),
                             bytes=int(r["bytes"]), digest=r["digest"]))
    write_csv(mo / "input_digests.csv", ["input", "files", "bytes", "digest"], rows)
    # stego and cover set digests
    rows = []
    with open(man / "sets.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            rows.append(dict(set=r["set"], files=int(r["files"]), bytes=int(r["bytes"]), digest=r["digest"],
                             recorded="campaign manifest"))
    extra = work / "sets_extra.tsv"
    if extra.exists():
        with open(extra) as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                rows.append(dict(set=r["set"], files=int(r["files"]), bytes=int(r["bytes"]), digest=r["digest"],
                                 recorded="computed for this bundle"))
    else:
        notes.setdefault("warnings", []).append("work/sets_extra.tsv missing: later sets have no digest")
    rows.sort(key=lambda r: r["set"])
    notes["set_rows"] = write_csv(mo / "stego_set_digests.csv", ["set", "files", "bytes", "digest", "recorded"], rows)
    # excluded covers (cannot carry the payload's smallest frame)
    rows = []
    for setdir in ("boss75-10k/phasm", "boss95-10k/phasm", "alaska75/phasm"):
        for f in sorted((CAMP / "sets" / setdir).glob("excluded_*.txt")):
            code = f.stem.split("_", 1)[1]
            for line in f.read_text().split():
                rows.append(dict(cover_set=setdir.split("/")[0], payload_code=code, image=line))
    write_csv(mo / "excluded_covers.csv", ["cover_set", "payload_code", "image"], rows)
    # photos as Commons references
    for js, sha, dst in (("photos_commons-phones.json", "photos_files_commons-phones.sha256", "large_photos.csv"),
                         ("photos_wikimedia-8mp.json", "photos_files_wikimedia-8mp.sha256", "secondary_photos.csv")):
        hs = read_sha_list(man / sha)
        rows = []
        for x in json.loads((man / js).read_text()):
            rows.append(dict(file=x["file"], pageid=x["pageid"], title=x.get("title", ""), page_url=x.get("page", ""),
                             file_url=re.sub(r"\?utm_[^ ]*$", "", x.get("url", "")), license=x.get("license", ""),
                             artist=x.get("artist", ""), user=x.get("user", ""), category=x.get("category", ""),
                             width=x.get("width"), height=x.get("height"), bytes=x.get("bytes"), sha1=x.get("sha1"),
                             sha256=hs.get(x["file"], ""), make=x.get("make", ""), model=x.get("model", ""),
                             jpeg_quality=x.get("qf", ""), quality_tables_exact_ijg=x.get("qf_exact_ijg", ""),
                             chroma_sampling=x.get("sampling", ""), progressive=x.get("progressive", ""),
                             mpf=x.get("mpf", ""), hdr_gain_map=x.get("hdr_gainmap", ""),
                             motion_photo=x.get("motion_photo", "")))
        rows.sort(key=lambda r: r["file"])
        h = list(rows[0].keys())
        if dst == "secondary_photos.csv":
            h = [k for k in h if k not in ("user", "jpeg_quality", "quality_tables_exact_ijg", "chroma_sampling",
                                           "progressive", "mpf", "hdr_gain_map", "motion_photo")]
        notes[dst] = write_csv(mo / dst, h, rows)
    lp = json.loads((man / "photos_commons-phones.json").read_text())
    mp = [x["width"] * x["height"] / 1e6 for x in lp]
    notes["large_n"] = len(lp)
    notes["large_mp"] = f"{min(mp):.1f}\u2013{max(mp):.1f}"
    # SRNet / JIN split
    sp = json.loads((SRNET_RUN / "split" / "boss10k_srnet_split.json").read_text())
    rows = [dict(image=n, part=part) for part in ("train", "val", "test", "spare") for n in sp[part]]
    write_csv(mo / "srnet_split.csv", ["image", "part"], rows)
    with open(man / "srnet_runs.tsv") as fh:
        rows = [dict(run=r["run"], sha256_best_checkpoint=r["best.pt"], sha256_test_scores=r["test_scores.json"],
                     sha256_test_logits=r["test_logits.json"]) for r in csv.DictReader(fh, delimiter="\t")]
    write_csv(mo / "cnn_run_files.csv", list(rows[0].keys()), rows)
    # tools and versions (no local paths)
    tool_names = [
        (r"/p1/target/release/phasm$", "phasm CLI 0.6.0, the release under test (phasmcore tag v0.6.0, commit e200bcf99428d0e0e61bc1adb0b6da5452c076c0; rustc 1.99.1)"),
        (r"/abl/target/release/phasm$", "phasm CLI, ablation build (v0.6.0 plus evaluation-only switches; output identical to the release without them)"),
        (r"/abl2/target/release/phasm$", "phasm CLI, side-information evaluation build (ablation build plus the decoded-JPEG test switch)"),
        (r"/abl2/target/release/examples/guard_count$", "guard_count example (counts the decoded-JPEG test's verdicts)"),
        (r"/frame_size/target/release/frame_size$", "frame_size helper (frame length of a message, linked to the v0.6.0 core)"),
        (r"/writer-target/release/examples/[^/]+$", "cover writer example of the v0.6.0 tree (writes the cover JPEG from raw pixels)"),
        (r"/abl3/target/release/phasm$", "phasm CLI, side-channel evaluation build (switch for the dummy-block mask)"),
        (r"/abl5/target/release/phasm$", "phasm CLI, constraint-height evaluation build (h sweep)"),
        (r"/m6/target/release/phasm$", "phasm CLI 0.10.0, the release that wrote the large-photo stego sets"),
        (r"/m6/target-knob/release/phasm$", "phasm CLI, large-photo cover build (writes the cover and its payload limits)"),
        (r"/ref/jin/.*/([^/]+\.pt)$", "JIN-SRNet starting weights of its authors (not redistributed): {0}"),
    ]
    rows = []
    with open(man / "tools.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            nm = None
            for rx, lab in tool_names:
                m_ = re.search(rx, r["path"])
                if m_:
                    nm = lab.format(*m_.groups())
                    break
            if nm is None and "/ref/dde/" in r["path"]:
                nm = "DDE Lab reference code (not redistributed): " + r["path"].split("/ref/dde/", 1)[1]
            if nm is None:  # never a local path
                nm = "campaign file (not redistributed): " + re.sub(r"^.*/campaign/", "", r["path"]).lstrip("/")
                nm = re.sub(r"^/(Volumes|Users)/[^ ]*/", "", nm)
            rows.append(dict(item=nm, sha256=r["sha256"]))
    write_csv(mo / "tools.csv", ["item", "sha256"], rows)
    rows = []
    for line in (man / "pip-freeze.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("-e ") or "file://" in line:
            continue
        nm, _, ver = line.partition("==")
        rows.append(dict(package=nm, version=ver))
    write_csv(mo / "python_packages.csv", ["package", "version"], rows)
    sysx = (man / "system.txt").read_text()

    def grab(rx):
        m_ = re.search(rx, sysx, re.M)
        return m_.group(1).strip() if m_ else ""
    rows = [dict(item="operating system", value=f"macOS {grab(r'ProductVersion:\s*(.+)$')} ({grab(r'BuildVersion:\s*(.+)$')})"),
            dict(item="machine", value="Apple M3 Max, 16 cores, 48 GB"),
            dict(item="python", value=grab(r"^python: Python (.+)$")),
            dict(item="torch", value=grab(r"^torch (\S+)") + " (Apple MPS backend)"),
            dict(item="Pillow libjpeg-turbo", value=grab(r"^PIL libjpeg_turbo (.+)$")),
            dict(item="rustc", value=grab(r"^rustc[^:]*: (\S+ \([^)]*\))")),
            dict(item="SRNet model code", value="https://github.com/albblgb/Deep-Steganalysis commit "
                 + grab(r"Deep-Steganalysis\.git (\w+)")),
            dict(item="J-UNIWARD and UERD simulators", value="conseal " + next((r_["version"] for r_ in
                 [dict(version=l.partition("==")[2]) for l in (man / "pip-freeze.txt").read_text().splitlines()
                  if l.startswith("conseal==")]), ""))]
    write_csv(mo / "system.csv", ["item", "value"], rows)


# =============================================================================================
# H. README, CITATION.cff, LICENSE.txt, SHA256SUMS
# =============================================================================================
def human(n: int) -> str:
    for u in ("B", "kB", "MB", "GB"):
        if n < 1000 or u == "GB":
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1000
    return str(n)


def tree(out: Path) -> str:
    lines = []
    files = sorted(p for p in out.rglob("*") if p.is_file() and not p.name.startswith("."))
    groups = defaultdict(list)
    for f in files:
        rel = f.relative_to(out)
        groups[rel.parts[0] if len(rel.parts) > 1 else ""].append(f)
    for g in sorted(groups):
        fs = groups[g]
        if g:
            tot = sum(f.stat().st_size for f in fs)
            lines.append(f"{g}/  ({len(fs)} files, {human(tot)})")
        many = len(fs) > 14
        shown = fs if not many else [f for f in fs if f.parent == out / g][:14]
        for f in shown:
            rel = f.relative_to(out)
            rc = ROWS.get(str(f))
            lines.append(f"  {rel}  {human(f.stat().st_size)}" + (f", {rc:,} rows" if rc is not None else ""))
        if many:
            sub = defaultdict(list)
            for f in fs:
                sub[f.parent.relative_to(out)].append(f)
            for d, ff in sorted(sub.items()):
                if d == Path(g) and len(ff) <= 14:
                    continue
                rc = sum(ROWS.get(str(x), 0) for x in ff)
                lines.append(f"  {d}/  {len(ff)} files, {human(sum(x.stat().st_size for x in ff))}"
                             + (f", {rc:,} rows" if rc else ""))
    return "\n".join(lines)


def write_readme(out: Path, notes: dict) -> None:
    n_fig = len(FIGURES)
    tl = "\n".join(f"| `tables/{v[1]}.csv` | `{v[0]}` | {'printed' if v[3] else 'generated with the paper tables, not printed'} |"
                   for k, v in sorted(TABLES.items(), key=lambda kv: kv[1][1]))
    fl = "\n".join(f"| `tables/{v[0]}.csv` | `{k}` |" for k, v in FIGURES.items())
    arms = "\n".join(f"| `{k}` | {v} |" for k, v in ARM.items() if k != "release")
    readme = f"""# Evaluation data: {TITLE}

This dataset holds the evaluation data of the paper "{TITLE}". The paper evaluates Phasm, an
adaptive JPEG steganography system, against feature-based steganalysis (DCTR, GFR, DCTR+GFR and
SCA-GFR with the FLD ensemble; a first-order histogram and low-order features with gradient-boosted
trees) and against CNNs (SRNet and JIN-SRNet). The covers are BOSSbase 1.01, ALASKA-2 and the
"large photos": {notes.get('large_n', 600)} photographs taken with smartphone cameras, from Wikimedia
Commons, {notes.get('large_mp', '8.3-49.9')} MP. In this dataset the large photos are also called camera photos or
camera JPEGs; "the JPEG as the camera wrote it" is the photo's own file.

Everything here is text: CSV files (gzip for the large ones), the original result files (JSON),
and manifests. There are no images, no stego files, no features, no model weights and no programs.
The covers are listed by file name and SHA-256 only.

What you can do with it:
- check every number of the paper's tables, figures and text against the measured value;
- recompute any statistic from the per-image detector scores;
- regenerate the stego sets from the public source code and check them against the set digests.

## Contents

```
{tree(out)}
```

## Conventions

**Payload.** The payload p is given in bpnzAC: frame bits per non-zero AC coefficient of the cover's
luminance. The frame is the encrypted message plus 50 bytes of overhead (length, salt, nonce,
authentication tag, checksum). So p counts the bits that are embedded, not the message bits. Each
stego image carries round(p x nzAC / 8) frame bytes, within half a byte. A cover too smooth to carry
the smallest frame at a payload is left out at that payload for every method
(`manifests/excluded_covers.csv`). `payload_code` writes p as `p` plus four digits (p2000 = 0.20);
`empty` is the empty message, the smallest frame.

**Payload limits.** The scheme computes three payload limits from the cover's number of non-zero
AC coefficients (nzAC): the maximum, caution and comfort; comfort is the smallest, intended for
low-risk use. The maximum is nzAC/5 frame bits (p = 0.20) for plain embedding and nzAC/4
(p = 0.25) with exact side information; the large-photo experiments use these limits per photo
(rows named `comfort`, `caution`, `max`). Cells above the maximum of the method under test are
measured and reported, with `beyond_policy` = true (a dagger in the paper). They are never used in
the paper's claims. In the count tests a cell is beyond policy when the shadows exceed the maximum on every
cover (two shadows of 0.10, three of 0.05).

**Detection metrics.**
- AUC: area under the ROC curve; 0.5 is chance.
- P_E: the minimum over thresholds of (false-alarm rate + missed-detection rate) / 2, on the test
  data. It is biased low when the test set is small. The row "P_E null floor" gives the value a
  blind detector reaches on the same folds.
- P_E_rule: the error of the detector's own fixed decision rule (FLD at 0, trees at 0.5, CNN logit
  at 0).
- TPR at FPR 1e-2 (1e-3): the detection rate at that false-alarm rate.

**Differences.** dAUC (ΔAUC in the paper) = Phasm minus the comparison method. Positive means
Phasm is easier to detect. The stored result files keep the opposite sign for these pairs; the CSV
files reverse it and say so in `source_key` ("sign reversed"). Where both sides are Phasm (a design
variant, a condition, shadow messages), the column `difference` names the two sides, for example
"Phasm, primary + one shadow - Phasm, primary alone".

**Intervals.**
- Feature detectors: 5 folds x 3 seeds (2026, 12345, 99), every arm on the same images and folds.
  Absolute values carry a 95 % image bootstrap (1,000 resamples; one resample of the image set per
  replicate, applied to all folds and seeds). Paired differences carry the Nadeau-Bengio corrected
  standard error over the 15 fold-level differences and a 95 % interval mean +- t x se with
  t = {ps.NB_Q95!r} (Student t, 0.975, 14 degrees of freedom). The bootstrap interval of the same
  difference is given as `alt_ci_low` / `alt_ci_high`; the paper uses the Nadeau-Bengio interval.
- CNNs: one model per training seed. Intervals are 95 % image bootstraps over the test images
  (1,000 resamples). Where three seeds exist, the paper prints mean +- sd over the seeds.
- `d_sub`: the random-subspace size of the FLD ensemble. Runs whose result file has
  `ens_dsub_rule` = `ref` (all files under `results/raw/m0/dsub_rule/` and some others) use one
  d_sub for all arms, searched on the reference arm; the other runs searched it per arm. The
  `d_sub` column of `all_results.csv` gives the value used for each arm.

**Methods (arms).**

| code | name used here and in the paper |
|---|---|
{arms}

J-UNIWARD and UERD are simulated at Phasm's per-image frame size (conseal). "Published J-UNIWARD"
is the reference cost on rounded pixels; "J-UNIWARD with Phasm's costs" uses Phasm's unrounded
costs; "J-UNIWARD at Phasm's distortion" is simulated at the distortion Phasm's coder reached on
the same image (it separates the coder's loss from the costs). The comparison methods change DC
coefficients; Phasm does not.

## Files and columns

### tables/

One CSV per table and per figure of the paper, plus `text_numbers.csv`. They hold the values the
paper prints, at full precision, read through the same code that writes the paper's tables.

| file | paper label | status |
|---|---|---|
{tl}

| file | paper label |
|---|---|
{fl}

Table files (`table_*.csv`, `extra_*.csv`), one row per printed number group:
- `table`: the paper's label (`tab:...`). `generated_file`: the generated table file.
- `part`: `body` (a table cell) or `note` (a number in the table notes).
- `row`: the row label(s), joined by ` | ` (section title first where the table has sections).
- `column`: the column header(s), joined by ` | `. For notes: the words before the number.
- `item`: the position when a cell prints more than one group (for example a range "a-b").
- `printed`: the text the paper prints (LaTeX removed).
- `value`, `ci_low`, `ci_high`: the full-precision value and interval bounds behind it.
- `interval`: the interval method. `sd`: the standard deviation where the paper prints mean +- sd.
- `printed_as`: `number`, `percent (value is a fraction)`, `count`, `mean ± sd` or `p-value`.
- `beyond_policy`: the cell carries the paper's beyond-policy dagger.
- `source_files`: the bundle files the value was read from.

Figure files (`figure_*.csv`), one row per plotted point:
- `figure`, `panel`, `series`: the paper's label, the panel and the line.
- `x_label`, `x`: what the x axis shows and the point's position.
- `y`: the plotted value. `error_low`, `error_high`: the error bar or band where drawn, with
  `error` naming it (seed sd, bootstrap interval, interquartile range).
- `beyond_policy`, `source_files`: as above.

`text_numbers.csv`, one row per number the text quotes from a result file:
- `macro`: the name of the LaTeX macro the paper's text uses for the number.
- `section`: the part of the paper's evaluation it belongs to.
- `printed`, `value`, `ci_low`, `ci_high`, `interval`, `sd`, `printed_as`, `item`: as above.
- `source`: how the number is computed, with the file and the key path (for example
  `results/raw/m0/coder_eff_10k.json:release.p2000.d_over_bound_median`). Derived numbers (a
  difference, a ratio, a minimum over cells) state the formula.
- `source_files`: the files read.

### results/

`all_results.csv`: one row per measured cell of every result file the paper's scripts read,
printed or not ({notes['all_results_rows']:,} rows from {notes['raw_files']} files). Columns:
- `experiment`, `dataset`, `qf`: what was measured, on which covers, at which JPEG quality.
- `detector`, `model`: the features (or network) and the classifier.
- `arm`, `arm_code`: the method under test (table above).
- `comparison_arm`, `comparison_arm_code`, `difference`: for differences, the other side and the
  direction ("A - B").
- `payload_bpnzac`, `payload_code`, `shadow_size`, `seed`: the setting. `shadow_size` is the size of
  each shadow message in the count tests (the primary carries 0.10).
- `metric`: AUC, P_E, P_E_rule, TPR at FPR 1e-2, dAUC, dP_E, dP_E_rule, dTPR at FPR 1e-2, or, for
  result files with another layout, the stored key (for example `d_over_bound_median`).
- `estimate`, `ci_low`, `ci_high`, `interval_method`: the value and its main interval.
- `alt_ci_low`, `alt_ci_high`, `alt_interval_method`: a second interval (the bootstrap one for
  paired feature-detector differences).
- `se_nadeau_bengio`: the corrected standard error of a paired difference.
- `sd`: the standard deviation over the 15 fold fits (feature detectors).
- `n_images`: covers in the test (each with its stego image). `folds_x_seeds`: folds x seeds.
- `d_sub`: the ensemble's subspace size (arm / comparison arm for differences).
- `beyond_policy`: see Conventions.
- `in_paper`: true when the paper's table, figure or text scripts read this value (directly or as
  input to a minimum, maximum or ratio).
- `source_file`, `source_key`: the raw result file and the key path inside it.

`raw/`: the result files the paper's scripts read, as stored. Local directory names are replaced by
`<eval>`, `<campaign>` or `<local path>`. `raw/m0/` holds the feature-detector runs and the
analyses, `raw/m0/dsub_rule/` the runs with one d_sub for all arms, `raw/srnet/` and `raw/jin/` the
CNN statistics, `raw/gaps/` two small checks (layer balance without the key, a cost cross-check).
In a feature-detector file, `<model>.<arm>.<metric>` holds `mean`, `sd_folds` and `ci95`, and
`<model>.paired_vs_<reference>.<arm>.dauc` holds `mean` (arm minus reference), `ci95` and
`se_nadeau_bengio`. `<model>_fits` lists the ensemble fits per fold and seed.

`large_photo_capacity.csv`: the three payload limits for 120 of the large photos at their own size
and resized (0.5 to 48 MP). Columns: `photo`, `cover` (the JPEG as the camera wrote it; resized and
written by Phasm's cover writer; the same pixels used as precover with exact side information),
`megapixels`, `width`, `height`, `nzac` (non-zero AC coefficients), `comfort_bytes`,
`caution_bytes`, `max_bytes` (the three bands, message bytes), `max_bytes_exact_side_information`,
`bands_from_exact_side_information`. The paper leaves out the precover rows without exact-side-
information bands (17 photos of exactly 4000 x 3000 pixels at 12 MP).

`decoded_jpeg_test_counts.csv`: how often Phasm's decoded-JPEG test fired on each precover set
(`test_fired` of `images`).

`shadow_sets_over_maximum.csv`: per shadow-message set, the covers whose total frame (primary plus
shadows) exceeds the maximum payload limit (nzAC/5 frame bits, plus 8 bits). Columns: `experiment`,
`arm`, `arm_code`, `set_code` (`p1000-b64` = primary 0.10 plus shadows of 64 B; `p1000-s0500` =
shadows of 0.05 bpnzAC each; `p2000` = 0.20 in total), `covers`, `covers_over_maximum`,
`share_over_maximum`. The note of the count-test table (`tab:count`) quotes two of these shares:
two / three 64 B shadows exceed the maximum on 11 % / 27 % of the covers (rows `sh2` and `sh3` at
`p1000-b64`); its beyond-policy cells are the rows with share 1.

### scores/

`feature_detectors/<result>.csv.gz`: the held-out score of every test image, for every result file
the paper reads that has stored scores ({len(notes.get('feature_scores', []))} files), except the
ALASKA-2 runs (aggregates only, see "Covers and their terms"). The file
name is the result file's name (`dsub_rule__` = the one-d_sub run). Columns: `image` (the cover's
file name without extension; BOSSbase number), `detector`, `model`, `arm`, `arm_code`,
`payload_bpnzac`, `shadow_size`, `fold` (0-4), `seed`, `score_cover`, `score_stego` (the classifier
output on the cover and on its stego image; FLD projection or the trees' probability). Every image
appears once per seed. AUC per fold and seed is the Mann-Whitney statistic of these pairs.

`cnn/<group>.csv.gz`: the test-image scores of every CNN run the paper reads. Columns: `image`,
`detector`, `run`, `arm`, `arm_code`, `comparison_arm_code` (count tests: the shadow count of the
negative class), `payload_bpnzac`, `shadow_size`, `qf`, `seed`, `score_kind` (the logit difference,
or the softmax output for runs scored before logits were kept), `score_cover`, `score_stego`.
The test images are the `test` part of `manifests/srnet_split.csv`, less excluded covers.

`cnn/jin_srnet_large_photos.csv.gz`: JIN-SRNet scores of every 512 x 512 luminance tile of the test
photos, per arm (A: plain embedding in the JPEG as the camera wrote it; B: side information from
re-processed pixels, i.e. the photo decoded, realigned and rewritten by the cover writer),
fold (three folds by photo) and band. `score_cover` is the same tile of the cover.

### coder/

- `encoder_stats_per_image.csv.gz`: Phasm's encoder statistics per image and payload on BOSSbase
  QF 75 (and four design variants at 0.20): `nzac`, `target_frame_bits`, `frame_bits`,
  `message_chars`, `changes`, `changes_layer2` (changes made by the second layer), `distortion`
  (sum of the costs of the applied changes), `bound` (the rate-distortion bound of optimal ternary
  embedding of the same payload, estimated on a subsample of the costs), `code_width_layer1/2`,
  `lanes`. distortion / bound is the coder's efficiency.
- `distortion_matched_per_image.csv.gz`: the simulated J-UNIWARD at Phasm's distortion. `d_opt`:
  the simulator's distortion at Phasm's payload; `d_target`: Phasm's distortion; `d_got`: what the
  simulation reached; `ratio` = d_target / d_opt; `alpha_eq`: the payload (bpnzAC) at which the
  simulator spends Phasm's distortion.
- `shadow_encoder_stats_per_image.csv.gz`: the same statistics for the shadow-message sets, per
  image: `layers` (messages in the image), `primary_frame_bits`, `shadow_frame_bits`,
  `shadow_payload_bytes` and `shadow_message_chars` (one value per shadow, separated by `;`),
  `changes_primary`, `changes_primary_layer2`, `changes_shadows`, `distortion_primary`,
  `bound_primary`, `within_maximum` (1 when the total frame is within the maximum payload limit).
- `coder_efficiency_summary.csv`: medians, quartiles, 5 / 95 % points and the bootstrap interval of
  the median of distortion / bound, per payload.
- `constraint_height_per_image.csv.gz`, `constraint_height_summary.csv`: the same 400 random covers
  coded with constraint height h = 7 ... 12 (the release uses h = 9; only h = 9 output decodes).
  Ratios are paired per image.

### manifests/

- `covers_bossbase.csv`: the 10,000 BOSSbase images: SHA-256 of the raw PGM, and of the QF 75 and
  QF 95 JPEG covers (Pillow, 4:4:4, no optimisation).
- `covers_alaska2.csv`: the 484 ALASKA-2 covers used: 484 files of the competition's `Cover/`
  class (names between 00001 and 00524; the list is in the file), converted to gray with Pillow (`convert("L")`) and saved at QF 75 (`subsampling=0`,
  `optimize=False`). SHA-256 of the file used and of the `Cover/` file of the same name.
- `input_digests.csv`: a content digest per input directory.
- `stego_set_digests.csv`: a content digest per stego or cover set the campaign generated.
- `excluded_covers.csv`: covers left out per payload (smallest frame too large).
- `large_photos.csv`, `secondary_photos.csv`: the Wikimedia Commons photos as references (the
  large photos, and 1,000 further Commons photos whose gray crops serve the square-root-law test):
  file page, file URL, licence, author (`artist`), uploader (`user`, large photos only), size, SHA-1
  (Commons) and SHA-256 (the downloaded file), camera and JPEG properties. No image is included;
  each photo keeps its own licence on Commons.
- `srnet_split.csv`: the train / validation / test split of the CNNs (every BOSSbase name except
  5906, ordered by SHA-256 of the name).
- `cnn_run_files.csv`: SHA-256 of each SRNet run's best checkpoint and score files (the checkpoints
  are not included).
- `tools.csv`, `python_packages.csv`, `system.csv`: binaries (SHA-256), libraries and machine.

Internal identifiers kept from the run data (they map rows to the raw result files): the large
photos are the input `commons-phones` and the experiment prefix `m6` (raw keys such as `A_comfort`:
arm A, comfort limit; `B_max`: arm B, maximum); arm A is the JPEG as the camera wrote it, arm B
side information from re-processed pixels. The secondary photos are the input `wikimedia-8mp` and the
prefix `m6sqrt`. Set names in `stego_set_digests.csv` follow the campaign's directory names
(`boss75-10k/<arm>/<payload>`, `boss95-10k/...`, `boss-m2/...` for the side-information sets,
`boss75-10k-m3` / `-m4` for the shadow sets, `alaska75/...`, `m6/...`, `m6sqrt/...`, `m9/...` for the
side-channel covers).

## Content digests and regeneration

A set's digest is the SHA-256 of the text made of one line per regular file of the directory,
sorted by name, each line `<file name><two spaces><SHA-256 of the file>` and a newline. Files named
`DONE` and `*.log` are skipped; the excluded lists and encoder statistics in a set directory count.
A regenerated set is byte-identical exactly when its digest matches.

To regenerate a stego set:
1. Get BOSSbase 1.01 and make the JPEG covers with Pillow (`quality` 75 or 95, `subsampling=0`,
   `optimize=False`; Pillow 11.3.0 with libjpeg-turbo 3.1.1). Check them against
   `manifests/covers_bossbase.csv`.
2. Build the encoder from the public source repository, {REPO}, at the tag `{CODE_TAG}`
   {('(commit ' + TAG_COMMIT + ') ') if TAG_COMMIT else ''}with rustc 1.99.1. The binary under test is phasm 0.6.0; its SHA-256 is in
   `manifests/tools.csv`.
3. Encode every cover with passphrase `phasm-paper-campaign`, `PHASM_DETERMINISTIC_SEED=2026` and
   one thread. The message for an image is a prefix of a seeded random string
   (sha256(name | p | seed | attempt)) whose length gives the target frame size; the evaluation
   scripts that ship with the tagged repository do this.
4. Compute the digest as above and compare with `manifests/stego_set_digests.csv`.

The simulated sets (J-UNIWARD, UERD) are seeded per image (sha256(arm | name | code | seed), seed
2026) and regenerate byte-identically with conseal 2025.11. CNN training is seeded but not bit-exact
on the GPU; the seed spread is the paper's uncertainty for the CNNs.

## Covers and their terms

- BOSSbase 1.01 (P. Bas, T. Filler, T. Pevny, "Break Our Steganographic System: The Ins and Outs
  of Organizing BOSS", Information Hiding 2011) and ALASKA-2 (R. Cogranne, E. Giboulot, P. Bas,
  "ALASKA#2: Challenging Academic Research on Steganalysis with Realistic Images", IEEE WIFS 2020;
  the ALASKA material is released under CC BY-NC-ND 4.0) are distributed by their authors under
  their own terms. This dataset holds no image content of either. For BOSSbase it holds the file
  names, SHA-256 digests and our per-image detector scores. For ALASKA-2 it holds the file names,
  SHA-256 digests and the aggregate results (in `results/` and `tables/`), but no per-image scores:
  the ALASKA licence does not allow sharing material built upon the images. Get the images from
  their sources and cite them.
- The large photos and the secondary photos are Wikimedia Commons files under free licences
  (CC BY-SA, CC BY, CC0, public domain, FAL; see each row). This dataset links to them and holds no
  image.

## Licence

The data in this dataset (all CSV, JSON and text files) are released under the Creative Commons
Attribution 4.0 International licence (CC BY 4.0), see `LICENSE.txt`. Cover images are not part of
the dataset and keep their own terms.

## How to cite

Please cite the paper first, then this dataset:

1. Christoph Gaffga, "{TITLE}", preprint, Zenodo, 2026.
   https://doi.org/{DOI_PAPER} (this version; all versions: https://doi.org/{DOI_PAPER_ALL}).
2. Christoph Gaffga, "Evaluation data: {TITLE}", dataset, version {DATASET_VERSION}, Zenodo, 2026.
   https://doi.org/{DOI_DATASET}

Source code: {REPO}, tag `{CODE_TAG}`{(' (commit ' + TAG_COMMIT + ')') if TAG_COMMIT else ''}. `CITATION.cff` holds
the same in machine-readable form.

## Files on Zenodo

Zenodo stores the files of a record without folders and allows at most 100 files per record. So
each top-level folder of this dataset is one ZIP archive: `tables.zip`, `results.zip`, `scores.zip`,
`coder.zip` and `manifests.zip`. `README.md`, `CITATION.cff`, `LICENSE.txt` and `SHA256SUMS` sit
beside them. The paths inside each ZIP keep the folder name (for example `tables/table_main.csv`),
so unzipping all five archives in one directory restores the tree described above:

```
for z in tables results scores coder manifests; do unzip -q "$z.zip"; done
shasum -a 256 -c SHA256SUMS
```

`SHA256SUMS` checks the unpacked files, not the ZIP archives. The archives are written the same
way every time (sorted entries, a fixed timestamp); the `.csv.gz` files are stored in them without
recompression.

## Checksums

`SHA256SUMS` lists the SHA-256 of every file of the unpacked dataset except itself
(`shasum -a 256 -c SHA256SUMS`).
"""
    (out / "README.md").write_text(readme)


def write_meta(out: Path) -> None:
    code_url = f"{REPO}/tree/{TAG_COMMIT or CODE_TAG}"
    code_desc = f"Source code, tag {CODE_TAG}" + (f", commit {TAG_COMMIT}" if TAG_COMMIT else "")
    (out / "CITATION.cff").write_text(f"""cff-version: 1.2.0
message: "If you use these data, please cite the paper (preferred-citation) and this dataset."
type: dataset
title: "Evaluation data: {TITLE}"
version: "{DATASET_VERSION}"
date-released: {DATE_RELEASED}
doi: {DOI_DATASET}
authors:
  - family-names: Gaffga
    given-names: Christoph
    orcid: "https://orcid.org/{ORCID}"
license: CC-BY-4.0
repository-code: "{REPO}"
identifiers:
  - type: doi
    value: {DOI_DATASET}
    description: "This dataset, version {DATASET_VERSION}"
  - type: doi
    value: {DOI_PAPER}
    description: "The paper this dataset supplements (this version)"
  - type: doi
    value: {DOI_PAPER_ALL}
    description: "The paper, all versions"
  - type: url
    value: "{code_url}"
    description: "{code_desc}"
keywords:
  - steganography
  - steganalysis
  - JPEG
  - shadow messages
  - plausible deniability
  - BOSSbase
  - ALASKA-2
preferred-citation:
  type: article
  status: preprint
  title: "{TITLE}"
  authors:
    - family-names: Gaffga
      given-names: Christoph
      orcid: "https://orcid.org/{ORCID}"
  year: 2026
  publisher:
    name: Zenodo
  doi: {DOI_PAPER}
  url: "https://doi.org/{DOI_PAPER}"
""")
    (out / "LICENSE.txt").write_text(
        "The data in this dataset are licensed under the Creative Commons Attribution 4.0 International\n"
        "licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/legalcode\n\n"
        "You may share and adapt the data for any purpose, provided you give appropriate credit, link to\n"
        "the licence and indicate if changes were made.\n\n"
        "Not covered: the cover images (BOSSbase 1.01, ALASKA-2, Wikimedia Commons photos). The dataset\n"
        "lists them by name and checksum only; each keeps the terms of its source.\n")


def write_zip(out: Path, folder: str, dst: Path) -> int:
    """Deterministic ZIP of one top-level folder: sorted entries, fixed time and mode, DEFLATE for
    text, STORED for files that are already gzip."""
    import zipfile
    files = sorted((p for p in (out / folder).rglob("*") if p.is_file() and not p.name.startswith(".")),
                   key=lambda p: p.relative_to(out).as_posix())
    with zipfile.ZipFile(dst, "w") as z:
        for p in files:
            zi = zipfile.ZipInfo(p.relative_to(out).as_posix(), date_time=ZIP_TIME)
            zi.create_system = 3
            zi.external_attr = (0o100644 << 16)
            zi.compress_type = zipfile.ZIP_STORED if p.name.endswith(".gz") else zipfile.ZIP_DEFLATED
            with open(p, "rb") as src, z.open(zi, "w") as w:
                shutil.copyfileobj(src, w, 1 << 20)
    return len(files)


def write_upload(out: Path, up: Path, notes: dict) -> None:
    """The flat Zenodo layout: the four top files plus one ZIP per top-level folder."""
    if up.exists():
        for q in up.iterdir():
            if q.is_file():
                q.unlink()
    up.mkdir(parents=True, exist_ok=True)
    for name in ("README.md", "CITATION.cff", "LICENSE.txt", "SHA256SUMS"):
        shutil.copyfile(out / name, up / name)
    for folder in ZIP_FOLDERS:
        notes.setdefault("zips", {})[folder] = write_zip(out, folder, up / f"{folder}.zip")
    names = sorted(q.name for q in up.iterdir() if q.is_file())
    expect = sorted(["README.md", "CITATION.cff", "LICENSE.txt", "SHA256SUMS"] + [f"{f}.zip" for f in ZIP_FOLDERS])
    if names != expect:
        raise SystemExit(f"upload dir holds {names}, expected {expect}")
    md5, sha = [], []
    for n in names:
        b_ = (up / n).read_bytes()
        md5.append(f"{hashlib.md5(b_).hexdigest()}  {n}")
        sha.append(f"{hashlib.sha256(b_).hexdigest()}  {n}")
    (up.parent / f"{up.name}-MD5SUMS.txt").write_text("\n".join(md5) + "\n")
    (up.parent / f"{up.name}-SHA256SUMS.txt").write_text("\n".join(sha) + "\n")


def write_sums(out: Path) -> int:
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("."))
    lines = [f"{sha256_file(p)}  {p.relative_to(out).as_posix()}" for p in files]
    (out / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return len(lines)


# =============================================================================================
# main
# =============================================================================================
def setup(work: Path):
    global ps, bpt
    gen = work / "generated-check"
    if gen.exists():
        shutil.rmtree(gen)
    gen.mkdir(parents=True)
    os.environ["PHASM_PAPER_GENERATED"] = str(gen)
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import paper_sources as _ps  # noqa: E402
    import build_paper_tables as _bpt  # noqa: E402
    ps, bpt = _ps, _bpt
    if Path(bpt.OUT).resolve() != gen.resolve():
        raise SystemExit(f"generator output {bpt.OUT} is not the work dir: refusing to run")
    install_patches()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="bundle directory (rewritten)")
    ap.add_argument("--work", type=Path, default=None, help="scratch (default: <out>/../work)")
    ap.add_argument("--skip-scores", action="store_true", help="keep scores/ as it is (development)")
    ap.add_argument("--upload", type=Path, default=None,
                    help="flat Zenodo layout (default: <out>/../upload); <upload>-MD5SUMS.txt is written beside it")
    ap.add_argument("--tag-commit", default="", help="commit SHA of the code tag, written into README and CITATION")
    a = ap.parse_args()
    global TAG_COMMIT
    TAG_COMMIT = a.tag_commit.strip()
    out = a.out.resolve()
    work = (a.work or out.parent / "work").resolve()
    if out.name != "bundle" and not (out / "SHA256SUMS").exists() and out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty and not a bundle: refusing to overwrite")
    work.mkdir(parents=True, exist_ok=True)
    setup(work)
    res = run_generator(work)
    diff = [k for k, v in res["same"].items() if not v]
    print(f"[export] generator re-run identical to {PAPER_GEN}: {not diff}" + (f" (differs: {diff})" if diff else ""))
    out.mkdir(parents=True, exist_ok=True)
    keep = {"scores"} if a.skip_scores else set()
    for x in ("tables", "results", "scores", "coder", "manifests", "README.md", "CITATION.cff", "LICENSE.txt",
              "SHA256SUMS"):
        q = out / x
        if x in keep or not q.exists():
            continue
        shutil.rmtree(q) if q.is_dir() else q.unlink()
    for q in out.rglob(".DS_Store"):  # Finder metadata, not part of the bundle
        q.unlink()
    notes = {"generator_identical": not diff, "generator_differs": diff}
    # tables
    mrows = macro_rows(res["tokenized"])
    notes["text_numbers"] = write_csv(out / "tables" / "text_numbers.csv",
                                      ["macro", "item", "section", "printed", "value", "ci_low", "ci_high", "interval",
                                       "sd", "printed_as", "source", "source_files"], mrows)
    for fname in sorted(CAPTURED):
        write_csv(out / "tables" / (TABLES[fname][1] + ".csv"), TABLE_HEADER, table_rows(fname, CAPTURED[fname]))
    for lab, rows in figure_rows().items():
        write_csv(out / "tables" / (FIGURES[lab][0] + ".csv"), FIG_HEADER, rows)
    # results, scores, coder, manifests
    export_results(out, notes)
    if not a.skip_scores:
        export_feature_scores(out, notes)
        export_cnn_scores(out, notes)
    export_coder(out, notes)
    export_manifests(out, work, notes)
    write_meta(out)
    write_readme(out, notes)
    notes["files"] = write_sums(out)
    up = (a.upload or out.parent / "upload").resolve()
    write_upload(out, up, notes)
    notes["loaded_sources"] = sorted(LOADED)
    (work / "export_report.json").write_text(json.dumps(notes, indent=1, default=str) + "\n")
    print(f"[export] {notes['files']} files in {out}; report {work / 'export_report.json'}")
    for k in ("no_scores", "cnn_missing", "coder_missing", "warnings"):
        if notes.get(k):
            print(f"  {k}: {notes[k]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
