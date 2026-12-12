"""ORACLE diagnostic (not an attack): the primary's own encoder stats per arm, from the
generator's stats TSVs (PHASM_GHOST_V3_STATS of the encode, i.e. the true change counts the
coercer can NOT see). AUC between arms of: the primary's change count, its layer-type excess
(changes - 2*changes2 = layer-1-only minus layer-2 changes) and that excess per change.
Tells how much shadow information the primary's true change pattern carries at most."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
from campaign_stats import auc  # noqa: E402

S = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/sets")


def load(p):
    lines = p.read_text().splitlines()
    h = lines[0].split("\t")
    return {r.split("\t")[0]: dict(zip(h, r.split("\t"))) for r in lines[1:]}


sh0 = load(S / "boss75-10k/phasm/stats_p1000.tsv")
for code in ("b64", "s0250", "s0500", "s1000"):
    arms = {"sh0": sh0}
    for k in (1, 2, 3):
        f = S / f"boss75-10k-m4/stats_sh{k}_p1000-{code}.tsv"
        if f.exists():
            arms[f"sh{k}"] = load(f)
    names = sorted(set.intersection(*[set(a) for a in arms.values()]), key=lambda s: (len(s), s))
    def col(arm, fn):
        return np.array([fn(arms[arm][n]) for n in names], float)
    stats = {
        "changes": lambda r: int(r["changes"]),
        "excess": lambda r: int(r["changes"]) - 2 * int(r["changes2"]),
        "excess_frac": lambda r: (int(r["changes"]) - 2 * int(r["changes2"])) / int(r["changes"]),
    }
    print(f"== {code}: n={len(names)} arms={list(arms)}")
    for sn, fn in stats.items():
        means = {a: col(a, fn).mean() for a in arms}
        pairs = [("sh0", "sh1"), ("sh1", "sh2")] + ([("sh2", "sh3")] if "sh3" in arms else [])
        aucs = " ".join(f"{a}v{b}={auc(col(a, fn), col(b, fn)):.3f}" for a, b in pairs)
        print(f"  {sn:12s} means " + " ".join(f"{a}={v:.4g}" for a, v in means.items()) + "  AUC " + aucs)
