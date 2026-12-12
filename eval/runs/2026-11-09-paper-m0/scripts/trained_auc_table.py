"""Table of the existing M4 trained-detector AUCs (results/m4_*.json): refK = cover arm shK."""
import glob
import json
import os

R = "/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/results"
for f in sorted(glob.glob(os.path.join(R, "m4_*.json"))):
    d = json.load(open(f))
    for model, m in d.items():
        if not isinstance(m, dict) or "arms" not in m:
            continue
        s = " ".join("%s:%.3f" % (a, m[a]["auc"]["mean"]) for a in m["arms"] if a in m)
        print(os.path.basename(f)[:-5], model, d["n_pairs"], s)
