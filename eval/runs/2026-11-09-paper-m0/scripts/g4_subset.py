"""Fixed random subset of the 10k BOSSbase QF75 names for the h-sweep (G4): names that carry all
three payloads (present in the release's stats_p0500/p1000/p2000), sorted numerically, then
random.Random(20261210).sample(names, 400). The first 300 of that sample are the core subset
(every h); the full 400 is used where time allows."""
import csv, random
from pathlib import Path
S = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign/sets/boss75-10k/phasm")
sets = []
for code in ("p0500", "p1000", "p2000"):
    with open(S / f"stats_{code}.tsv") as f:
        sets.append({r["name"] for r in csv.DictReader(f, delimiter="\t")})
names = sorted(set.intersection(*sets), key=int)
pick = random.Random(20261210).sample(names, 400)
Path("hsweep/subset400.txt").write_text("".join(f"{n}\n" for n in pick))
print(len(names), "eligible;", len(pick), "picked; first", pick[:5])
