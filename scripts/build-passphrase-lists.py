#!/usr/bin/env python3
# Copyright (c) 2026 Christoph Gaffga
# SPDX-License-Identifier: GPL-3.0-only
"""Rebuild the passphrase meter's word lists in src/passphrase/data/.

The sources are the frequency lists of Dropbox's zxcvbn (MIT,
https://github.com/dropbox/zxcvbn, data/), downloaded into a scratch folder:

    for f in passwords english_wikipedia female_names male_names surnames; do
      curl -sSfLo "$DIR/$f.txt" https://raw.githubusercontent.com/dropbox/zxcvbn/master/data/$f.txt
    done
    python3 -I core/scripts/build-passphrase-lists.py "$DIR" core/src/passphrase/data

(us_tv_and_film is left out: it derives from Wiktionary's CC BY-SA lists.)
eff_short.txt is not built here: it is the apps' generator list, copied from
ios/Phasm/Services/EFFWordList.swift (identical to the Android copy).

Each output file is one lowercase token per line, most common first; a token's
rank is its line number. A token is kept only in the list where it ranks best
(zxcvbn's own rule), and dropped where a dictionary guess would cost more than
guessing its characters at random (rank >= cardinality ** length).
"""
import re, sys

src, out = sys.argv[1], sys.argv[2]
LIMITS = [  # (file, kept rows, token filter)
    ("passwords", 12000, re.compile(r"^[\x21-\x7e]{2,}$")),
    ("english_wikipedia", 16000, re.compile(r"^[a-z]{2,}$")),
    ("female_names", 2500, re.compile(r"^[a-z]{2,}$")),
    ("male_names", 1000, re.compile(r"^[a-z]{2,}$")),
    ("surnames", 5000, re.compile(r"^[a-z]{2,}$")),
]

def card(tok):
    c = 0
    if re.search(r"[a-z]", tok): c += 26
    if re.search(r"[0-9]", tok): c += 10
    if re.search(r"[^a-z0-9]", tok): c += 33
    return c

lists = {}
for name, limit, ok in LIMITS:
    toks, seen = [], set()
    for line in open(f"{src}/{name}.txt", encoding="utf-8", errors="replace"):
        parts = line.split()
        if not parts:
            continue
        t = parts[0].lower()
        if not ok.match(t) or t in seen:
            continue
        seen.add(t)
        toks.append(t)
        if len(toks) == limit:
            break
    lists[name] = toks

best = {}
for name, toks in lists.items():
    for r, t in enumerate(toks, 1):
        if t not in best or r < best[t][1]:
            best[t] = (name, r)

total = 0
for name, toks in lists.items():
    kept = [t for r, t in enumerate(toks, 1)
            if best[t][0] == name and best[t][1] == r]
    kept = [t for r, t in enumerate(kept, 1) if r < card(t) ** len(t)]
    with open(f"{out}/{name}.txt", "w", encoding="ascii") as f:
        f.write("\n".join(kept) + "\n")
    size = sum(len(t) + 1 for t in kept)
    total += size
    print(f"{name}: {len(kept)} tokens, {size} bytes")
print(f"total {total} bytes")
