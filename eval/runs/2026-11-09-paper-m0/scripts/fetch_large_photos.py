"""Large camera photos for M6 (plan D7): about 1,000 original JPEGs of at least 8 MP from
Wikimedia Commons "Quality images" subject categories, downloaded at full resolution.

Selection (deterministic for a given state of Commons; the manifest records exactly what was taken):
- the newest additions of each subject category (up to --scan files each), then
- original JPEG, 8 MP <= width x height <= 40 MP, long side / short side <= 2 (no panoramas),
  file <= 40 MB, camera EXIF present (Make and Model), not already in eval/data/wikimedia;
- per category the qualifying files ordered by sha256(title), the first --per-cat taken, in
  category order until --total; a file in several categories counts once. If the categories run
  out first, the rest is filled round-robin from their remaining qualifying files.

Every download is checked against Commons' sha1. Resumable: existing files with the right sha1 are
kept. Polite: one request at a time, a pause between downloads, backoff on 429 / 5xx.

Usage: fetch_large_photos.py --out <dir> [--per-cat 84] [--total 1000] [--scan 1500] [--pause 1.0]
Writes <out>/<cat>_<pageid>.jpg and <out>/manifest.json (file, pageid, title, url, width,
height, bytes, sha1, license, artist, make, model, category).
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

UA = "phasm-eval-dataset/1.0 (https://phasm.app; info@phasm.app) research measurement script"
API = "https://commons.wikimedia.org/w/api.php"
CATS = ["animals", "architecture", "landscapes", "objects", "people", "sports", "transport",
        "nature", "culture", "events", "natural phenomena", "Quality night photography",
        # second pass (2026-11-10): the first twelve gave 473; these subject subcategories add
        # real-world scenes. Appended, so the first twelve keep their selection.
        "arthropods", "Chordata", "livestock", "cityscapes", "architectural structures",
        "gardens and parks", "roads", "rail transport", "vehicles", "association football",
        "cycling", "musicians", "performing arts", "monuments and memorials"]
OLD = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/wikimedia")


def get(url: str, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or k == tries - 1:
                raise
            wait = int(e.headers.get("Retry-After", 0) or 0) or 10 * 2 ** k
            print(f"  HTTP {e.code}, waiting {wait}s", flush=True)
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError) as e:
            if k == tries - 1:
                raise
            print(f"  {e}, retry", flush=True)
            time.sleep(10 * 2 ** k)
    raise RuntimeError("unreachable")


def api(**params) -> dict:
    params.update(format="json", formatversion="2")
    return json.loads(get(API + "?" + urllib.parse.urlencode(params)))


def cat_title(c: str) -> str:
    return "Category:" + (c if c.startswith("Quality") else "Quality images of " + c)


def members(cat: str, scan: int) -> list[str]:
    out, cont = [], {}
    while len(out) < scan:
        d = api(action="query", list="categorymembers", cmtitle=cat_title(cat), cmtype="file",
                cmsort="timestamp", cmdir="desc", cmlimit="500", **cont)
        out += [m["title"] for m in d["query"]["categorymembers"]]
        if "continue" not in d:
            break
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}
    return out[:scan]


def info(titles: list[str]) -> list[dict]:
    res = []
    for i in range(0, len(titles), 50):
        d = api(action="query", titles="|".join(titles[i:i + 50]), prop="imageinfo",
                iiprop="url|size|mime|sha1|extmetadata|commonmetadata",
                iiextmetadatafilter="LicenseShortName|Artist")
        res += d["query"]["pages"]
        time.sleep(0.5)
    return res


def meta(ii: dict, key: str) -> str:
    for m in ii.get("commonmetadata", []):
        if m.get("name") == key:
            return str(m.get("value", "")).strip()
    return ""


def qualifies(p: dict, old_ids: set[int]) -> dict | None:
    if p.get("missing") or not p.get("imageinfo") or p["pageid"] in old_ids:
        return None
    ii = p["imageinfo"][0]
    w, h, size = ii.get("width", 0), ii.get("height", 0), ii.get("size", 0)
    if ii.get("mime") != "image/jpeg" or not (8e6 <= w * h <= 40e6) or max(w, h) > 2 * min(w, h):
        return None
    make, model = meta(ii, "Make"), meta(ii, "Model")
    if size > 40e6 or not make or not model:
        return None
    em = ii.get("extmetadata", {})
    artist = html.unescape(re.sub(r"<[^>]+>", "", em.get("Artist", {}).get("value", ""))).strip()
    return {"pageid": p["pageid"], "title": p["title"], "url": ii["url"], "page": ii.get("descriptionurl"),
            "width": w, "height": h, "bytes": size, "sha1": ii["sha1"], "make": make, "model": model,
            "license": em.get("LicenseShortName", {}).get("value", ""), "artist": artist}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--per-cat", type=int, default=84)
    ap.add_argument("--total", type=int, default=1000)
    ap.add_argument("--scan", type=int, default=1500)
    ap.add_argument("--pause", type=float, default=1.0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    old_ids = {int(m.group(1)) for f in OLD.glob("*.jpg") if (m := re.search(r"_(\d+)\.jpg$", f.name))}
    taken: dict[int, dict] = {}
    rest: dict[str, list[dict]] = {}

    def take(q: dict, cat: str) -> None:
        q["category"] = cat
        q["file"] = f"{re.sub(r'[^a-z]', '', cat.lower())[:10]}_{q['pageid']}.jpg"
        taken[q["pageid"]] = q

    for cat in CATS:
        if len(taken) >= a.total:
            break
        titles = members(cat, a.scan)
        ok = [q for p in info(titles) if (q := qualifies(p, old_ids))]
        ok.sort(key=lambda q: hashlib.sha256(q["title"].encode()).hexdigest())
        n, left = 0, []
        for q in ok:
            if q["pageid"] in taken:
                continue
            if n < a.per_cat and len(taken) < a.total:
                take(q, cat)
                n += 1
            else:
                left.append(q)
        rest[cat] = left
        print(f"{cat}: scanned {len(titles)}, qualifying {len(ok)}, taken {n}", flush=True)
    # still short: fill round-robin from what the categories had left, in category order
    while len(taken) < a.total and any(rest.values()):
        for cat in CATS:
            while rest.get(cat) and rest[cat][0]["pageid"] in taken:
                rest[cat].pop(0)
            if rest.get(cat) and len(taken) < a.total:
                take(rest[cat].pop(0), cat)
    sel = sorted(taken.values(), key=lambda q: q["file"])
    (a.out / "manifest.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False))
    print(f"selected {len(sel)} photos, {sum(q['bytes'] for q in sel) / 1e9:.2f} GB", flush=True)
    bad = 0
    for i, q in enumerate(sel, 1):
        dst = a.out / q["file"]
        if dst.exists() and hashlib.sha1(dst.read_bytes()).hexdigest() == q["sha1"]:
            continue
        try:
            data = get(q["url"])
        except Exception as e:  # noqa: BLE001
            print(f"  FAIL {q['file']}: {e}", flush=True)
            bad += 1
            continue
        if hashlib.sha1(data).hexdigest() != q["sha1"]:
            print(f"  SHA1 MISMATCH {q['file']}", flush=True)
            bad += 1
            continue
        tmp = dst.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dst)
        if i % 25 == 0:
            print(f"  {i}/{len(sel)} downloaded", flush=True)
        time.sleep(a.pause)
    print(f"done: {len(sel) - bad} ok, {bad} failed", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
