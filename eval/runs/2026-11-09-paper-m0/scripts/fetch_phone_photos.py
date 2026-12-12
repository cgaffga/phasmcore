"""Unedited phone photos for M6 (maintainer form 2026-11-27): about 600 camera-app JPEGs from the
Wikimedia Commons "Taken with <phone>" categories, the primary cover set for the photo-level
measurement. The 1,000 "Quality images" photos (fetch_large_photos.py, eval/data/wikimedia-8mp) are
89.9 % editor exports at QF 99, 4:4:4 (audit_photos.py, 2026-11-27), so they stay a secondary set.

Selection (deterministic for a given state of Commons; the manifest records what was taken):
1. Categories: the "Taken with <prefix>..." categories (PREFIXES) with at least --min-cat files,
   except per-user subsets ("by ..."), tablets and cameras; per make a fixed sample of them
   (CATS_PER_BUCKET, the first by sha256(name)); per category the newest --scan files.
2. Metadata filter (Commons API, before any image download):
   JPEG, 8-50 MP, long/short side <= 2, file <= 40 MB; Make/Model a phone (audit_photos.py
   classify_device, no tablets) of a model released in 2018 or later (OLD_MODELS, maintainer form
   2026-11-28; applied to the cached candidates); Software absent or firmware (no editor, metadata
   tool or third-party app: sw_class); DateTimeOriginal in 2018 or later and DateTime equal to it (not saved again later); EXIF
   size native for the model (the same model and size from at least two uploaders; crops kept
   with firmware EXIF have sizes of their own); no HDR / panorama / scan / screenshot / edit flag
   in the title; not in eval/data/wikimedia or wikimedia-8mp. (The API has no PixelX/YDimension;
   the file check below requires them equal to the pixel size.)
3. Order: makes get quotas (Apple 35 %, Samsung 30 %, Google 12 %, Xiaomi 8 %, others 15 %; a make
   that runs short leaves its rest to the others round-robin); within a make, models round-robin by
   name; within a model, files by sha256(title). At most --per-model per model (model_key) and
   --per-user per uploader. A file taken within 10 s of one already taken from the same uploader,
   or with the same model and DateTimeOriginal, is skipped (bursts).
4. Download in that order, check sha1, then check the file itself (audit_photos.py): 3 components,
   chroma 4:2:0 or 4:2:2, best-fit libjpeg QF 85-98 and not an exact IJG table at 99/100, no XMP
   edit trace (crs:, photoshop:History, editor as CreatorTool/softwareAgent), EXIF checks as in 2
   on the file's own EXIF, even width and height; then no near-duplicate (64-bit dHash on a 1/8
   draft decode, Hamming <= 6) among the files kept so far or in the two older sets. A rejected file
   is deleted and the next candidate takes its place, until --total are kept or --max-gb fetched.

Resumable: category_cache.jsonl keeps the metadata pass per category; decisions.tsv records every
checked file (kept or the reason it was rejected), and
candidates.json the metadata pass; kept files are re-verified by sha1. Polite: one request at a
time, a pause between downloads, backoff on 429 / 5xx. The User-Agent names the project URL
(maintainer form 2026-11-28, after the generic one was throttled), no personal contact.

Usage: fetch_phone_photos.py --out <dir> [--total 600] [--per-model 25] [--per-user 10]
       [--scan 60] [--min-cat 30] [--pause 1.0] [--max-gb 5] [--list-only]
Writes <out>/<make>_<pageid>.jpg, <out>/manifest.json (file, pageid, title, url, page, width,
height, bytes, sha1, license, artist, user, make, model, model_key, dto, category, qf, sampling),
<out>/decisions.tsv, <out>/candidates.json.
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
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_photos import (classify_device, est_qf, exif_fields, model_key, parse_jpeg,  # noqa: E402
                          subsampling, sw_class, xmp_info)
from PIL import Image, ImageOps  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
# Maintainer form 2026-11-28: the project URL in the User-Agent (Wikimedia's User-Agent policy asks for
# a contact; the generic one was throttled with HTTP 429 and 600 s waits). No personal contact.
UA = "phasm-photo-fetch/1.0 (https://phasm.app) python-urllib/3.12"
API = "https://commons.wikimedia.org/w/api.php"
DATA = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data")
OLD = [DATA / "wikimedia", DATA / "wikimedia-8mp"]
PREFIXES = ["Taken with iPhone", "Taken with Apple iPhone", "Taken with Google Pixel", "Taken with Pixel",
            "Taken with Samsung Galaxy", "Taken with Xiaomi", "Taken with Redmi", "Taken with POCO",
            "Taken with Poco", "Taken with OnePlus", "Taken with Huawei", "Taken with HUAWEI", "Taken with Honor",
            "Taken with HONOR", "Taken with Sony Xperia", "Taken with Motorola", "Taken with Moto ",
            "Taken with Oppo", "Taken with OPPO", "Taken with Vivo", "Taken with vivo", "Taken with Realme",
            "Taken with realme", "Taken with Nothing Phone", "Taken with Fairphone", "Taken with Nokia",
            "Taken with Asus Zenfone", "Taken with ASUS Zenfone", "Taken with LG"]
SKIP_CAT = re.compile(r"\bby\b|\btab\b|\bipad\b|\bcamera\b(?! ?\))|\bwatch\b|\bgear\b", re.I)
QUOTA = {"Apple": 0.35, "Samsung": 0.30, "Google": 0.12, "Xiaomi": 0.08, "other": 0.15}
CATS_PER_BUCKET = {"Apple": 40, "Samsung": 40, "Google": 25, "Xiaomi": 25, "other": 50}
TITLE_FLAG = re.compile(r"\b(hdr|panorama|pano|stitch\w*|composite|stack\w*|scan\w*|screenshot|screen ?shot|"
                        r"edited|retouch\w*|crop\w*|tonemap\w*|collage|document|receipt)\b", re.I)
# Phone models released before 2018 (maintainer form 2026-11-28: "phones from 2018 on", by model, not
# by capture date), matched on model_key. Written for the models in the 2026-11-28 candidate pool.
# Judgment calls: Honor 9 Lite (LLD, announced December 2017) counts as before 2018; vivo's
# four-digit 16xx / 17xx model numbers are 2016 / 2017 phones.
OLD_MODELS = re.compile("|".join([
    r"^apple iphone (?:[4-8]s?(?: plus)?|se|x)(?: iphone .*)?$",          # iPhone 4 ... 8 Plus, SE (2016), X
    r"^google pixel(?: xl| 2(?: xl)?)?$",                                 # Pixel (2016), Pixel 2 (2017)
    r"^xiaomi (?:mi-?4c|mi 4c|(?:mi )?mix 2|redmi (?:4x?|note 4x?))$",    # Mi 4c, Mi MIX 2, Redmi 4 / Note 4
    r"oneplus a[35]0\d\d",                                                # OnePlus 3 / 3T, 5 / 5T
    r"^oppo (?:cph1609|cph172[37]|f5\b.*)$",                              # F3, F5, F5 Youth
    r"^samsung (?:sc-02f|sm-c115|sm-g892\w*|sm-j[35]30\w*|sm-n920\w*)$",  # Galaxy J, K zoom, S8 Active, J3 / J5 2017, Note 5
    r"^(?:lge? )?lg-?(?:h8[3-5]\d|as992|ls992|m320)",                    # G5, G5 SE, V20, X power 2
    r"^(?:huawei|honor) (?:nxt|plk|lld)-",                                # Mate 8, Honor 7, Honor 9 Lite
    r"^vivo 1[67]\d\d$",
]), re.I)


def get(url: str, data: bytes | None = None, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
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
    time.sleep(1.0)  # one API call per second at most
    return json.loads(get(API, urllib.parse.urlencode(params).encode()))  # POST: 50 long titles exceed a URL


def categories(min_files: int) -> dict[str, int]:
    cats: dict[str, int] = {}
    for pre in PREFIXES:
        cont: dict = {}
        while True:
            d = api(action="query", list="allcategories", acprefix=pre, acprop="size", aclimit="500", **cont)
            for c in d["query"]["allcategories"]:
                name, files = c["category"], c.get("files", 0)
                if files >= min_files and not SKIP_CAT.search(name[len("Taken with"):]):
                    cats[name] = files
            if "continue" not in d:
                break
            cont = {"accontinue": d["continue"]["accontinue"]}
    return cats


def cat_bucket(name: str) -> str:
    n = name[len("Taken with "):].lower()
    for keys, b in ((("iphone", "apple"), "Apple"), (("samsung",), "Samsung"), (("google", "pixel"), "Google"),
                    (("xiaomi", "redmi", "poco"), "Xiaomi")):
        if n.startswith(keys):
            return b
    return "other"


def pick_categories(cats: dict[str, int], per_bucket: dict[str, int]) -> list[str]:
    """Per make, the first per_bucket[make] categories by sha256(name): a fixed, unbiased sample
    (the prefixes match some 2,600 categories, far more than 600 photos need)."""
    out = []
    for b, n in per_bucket.items():
        names = sorted((c for c in cats if cat_bucket(c) == b), key=lambda c: hashlib.sha256(c.encode()).hexdigest())
        out += names[:n]
    return sorted(out)


def members(cat: str, scan: int) -> list[str]:
    out, cont = [], {}
    while len(out) < scan:
        d = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype="file",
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
                iiprop="url|size|mime|sha1|user|extmetadata|metadata",
                iiextmetadatafilter="LicenseShortName|Artist", iimetadataversion="latest")
        res += d["query"]["pages"]
    return res


def flat_meta(ii: dict) -> dict:
    out = {}
    for m in ii.get("metadata") or []:
        if isinstance(m, dict) and not isinstance(m.get("value"), list):
            out[m.get("name")] = str(m.get("value", "")).strip()
    return out


def bucket(make: str) -> str:
    m = make.strip().lower()
    for key, name in (("apple", "Apple"), ("samsung", "Samsung"), ("google", "Google"), ("xiaomi", "Xiaomi"),
                      ("redmi", "Xiaomi"), ("poco", "Xiaomi")):
        if m.startswith(key):
            return name
    return "other"


def is_phone(make: str, model: str) -> bool:
    md = model.strip().lower()
    if classify_device(make, model) != "phone" or "ipad" in md:
        return False
    return not (make.strip().lower().startswith("samsung") and re.match(r"sm-[tpx]\d", md))


def exif_time(s: str) -> datetime | None:
    try:
        return datetime.strptime(s.strip()[:19], "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def exif_ok(make: str, model: str, software: str, dto: str, dt: str, pxx: str | None, pxy: str | None,
            w: int, h: int) -> str:
    """'' when the EXIF fields pass, else the reason. pxx None: pixel size not checked (the API
    metadata has no PixelX/YDimension; the file check then requires it)."""
    if not make or not model or not is_phone(make, model):
        return "not a phone"
    if sw_class(software) not in ("absent", "firmware"):
        return "software " + software[:40]
    t = exif_time(dto)
    if t is None or t.year < 2018:
        return "capture date " + (dto[:10] or "absent")
    if dt and dt.strip()[:16] != dto.strip()[:16]:
        return "saved again later"
    if pxx is None:
        return ""
    try:
        px, py = int(float(pxx)), int(float(pxy))
    except ValueError:
        return "no EXIF pixel size"
    if (px, py) not in ((w, h), (h, w)):
        return f"EXIF size {px}x{py}"
    return ""


def prefilter(p: dict, old_ids: set[int], cat: str) -> dict | None:
    if p.get("missing") or not p.get("imageinfo") or p["pageid"] in old_ids:
        return None
    ii = p["imageinfo"][0]
    w, h, size = ii.get("width", 0), ii.get("height", 0), ii.get("size", 0)
    if ii.get("mime") != "image/jpeg" or not (8e6 <= w * h <= 50e6) or max(w, h) > 2 * min(w, h) or size > 40e6:
        return None
    if TITLE_FLAG.search(p["title"]):
        return None
    m = flat_meta(ii)
    make, model = m.get("Make", ""), m.get("Model", "")
    if exif_ok(make, model, m.get("Software", ""), m.get("DateTimeOriginal", ""), m.get("DateTime", ""),
               None, None, w, h):
        return None
    em = ii.get("extmetadata", {})
    artist = html.unescape(re.sub(r"<[^>]+>", "", em.get("Artist", {}).get("value", ""))).strip()
    return {"pageid": p["pageid"], "title": p["title"], "url": ii["url"], "page": ii.get("descriptionurl"),
            "width": w, "height": h, "bytes": size, "sha1": ii["sha1"], "user": ii.get("user", ""),
            "make": make, "model": model, "model_key": model_key(make, model), "bucket": bucket(make),
            "dto": m.get("DateTimeOriginal", ""), "license": em.get("LicenseShortName", {}).get("value", ""),
            "artist": artist, "category": cat}


def dhash(p: Path) -> int:
    with Image.open(p) as im:
        im.draft("L", (im.width // 8, im.height // 8))
        g = ImageOps.exif_transpose(im.convert("L")).resize((9, 8), Image.Resampling.BILINEAR)
    px = list(g.getdata())
    return sum(1 << i for i in range(64) if px[(i // 8) * 9 + i % 8] > px[(i // 8) * 9 + i % 8 + 1])


def file_check(path: Path, q: dict) -> tuple[str, dict]:
    """('' , properties) when the downloaded file passes, else (reason, properties)."""
    j = parse_jpeg(path)
    sof = j["sof"]
    if not sof or len(sof["comps"]) != 3:
        return "not 3-component", {}
    samp = subsampling(sof["comps"])
    luma = j["dqt"].get(sof["comps"][0][3])
    qf, err = est_qf(luma) if luma else (0, -1)
    props = {"qf": qf, "qf_exact_ijg": int(err == 0), "sampling": samp, "progressive": int(j["progressive"]),
             "mpf": int(j["mpf"])}
    if samp not in ("4:2:0", "4:2:2"):
        return "sampling " + samp, props
    if not 85 <= qf <= 98 or (err == 0 and qf >= 99):
        return f"QF {qf}", props
    if j["xmp"]:
        xi = xmp_info(j["xmp"])
        props["hdr_gainmap"] = int(xi["hdr_gain"])
        props["motion_photo"] = int(xi["gcontainer"])
        if xi["crs"] or xi["ps_hist"] or (xi["tool"] and sw_class(xi["tool"]) != "firmware") \
                or any(sw_class(a) != "firmware" for a in xi["agents"]):
            return "XMP edit trace", props
    if sof["w"] % 2 or sof["h"] % 2:
        return "odd size", props
    e = exif_fields(path)
    why = exif_ok(e["make"], e["model"], e["software"], e["dto"], e["datetime"], e["pxx"], e["pxy"],
                  sof["w"], sof["h"])
    return (why and "file " + why), props


def order(cands: list[dict]) -> dict[str, list[dict]]:
    """Per make, the candidates in pick order: models round-robin by name, files by sha256(title)."""
    by: dict[str, dict[str, list[dict]]] = {}
    for q in sorted(cands, key=lambda q: hashlib.sha256(q["title"].encode()).hexdigest()):
        by.setdefault(q["bucket"], {}).setdefault(q["model_key"], []).append(q)
    queues = {}
    for b, models in by.items():
        seq, lists = [], [models[m] for m in sorted(models)]
        while any(lists):
            for lst in lists:
                if lst:
                    seq.append(lst.pop(0))
        queues[b] = seq
    return queues


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--total", type=int, default=600)
    ap.add_argument("--per-model", type=int, default=25)
    ap.add_argument("--per-user", type=int, default=10)
    ap.add_argument("--scan", type=int, default=60)
    ap.add_argument("--min-cat", type=int, default=30)
    ap.add_argument("--pause", type=float, default=1.0)
    ap.add_argument("--max-gb", type=float, default=5.0)
    ap.add_argument("--list-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    old_ids = {int(m.group(1)) for d in OLD for f in d.glob("*.jpg") if (m := re.search(r"_(\d+)\.jpg$", f.name))}

    cfile = a.out / "candidates.json"
    if cfile.exists():
        cands = json.loads(cfile.read_text())
        print(f"candidates: {len(cands)} from {cfile.name}", flush=True)
    else:
        allc = categories(a.min_cat)
        cats = pick_categories(allc, CATS_PER_BUCKET)
        print(f"{len(allc)} categories with >= {a.min_cat} files; sampled {len(cats)}", flush=True)
        cache = a.out / "category_cache.jsonl"       # resumable metadata pass, one line per category
        done_cats: dict[str, list[dict]] = {}
        if cache.exists():
            for line in cache.read_text().splitlines():
                r = json.loads(line)
                done_cats[r["cat"]] = r["cands"]
        seen: dict[int, dict] = {}
        for cat in cats:
            if cat in done_cats:
                ok = done_cats[cat]
            else:
                titles = members(cat, a.scan)
                ok = [q for p in info(titles) if (q := prefilter(p, old_ids, cat))]
                with cache.open("a") as f:
                    f.write(json.dumps({"cat": cat, "scanned": len(titles), "cands": ok}, ensure_ascii=False) + "\n")
                print(f"{cat}: scanned {len(titles)}, passing metadata {len(ok)}", flush=True)
            for q in ok:
                seen.setdefault(q["pageid"], q)
        cands = sorted(seen.values(), key=lambda q: q["pageid"])
        cfile.write_text(json.dumps(cands, indent=1, ensure_ascii=False))
    old_model = [q for q in cands if OLD_MODELS.search(q["model_key"])]
    cands = [q for q in cands if not OLD_MODELS.search(q["model_key"])]
    print(f"models released before 2018: {len(old_model)} candidates of "
          f"{len({q['model_key'] for q in old_model})} models removed", flush=True)
    # native sizes only: a (model, size) pair taken by at least two uploaders; a crop kept with
    # firmware EXIF (phone photo apps) has a size of its own
    users_at: dict[tuple, set] = {}
    for q in cands:
        users_at.setdefault((q["model_key"], min(q["width"], q["height"]), max(q["width"], q["height"])),
                            set()).add(q["user"])
    n0 = len(cands)
    cands = [q for q in cands if len(users_at[(q["model_key"], min(q["width"], q["height"]),
                                                max(q["width"], q["height"]))]) >= 2]
    print(f"native sizes: {len(cands)} of {n0} candidates", flush=True)
    stats: dict[str, dict] = {}
    for q in cands:
        s = stats.setdefault(q["bucket"], {"files": 0, "models": set(), "users": set()})
        s["files"] += 1
        s["models"].add(q["model_key"])
        s["users"].add(q["user"])
    for b, s in sorted(stats.items()):
        print(f"  {b}: {s['files']} candidates, {len(s['models'])} models, {len(s['users'])} uploaders", flush=True)
    if a.list_only:
        return 0

    dfile = a.out / "decisions.tsv"
    decided: dict[int, str] = {}
    if dfile.exists():
        for line in dfile.read_text().splitlines()[1:]:
            pid, verdict = line.split("\t")[:2]
            decided[int(pid)] = verdict
    else:
        dfile.write_text("pageid\tverdict\tfile\tmodel_key\tuser\n")

    def decide(q: dict, verdict: str) -> None:
        decided[q["pageid"]] = verdict
        with dfile.open("a") as f:
            f.write(f"{q['pageid']}\t{verdict}\t{q.get('file', '')}\t{q['model_key']}\t{q['user']}\n")

    for q in old_model:          # kept before the model rule existed (2026-11-28): delete, record why
        if decided.get(q["pageid"]) == "kept":
            q["file"] = f"{q['bucket'].lower()}_{q['pageid']}.jpg"
            (a.out / q["file"]).unlink(missing_ok=True)
            decide(q, "model before 2018")
            print(f"  removed {q['file']} ({q['model_key']}): model before 2018", flush=True)

    print("hashing the older sets", flush=True)
    hashes: dict[str, int] = {}
    for d in OLD:
        for f in sorted(d.glob("*.jpg")):
            hashes[f"{d.name}/{f.name}"] = dhash(f)
    queues = order(cands)
    target = {b: round(a.total * QUOTA[b]) for b in QUOTA}
    kept: list[dict] = []
    n_model: dict[str, int] = {}
    n_user: dict[str, int] = {}
    times: dict[str, list[datetime]] = {}
    bursts: set[tuple[str, str]] = set()
    fetched = 0.0

    def admissible(q: dict) -> bool:
        if n_model.get(q["model_key"], 0) >= a.per_model or n_user.get(q["user"], 0) >= a.per_user:
            return False
        if (q["model_key"], q["dto"]) in bursts:
            return False
        t = exif_time(q["dto"])
        return not (t and any(abs((t - u).total_seconds()) <= 10 for u in times.get(q["user"], [])))

    def try_one(q: dict) -> bool:
        nonlocal fetched
        q["file"] = f"{q['bucket'].lower()}_{q['pageid']}.jpg"
        dst = a.out / q["file"]
        verdict = decided.get(q["pageid"])
        if verdict and verdict != "kept":
            return False
        if not (verdict == "kept" and dst.exists() and hashlib.sha1(dst.read_bytes()).hexdigest() == q["sha1"]):
            if fetched / 1e9 >= a.max_gb:
                raise SystemExit(f"stopped: {fetched / 1e9:.2f} GB fetched (--max-gb {a.max_gb})")
            try:
                data = get(q["url"])
            except Exception as e:  # noqa: BLE001
                print(f"  FAIL {q['file']}: {e}", flush=True)
                return False
            fetched += len(data)
            time.sleep(a.pause)
            if hashlib.sha1(data).hexdigest() != q["sha1"]:
                decide(q, "sha1 mismatch")
                return False
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(dst)
        why, props = file_check(dst, q)
        if not why:
            h = dhash(dst)
            near = next((k for k, v in hashes.items() if bin(h ^ v).count("1") <= 6), None)
            if near:
                why = "near-duplicate of " + near
        if why:
            dst.unlink(missing_ok=True)
            if verdict == "kept":
                print(f"  previously kept {q['file']} now fails: {why}", flush=True)
            decide(q, why)
            return False
        q.update(props)
        hashes[f"new/{q['file']}"] = h
        kept.append(q)
        n_model[q["model_key"]] = n_model.get(q["model_key"], 0) + 1
        n_user[q["user"]] = n_user.get(q["user"], 0) + 1
        bursts.add((q["model_key"], q["dto"]))
        if (t := exif_time(q["dto"])):
            times.setdefault(q["user"], []).append(t)
        if verdict != "kept":
            decide(q, "kept")
        if len(kept) % 25 == 0:
            print(f"  {len(kept)} kept, {fetched / 1e9:.2f} GB fetched", flush=True)
        return True

    def fill(b: str, want: int) -> None:
        got = sum(1 for q in kept if q["bucket"] == b)
        queue = queues.get(b, [])
        while got < want and queue and len(kept) < a.total:
            q = queue.pop(0)
            if admissible(q) and try_one(q):
                got += 1

    for b in QUOTA:                                   # quotas first, in this order
        fill(b, target[b])
        print(f"{b}: {sum(1 for q in kept if q['bucket'] == b)} of {target[b]} kept", flush=True)
    while len(kept) < a.total and any(queues.values()):   # short makes: the rest round-robin
        for b in QUOTA:
            fill(b, sum(1 for q in kept if q["bucket"] == b) + 1)
    sel = sorted(kept, key=lambda q: q["file"])
    fields = ["file", "pageid", "title", "url", "page", "width", "height", "bytes", "sha1", "license", "artist",
              "user", "make", "model", "model_key", "dto", "category", "qf", "qf_exact_ijg", "sampling",
              "progressive", "mpf", "hdr_gainmap", "motion_photo"]
    (a.out / "manifest.json").write_text(json.dumps([{k: q.get(k, 0) for k in fields} for q in sel],
                                                    indent=1, ensure_ascii=False))
    print(f"done: {len(sel)} kept, {sum(q['bytes'] for q in sel) / 1e9:.2f} GB, "
          f"{fetched / 1e9:.2f} GB fetched this run, {len({q['model_key'] for q in sel})} models, "
          f"{len({q['user'] for q in sel})} uploaders", flush=True)
    return 0 if len(sel) >= a.total else 1


if __name__ == "__main__":
    sys.exit(main())
