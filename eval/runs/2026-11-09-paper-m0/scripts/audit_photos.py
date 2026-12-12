"""Read-only audit of a Commons photo set: EXIF, JPEG header (quant tables, sampling), XMP edit
traces, sha1 vs manifest. Never writes into the photo directory.

Usage: python -I audit_photos.py <photo_dir> <old_dir> <out_tsv>
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None

STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,
          7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31,
          39, 46, 53, 60, 61, 54, 47, 55, 62, 63]

EDITORS = re.compile(
    r"photoshop|lightroom|camera raw|\bgimp\b|snapseed|darktable|rawtherapee|capture ?one|\bdxo\b|luminar|"
    r"affinity|picasa|acdsee|digikam|paint\.net|imagemagick|graphicsmagick|hugin|ptgui|photomatix|aurora hdr|"
    r"silkypix|capture ?nx|nx studio|viewnx|digital photo professional|olympus viewer|om workspace|"
    r"olympus workspace|digital camera utility|imaging edge|\baperture\b|^photos\b|apple photos|photoscape|"
    r"corel|paintshop|zoner|pixelmator|\bon1\b|skylum|topaz|\bnik\b|luminance hdr|x raw studio|raw file converter|"
    r"polarr|vsco|instagram|photo gallery|windows photo|faststone|xnview|irfanview|shotwell|gwenview|^preview\b|"
    r"lightzone|photivo|filmulator|ufraw|dcraw|neat ?image|photo ninja|iridient|photodirector|photolab|"
    r"picmonkey|canva|fotor|pixlr|krita|photopea|adobe|microsoft|google photos|lumia creative|"
    r"capture pro|photo mechanic|exiftool|geosetter|bridge|elements|helicon|zerene|affinity|"
    r"easyhdr|hdr efex|dynamic photo hdr|photoworks|luminar|exposure x|movavi|inpixio|photo director|"
    r"artrage|serif|photoline|photo pos|fotosizer|nikon transfer|pentax photo|raw power|"
    r"darkroom|lightroom mobile|picsart|meitu|vivavideo|kodak easyshare|arcsoft|photoimpact|ulead|"
    r"cyberlink|magix|franzis|nero|fotoworks|studioline|photostudio|camera bits|portrait pro|"
    r"aftershot|bibble|lightzone|capture1|c1 |raw converter|\bansel\b|panoramastudio|panorama|kipi|"
    r"jpeglossless|jpegtran",
    re.I)
EDIT_NOT_PIXEL = re.compile(r"photo mechanic|exiftool|geosetter|bridge|nikon transfer|camera bits|kipi|jpeglossless|jpegtran", re.I)

PHONE_MAKES = re.compile(
    r"^(apple|google|huawei|honor|xiaomi|redmi|poco|oneplus|oppo|vivo|realme|motorola|hmd global|zte|"
    r"fairphone|htc|meizu|lenovo|blackberry|nothing|tecno|infinix|wiko|alcatel|tcl|essential|razer|bq|"
    r"lge|lg electronics|asus|microsoft|nokia|sharp|fujitsu|kyocera|umidigi|doogee|ulefone|cat|"
    r"bullitt|sonim|blu|cubot|oukitel|elephone|leeco|letv|coolpad|gionee|lava|micromax|smartisan|nubia|"
    r"black shark|iqoo|teracube|shift|crosscall|archos)\b", re.I)
SONY_PHONE = re.compile(r"xperia|^(so-|sov|xq-|g8|h8|h9|j8|j9|i3|i4|f5|f8|e5|e6|e2|d5|d6|c6|c5|c2|lt\d|st\d|mt\d)", re.I)
SAMSUNG_PHONE = re.compile(r"^(sm-|gt-|sch-|sgh-|sc-0|scv|shv|galaxy|sph-)", re.I)
DRONE = re.compile(r"^(dji|parrot|autel|skydio|yuneec)\b", re.I)
ACTION = re.compile(r"^(gopro|insta360|akaso|sjcam)\b", re.I)


def ijg_table(q: int) -> list[int]:
    s = 5000 // q if q < 50 else 200 - 2 * q
    return [min(255, max(1, (v * s + 50) // 100)) for v in STD_LUMA]


IJG = {q: ijg_table(q) for q in range(1, 101)}


def est_qf(tab: list[int]) -> tuple[int, int]:
    """Best libjpeg QF for a natural-order luma table and its sum-abs error (0 = exact IJG table)."""
    best = min(range(1, 101), key=lambda q: (sum(abs(a - b) for a, b in zip(tab, IJG[q])), -q))
    return best, sum(abs(a - b) for a, b in zip(tab, IJG[best]))


def scale_qf(tab: list[int]) -> float:
    """libjpeg-style QF from the mean scale of the table (works for custom tables too)."""
    s = 100.0 * sum(t / v for t, v in zip(tab, STD_LUMA)) / 64
    q = (200 - s) / 2 if s <= 100 else 5000 / s
    return round(min(100.0, max(1.0, q)), 1)


def parse_jpeg(path: Path) -> dict:
    """Markers up to SOS: DQT (natural order), SOF, APP segment summary."""
    out = {"dqt": {}, "sof": None, "apps": [], "xmp": b"", "progressive": False, "app13_ps": False,
           "adobe14": False, "icc": b"", "mpf": False, "comments": []}
    with path.open("rb") as f:
        if f.read(2) != b"\xff\xd8":
            raise ValueError("not a JPEG")
        while True:
            b = f.read(1)
            if not b:
                break
            if b != b"\xff":
                continue
            m = f.read(1)
            while m == b"\xff":
                m = f.read(1)
            mk = m[0]
            if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
                continue
            ln = struct.unpack(">H", f.read(2))[0]
            seg = f.read(ln - 2)
            if mk == 0xDB:
                i = 0
                while i < len(seg):
                    pq, tq = seg[i] >> 4, seg[i] & 15
                    n = 128 if pq else 64
                    raw = seg[i + 1:i + 1 + n]
                    vals = list(struct.unpack(">64H", raw)) if pq else list(raw)
                    nat = [0] * 64
                    for k, z in enumerate(ZIGZAG):
                        nat[z] = vals[k]
                    out["dqt"][tq] = nat
                    i += 1 + n
            elif mk in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                p, h, w, nc = struct.unpack(">BHHB", seg[:6])
                comps = [(seg[6 + 3 * c], seg[7 + 3 * c] >> 4, seg[7 + 3 * c] & 15, seg[8 + 3 * c]) for c in range(nc)]
                out["sof"] = {"marker": mk, "prec": p, "w": w, "h": h, "comps": comps}
                out["progressive"] = mk in (0xC2, 0xC6, 0xCA, 0xCE)
            elif mk == 0xDA:
                break
            elif 0xE0 <= mk <= 0xEF:
                tag = seg[:30].split(b"\x00")[0][:29].decode("latin-1", "replace")
                out["apps"].append(f"APP{mk - 0xE0}:{tag}")
                if mk == 0xE1 and seg.startswith(b"http://ns.adobe.com/xap/1.0/\x00"):
                    out["xmp"] += seg[29:]
                elif mk == 0xE1 and seg.startswith(b"http://ns.adobe.com/xmp/extension/\x00"):
                    out["xmp"] += seg[75:]
                elif mk == 0xE2 and seg.startswith(b"ICC_PROFILE\x00"):
                    out["icc"] += seg[14:]
                elif mk == 0xE2 and seg.startswith(b"MPF\x00"):
                    out["mpf"] = True
                elif mk == 0xED and seg.startswith(b"Photoshop 3.0"):
                    out["app13_ps"] = True
                elif mk == 0xEE and seg.startswith(b"Adobe"):
                    out["adobe14"] = True
            elif mk == 0xFE:
                out["comments"].append(seg[:80].decode("latin-1", "replace"))
    return out


def subsampling(comps: list) -> str:
    if len(comps) == 1:
        return "gray"
    if len(comps) != 3:
        return f"{len(comps)}comp"
    (_, h0, v0, _), (_, h1, v1, _), (_, h2, v2, _) = comps
    if (h1, v1, h2, v2) != (1, 1, 1, 1):
        return f"odd:{h0}x{v0},{h1}x{v1},{h2}x{v2}"
    return {(1, 1): "4:4:4", (2, 1): "4:2:2", (2, 2): "4:2:0", (1, 2): "4:4:0", (4, 1): "4:1:1"}.get((h0, v0), f"{h0}x{v0}")


def icc_desc(icc: bytes) -> str:
    if len(icc) < 132:
        return ""
    try:
        n = struct.unpack(">I", icc[128:132])[0]
        for k in range(n):
            sig, off, sz = struct.unpack(">4sII", icc[132 + 12 * k:144 + 12 * k])
            if sig == b"desc":
                d = icc[off:off + sz]
                if d[:4] == b"desc":
                    ln = struct.unpack(">I", d[8:12])[0]
                    return d[12:12 + ln].split(b"\x00")[0].decode("latin-1", "replace")
                if d[:4] == b"mluc":
                    cnt = struct.unpack(">I", d[8:12])[0]
                    if cnt:
                        ln, o = struct.unpack(">II", d[20:28])
                        return d[o:o + ln].decode("utf-16-be", "replace")
    except Exception:  # noqa: BLE001
        pass
    return "?"


def xmp_info(x: bytes) -> dict:
    s = x.decode("utf-8", "replace")
    tool = ""
    m = re.search(r'CreatorTool(?:="([^"]*)"|>([^<]*)<)', s)
    if m:
        tool = (m.group(1) or m.group(2) or "").strip()
    agents = sorted(set(a.strip() for a in re.findall(r'softwareAgent(?:="([^"]*)"|>([^<]*)<)', s) for a in a if a))
    return {"tool": tool, "agents": agents,
            "crs": bool(re.search(r"xmlns:crs=|crs:Version|crs:ProcessVersion", s)),
            "ps_hist": "photoshop:History" in s,
            "hdr_gain": bool(re.search(r"hdrgm:|HDRGainMap|apdi:", s)),
            "gcontainer": "GContainer" in s or "MotionPhoto" in s}


def classify_device(make: str, model: str) -> str:
    mk, md = make.strip().lower(), model.strip().lower()
    if DRONE.search(mk) or "fc" == md[:2] and mk.startswith("dji"):
        return "drone"
    if ACTION.search(mk):
        return "action"
    if mk.startswith("sony"):
        return "phone" if SONY_PHONE.search(md) else "camera"
    if mk.startswith("samsung"):
        return "phone" if SAMSUNG_PHONE.search(md) or "galaxy" in md else "camera"
    if mk.startswith("apple"):
        return "phone" if ("iphone" in md or "ipad" in md) else "camera"
    if mk.startswith("google"):
        return "phone"
    if mk.startswith("nokia"):
        return "phone"
    if mk.startswith("asus"):
        return "phone"
    if mk.startswith("leica") and ("phone" in md or "lp" == md[:2]):
        return "phone"
    if PHONE_MAKES.search(mk):
        return "phone"
    return "camera"


def model_key(make: str, model: str) -> str:
    mk, md = " ".join(make.split()), " ".join(model.split())
    first = mk.split()[0].lower() if mk else ""
    return md if first and first in md.lower() else f"{mk} {md}".strip()


# Third-party apps that write their own Software tag over the phone's (2026-11-28, phone-set audit):
# a survey app and a camera app with its own rendering. Not firmware, not an editor.
APPS = re.compile(r"arcgis|survey123|leica lux", re.I)


def sw_class(sw: str) -> str:
    if not sw.strip():
        return "absent"
    if EDITORS.search(sw):
        return "metadata-tool" if EDIT_NOT_PIXEL.search(sw) else "editor"
    if APPS.search(sw):
        return "app"
    return "firmware"


def exif_fields(path: Path) -> dict:
    with Image.open(path) as im:
        ex = im.getexif()
        ifd = ex.get_ifd(0x8769) if ex else {}

    def g(d, k):
        v = d.get(k, "") if d else ""
        if isinstance(v, bytes):
            v = v.decode("latin-1", "replace")
        return " ".join(str(v).replace("\x00", " ").split())

    return {"make": g(ex, 0x010F), "model": g(ex, 0x0110), "software": g(ex, 0x0131),
            "datetime": g(ex, 0x0132), "orientation": g(ex, 0x0112), "artist_exif": g(ex, 0x013B),
            "dto": g(ifd, 0x9003), "subsec": g(ifd, 0x9291), "pxx": g(ifd, 0xA002), "pxy": g(ifd, 0xA003),
            "custom_rendered": g(ifd, 0xA401), "lens": g(ifd, 0xA434), "colorspace": g(ifd, 0xA001)}


def norm_artist(a: str) -> str:
    a = re.sub(r"\s+", " ", a).strip().lower()
    a = re.sub(r"^(photo(graph)? by|by|own work by|author:?)\s+", "", a)
    a = re.sub(r"\s*\(talk\)|\s*\(.*?commons.*?\)", "", a)
    return a[:60]


def main() -> int:
    photo_dir, old_dir, out_tsv = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    man = {q["file"]: q for q in json.loads((photo_dir / "manifest.json").read_text())}
    old_man = json.loads((old_dir / "manifest.json").read_text()) if (old_dir / "manifest.json").exists() else []
    old_titles = {q["title"] for q in old_man}
    old_ids = {int(m.group(1)) for f in old_dir.glob("*.jpg") if (m := re.search(r"_(\d+)\.jpg$", f.name))}
    old_sha1 = {}
    old_keys = {}
    for f in sorted(old_dir.glob("*.jpg")):
        data = f.read_bytes()
        old_sha1[hashlib.sha1(data).hexdigest()] = f.name
        try:
            e = exif_fields(f)
            if e["dto"]:
                old_keys[(e["model"], e["dto"], e["subsec"])] = f.name
        except Exception:  # noqa: BLE001
            pass

    cols = ["file", "title", "category", "pageid", "license", "artist", "sha1_ok", "bytes", "width", "height",
            "mp", "aspect", "dims_mod", "make", "model", "model_key", "device", "software", "sw_class",
            "xmp_tool", "xmp_agents", "xmp_crs", "xmp_ps_history", "xmp_edit", "app13_photoshop", "adobe_app14",
            "edit_any", "dto", "dto_year", "datetime", "modified_later", "exif_pxx", "exif_pxy", "size_check",
            "orientation", "qf_ijg_fit", "qf_fit_err", "qf_scale", "ijg_exact", "luma_dc", "subsampling",
            "progressive", "icc", "mpf", "hdr_gainmap", "custom_rendered", "title_flag", "old_overlap"]
    rows = []
    for f in sorted(photo_dir.glob("*.jpg")):
        q = man.get(f.name, {})
        h = hashlib.sha1()
        with f.open("rb") as fh:
            while chunk := fh.read(1 << 20):
                h.update(chunk)
        sha1 = h.hexdigest()
        j = parse_jpeg(f)
        e = exif_fields(f)
        sof = j["sof"]
        w, hgt = sof["w"], sof["h"]
        luma = j["dqt"].get(sof["comps"][0][3]) if sof else None
        qf, err = est_qf(luma) if luma else (0, -1)
        xi = xmp_info(j["xmp"]) if j["xmp"] else {"tool": "", "agents": [], "crs": False, "ps_hist": False,
                                                    "hdr_gain": False, "gcontainer": False}
        xmp_edit = bool(xi["crs"] or xi["ps_hist"] or (xi["tool"] and sw_class(xi["tool"]) == "editor")
                        or any(sw_class(a) == "editor" for a in xi["agents"]))
        swc = sw_class(e["software"])
        try:
            px, py = int(e["pxx"] or 0), int(e["pxy"] or 0)
        except ValueError:
            px = py = 0
        if not px or not py:
            size_check = "absent"
        elif (px, py) == (w, hgt):
            size_check = "match"
        elif (px, py) == (hgt, w):
            size_check = "match-rotated"
        else:
            ra, rb = w / px, hgt / py
            if abs(ra - rb) < 0.01 and ra < 0.999:
                size_check = f"resized:{ra:.3f}"
            elif ra <= 1.0 and rb <= 1.0:
                size_check = f"cropped:{px}x{py}"
            else:
                size_check = f"mismatch:{px}x{py}"
        dims_mod = "16" if w % 16 == 0 and hgt % 16 == 0 else "8" if w % 8 == 0 and hgt % 8 == 0 else \
            "even" if w % 2 == 0 and hgt % 2 == 0 else "odd"
        mod_later = ""
        if e["dto"] and e["datetime"]:
            mod_later = "yes" if e["dto"][:16] != e["datetime"][:16] else "no"
        title = q.get("title", "")
        tflag = ",".join(k for k in ("hdr", "panorama", "stitch", "composite", "focus stack", "stack", "scan",
                                      "screenshot", "edited", "retouch", "crop", "tonemap")
                         if re.search(r"\b" + k + r"\b", title, re.I))
        pid = q.get("pageid", 0)
        ov = []
        if pid in old_ids:
            ov.append("pageid")
        if title in old_titles:
            ov.append("title")
        if sha1 in old_sha1:
            ov.append("sha1")
        if e["dto"] and (e["model"], e["dto"], e["subsec"]) in old_keys:
            ov.append("capture-time:" + old_keys[(e["model"], e["dto"], e["subsec"])])
        edit_any = swc == "editor" or xmp_edit
        rows.append({
            "file": f.name, "title": title, "category": q.get("category", ""), "pageid": pid,
            "license": q.get("license", ""), "artist": q.get("artist", ""),
            "sha1_ok": "yes" if sha1 == q.get("sha1") else "NO", "bytes": f.stat().st_size,
            "width": w, "height": hgt, "mp": round(w * hgt / 1e6, 2),
            "aspect": round(max(w, hgt) / min(w, hgt), 3), "dims_mod": dims_mod,
            "make": e["make"], "model": e["model"], "model_key": model_key(e["make"], e["model"]),
            "device": classify_device(e["make"], e["model"]), "software": e["software"], "sw_class": swc,
            "xmp_tool": xi["tool"], "xmp_agents": "|".join(xi["agents"]), "xmp_crs": int(xi["crs"]),
            "xmp_ps_history": int(xi["ps_hist"]), "xmp_edit": int(xmp_edit), "app13_photoshop": int(j["app13_ps"]),
            "adobe_app14": int(j["adobe14"]), "edit_any": int(edit_any), "dto": e["dto"],
            "dto_year": e["dto"][:4] if re.match(r"\d{4}", e["dto"] or "") else "", "datetime": e["datetime"],
            "modified_later": mod_later, "exif_pxx": e["pxx"], "exif_pxy": e["pxy"], "size_check": size_check,
            "orientation": e["orientation"], "qf_ijg_fit": qf, "qf_fit_err": err,
            "qf_scale": scale_qf(luma) if luma else "", "ijg_exact": int(err == 0),
            "luma_dc": luma[0] if luma else "", "subsampling": subsampling(sof["comps"]) if sof else "",
            "progressive": int(j["progressive"]), "icc": icc_desc(j["icc"]), "mpf": int(j["mpf"]),
            "hdr_gainmap": int(xi["hdr_gain"]), "custom_rendered": e["custom_rendered"], "title_flag": tflag,
            "old_overlap": ",".join(ov)})
        if len(rows) % 100 == 0:
            print(f"{len(rows)} files", flush=True)
    with out_tsv.open("w") as fo:
        fo.write("\t".join(cols) + "\n")
        for r in rows:
            fo.write("\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in cols) + "\n")
    print(f"wrote {len(rows)} rows to {out_tsv}; old set: {len(old_sha1)} files, {len(old_keys)} with capture time")
    return 0


if __name__ == "__main__":
    sys.exit(main())
