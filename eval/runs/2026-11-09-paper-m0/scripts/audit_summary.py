"""Summary of audit_wikimedia-8mp.tsv. Usage: python -I audit_summary.py <tsv> (the table audit_photos.py writes)"""
import csv
import statistics as st
import sys
from collections import Counter


def pct(n, t):
    return f"{n} ({100 * n / t:.1f} %)"


rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
N = len(rows)
print(f"files: {N}, sha1 ok: {sum(r['sha1_ok'] == 'yes' for r in rows)}, "
      f"total {sum(int(r['bytes']) for r in rows) / 1e9:.2f} GB")


def show(title, c, top=None):
    print(f"\n## {title}")
    for k, v in c.most_common(top):
        print(f"  {k!s:45} {pct(v, N)}")


show("software class", Counter(r["sw_class"] for r in rows))
show("editor software strings (top 40)", Counter(r["software"] for r in rows if r["sw_class"] == "editor"), 40)
show("metadata-tool strings", Counter(r["software"] for r in rows if r["sw_class"] == "metadata-tool"))
show("firmware strings (top 60)", Counter(r["software"] for r in rows if r["sw_class"] == "firmware"), 60)
print(f"\nXMP edit traces: crs {sum(r['xmp_crs'] == '1' for r in rows)}, photoshop:History "
      f"{sum(r['xmp_ps_history'] == '1' for r in rows)}, xmp_edit any {sum(r['xmp_edit'] == '1' for r in rows)}, "
      f"APP13 Photoshop IRB {sum(r['app13_photoshop'] == '1' for r in rows)}, Adobe APP14 {sum(r['adobe_app14'] == '1' for r in rows)}")
show("XMP CreatorTool (top 25)", Counter(r["xmp_tool"] for r in rows if r["xmp_tool"]), 25)
ed = [r for r in rows if r["edit_any"] == "1"]
print(f"\nedit_any (Software editor OR XMP edit trace): {pct(len(ed), N)}")
fw_clean = [r for r in rows if r["edit_any"] == "0"]
print(f"no edit trace at all: {pct(len(fw_clean), N)}")
show("modified_later (DateTime != DateTimeOriginal)", Counter(r["modified_later"] or "n/a" for r in rows))

show("device class", Counter(r["device"] for r in rows))
mk = Counter(r["model_key"] for r in rows)
print(f"\nmodels: {len(mk)}; phones models {len({r['model_key'] for r in rows if r['device'] == 'phone'})}")
show("top models (25)", mk, 25)
show("phone models", Counter(r["model_key"] for r in rows if r["device"] == "phone"), 40)
show("makes", Counter(r["make"].split()[0].title() if r["make"] else "" for r in rows), 20)
art = Counter(" ".join(r["artist"].lower().split())[:50] for r in rows)
print(f"\nartists: {len(art)}")
show("top artists (20)", art, 20)
cats = Counter(r["category"] for r in rows)
show("category", cats)

show("size check (EXIF PixelX/YDimension)", Counter(r["size_check"].split(":")[0] for r in rows))
show("dims divisibility", Counter(r["dims_mod"] for r in rows))
mp = sorted(float(r["mp"]) for r in rows)
q = st.quantiles(mp, n=10)
print(f"\n## megapixels: min {mp[0]}, p10 {q[0]:.1f}, median {st.median(mp):.1f}, p90 {q[8]:.1f}, max {mp[-1]}")
bins = [(8, 10), (10, 12.5), (12.5, 16), (16, 21), (21, 25), (25, 31), (31, 41)]
for a, b in bins:
    print(f"  {a:>5}-{b:<5} MP  {pct(sum(a <= x < b for x in mp), N)}")
show("top resolutions", Counter(f"{max(int(r['width']), int(r['height']))}x{min(int(r['width']), int(r['height']))}" for r in rows), 15)
show("aspect", Counter(f"{float(r['aspect']):.2f}" for r in rows), 10)

qs = sorted(float(r["qf_ijg_fit"]) for r in rows)
print(f"\n## QF (libjpeg best-fit to the luma table): min {qs[0]}, p10 {st.quantiles(qs, n=10)[0]:.1f}, "
      f"median {st.median(qs):.1f}, max {qs[-1]}")
qb = [(0, 80), (80, 85), (85, 90), (90, 93), (93, 95), (95, 97), (97, 99), (99, 101)]
for a, b in qb:
    print(f"  QF {a:>3}-{b - 1:<3} {pct(sum(a <= x < b for x in qs), N)}")
print(f"  exact IJG tables: {pct(sum(r['ijg_exact'] == '1' for r in rows), N)}")
show("IJG-fit QF of exact IJG tables", Counter(r["qf_ijg_fit"] for r in rows if r["ijg_exact"] == "1"), 12)
show("luma DC quant", Counter(r["luma_dc"] for r in rows), 10)
show("subsampling", Counter(r["subsampling"] for r in rows))
print(f"progressive {sum(r['progressive'] == '1' for r in rows)}, MPF {sum(r['mpf'] == '1' for r in rows)}, "
      f"HDR gain map {sum(r['hdr_gainmap'] == '1' for r in rows)}")
show("ICC", Counter(r["icc"] or "none" for r in rows), 10)
show("capture year", Counter(r["dto_year"] or "n/a" for r in rows), 30)
show("title flags", Counter(r["title_flag"] for r in rows if r["title_flag"]))
show("overlap with old set", Counter(r["old_overlap"] or "none" for r in rows))


def clean(r):
    return (r["edit_any"] == "0" and r["size_check"].split(":")[0] in ("match", "match-rotated", "absent")
            and r["dims_mod"] != "odd" and not r["title_flag"])


print("\n## subsampling x edit trace")
for k in ("0", "1"):
    print(f"  edit_any={k}: {dict(Counter(r['subsampling'] for r in rows if r['edit_any'] == k))}")
print("## QF bands x edit trace")
for k in ("0", "1"):
    sub = [float(r["qf_ijg_fit"]) for r in rows if r["edit_any"] == k]
    if not sub:
        print(f"  edit_any={k}: n 0")
        continue
    print(f"  edit_any={k}: n {len(sub)}, median {st.median(sub):.0f}, QF 100 {sum(x == 100 for x in sub)}, "
          f"<= 97 {sum(x <= 97 for x in sub)}")
print(f"## odd dims among edited {sum(r['dims_mod'] == 'odd' for r in rows if r['edit_any'] == '1')}, "
      f"among no-trace {sum(r['dims_mod'] == 'odd' for r in rows if r['edit_any'] == '0')}")
cl = [r for r in rows if clean(r)]
print(f"\n## 'camera-original-looking' (no edit trace, size consistent, dims not odd, no title flag): {pct(len(cl), N)}")
print(f"   of which EXIF size present and matching: {sum(r['size_check'].startswith('match') for r in cl)}")
for dev in ("phone", "camera", "drone", "action"):
    sub = [r for r in cl if r["device"] == dev]
    if sub:
        qq = [float(r["qf_ijg_fit"]) for r in sub]
        print(f"   {dev}: {len(sub)}, QF median {st.median(qq):.1f}, models {len({r['model_key'] for r in sub})}, "
              f"subsampling {dict(Counter(r['subsampling'] for r in sub))}, "
              f"QF {dict(sorted(Counter(int(x) for x in qq).items()))}")
print("   clean models: " + ", ".join(f"{k} {v}" for k, v in Counter(r["model_key"] for r in cl).most_common()))
print(f"   clean capture years >= 2015: {sum((r['dto_year'] or '0') >= '2015' for r in cl)}")
ph = [r for r in rows if r["device"] == "phone"]
if ph:
    print(f"\n## phones (all {len(ph)}): edit_any {sum(r['edit_any'] == '1' for r in ph)}, QF median "
          f"{st.median(float(r['qf_ijg_fit']) for r in ph):.1f}, subsampling {Counter(r['subsampling'] for r in ph)}")
cam = [r for r in rows if r["device"] == "camera"]
if cam:
    print(f"## cameras (all {len(cam)}): edit_any {sum(r['edit_any'] == '1' for r in cam)}, QF median "
          f"{st.median(float(r['qf_ijg_fit']) for r in cam):.1f}")
