"""G5(a): layer balance and direction at 10k (plan M7 'Layer balance and direction', §1.5 traps).
Per image, from the cover and stego luma DCT (jpeglib), the v3-frame (KEYLESS) counts of the
2026-11-03 probe `sets_stats` (eval/runs/2026-11-03-ghost-v31/scripts/v31_probe.rs): layer-1 type
= even up + odd down (a change inside a fixed pair {2k, 2k+1}), layer-2 type = even down + odd up;
asymmetry A = (L1 - L2) / changes; and the 0 -> +1 vs 0 -> -1 asymmetry Z = (z_up - z_dn) / (z_up + z_dn).
KEY frame: from the encoder's stats (changes2 = P2 flips under the keyed pairs = layer-2 type in the
key frame), checked against the M4 white-box oracle columns (or_typeA / or_typeB, computed from the
images with the decoded pair bits s) at 0.10.
Reported as in 11-03 RESULTS §1: mean +- SE over images, share of images > 0."""
import csv, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

C = Path("/Volumes/EXTDISK/tmp/phasm-marketing/campaign")
S = C / "sets/boss75-10k"
COV = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
RUN = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0")
OUTD = Path("/Volumes/EXTDISK/tmp/phasm-marketing/gaps/g5a")
SETS = [("phasm", "p0500"), ("phasm", "p1000"), ("phasm", "p2000"), ("nopair", "p2000"), ("nomix", "p2000"),
        ("rclamp", "p2000"), ("round", "p2000")]


def load(p):
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def work(name):
    import jpeglib
    c = jpeglib.read_dct(str(COV / f"{name}.jpg")).Y.astype(np.int32)
    ac = np.ones((8, 8), bool); ac[0, 0] = False
    out = []
    for arm, code in SETS:
        p = S / arm / code / f"{name}.jpg"
        if not p.exists():
            out.append(None); continue
        s = jpeglib.read_dct(str(p)).Y.astype(np.int32)
        d = s - c
        dc_changes = int(np.count_nonzero(d[..., 0, 0]))
        m = (d != 0) & ac[None, None]
        cv, dv = c[m], d[m]
        big = int(np.count_nonzero(np.abs(dv) != 1))
        even = (cv & 1) == 0
        up = dv > 0
        e_up, e_dn = int(np.sum(even & up)), int(np.sum(even & ~up))
        o_up, o_dn = int(np.sum(~even & up)), int(np.sum(~even & ~up))
        z = cv == 0
        z_up, z_dn = int(np.sum(z & up)), int(np.sum(z & ~up))
        out.append((e_up, e_dn, o_up, o_dn, z_up, z_dn, big, dc_changes))
    return name, out


def ms(v):
    v = np.asarray(v, float)
    return {"n": int(len(v)), "mean": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(len(v))),
            "share_gt0": float(np.mean(v > 0)), "median": float(np.median(v))}


if __name__ == "__main__":
    OUTD.mkdir(parents=True, exist_ok=True)
    names = sorted({r["name"] for r in load(S / "phasm/stats_p0500.tsv")} | {r["name"] for r in load(S / "phasm/stats_p2000.tsv")}, key=int)
    rows = {}
    with ProcessPoolExecutor(2) as ex:
        for name, out in ex.map(work, names, chunksize=32):
            rows[name] = out
    with open(OUTD / "per_image_keyless.tsv", "w") as f:
        f.write("arm\tcode\tname\te_up\te_dn\to_up\to_dn\tz_up\tz_dn\tbig\tdc\n")
        for name in names:
            for (arm, code), o in zip(SETS, rows[name]):
                if o is not None:
                    f.write(f"{arm}\t{code}\t{name}\t" + "\t".join(map(str, o)) + "\n")
    res = {"keyless": {}, "key_frame_from_stats": {}, "checks": {}}
    for j, (arm, code) in enumerate(SETS):
        A, Z, tot, big, dc = [], [], 0, 0, 0
        for name in names:
            o = rows[name][j]
            if o is None:
                continue
            e_up, e_dn, o_up, o_dn, z_up, z_dn, b, d = o
            ch = e_up + e_dn + o_up + o_dn
            A.append(((e_up + o_dn) - (e_dn + o_up)) / max(ch, 1))
            if z_up + z_dn > 0:
                Z.append((z_up - z_dn) / (z_up + z_dn))
            tot += ch; big += b; dc += d
        res["keyless"][f"{arm}/{code}"] = {"L1minusL2_share": ms(A), "zero_up_vs_down": ms(Z),
                                           "changes_total": tot, "changes_not_pm1": big, "dc_changes": dc}
    # key frame from the encoder's stats, every payload of the release + the 0.20 arms
    for arm, codes in [("phasm", ["empty", "p0200", "p0500", "p1000", "p1500", "p2000", "p3000", "p4000"]),
                       ("nopair", ["p2000"]), ("nomix", ["p2000"]), ("rclamp", ["p2000"]), ("round", ["p2000"])]:
        for code in codes:
            st = load(S / arm / f"stats_{code}.tsv")
            ch = np.array([float(r["changes"]) for r in st]); c2 = np.array([float(r["changes2"]) for r in st])
            res["key_frame_from_stats"][f"{arm}/{code}"] = {"L1minusL2_share": ms((ch - 2 * c2) / np.maximum(ch, 1)),
                                                             "layer2_share_pooled": float(c2.sum() / ch.sum())}
    # check: encoder changes2 == key-frame layer-2 type from the images (M4 white-box oracle, sh0 = release p1000)
    wb = {r["name"]: r for r in load(C / "m4_whitebox/full/per_image/sh0.tsv")}
    st = {r["name"]: r for r in load(S / "phasm/stats_p1000.tsv")}
    both = [n for n in st if n in wb and wb[n]["or_typeB"] not in ("NA", "")]
    eq2 = sum(int(wb[n]["or_typeB"]) == int(st[n]["changes2"]) for n in both)
    eqc = sum(int(wb[n]["or_changes"]) == int(st[n]["changes"]) for n in both)
    oth = sum(int(wb[n]["or_other"]) for n in both)
    res["checks"]["whitebox_p1000_changes2_eq_or_typeB"] = f"{eq2}/{len(both)}"
    res["checks"]["whitebox_p1000_changes_eq_or_changes"] = f"{eqc}/{len(both)}"
    res["checks"]["whitebox_p1000_or_other_total"] = oth
    # check: keyless changes from the images == encoder's changes
    for j, (arm, code) in enumerate(SETS):
        stt = {r["name"]: int(r["changes"]) for r in load(S / arm / f"stats_{code}.tsv")}
        ok = sum(1 for n in names if rows[n][j] is not None and sum(rows[n][j][:4]) == stt.get(n, -1))
        res["checks"][f"image_changes_eq_stats_{arm}/{code}"] = f"{ok}/{sum(1 for n in names if rows[n][j] is not None)}"
    (OUTD / "g5a_layers.json").write_text(json.dumps(res, indent=1))
    for k, v in res["keyless"].items():
        a, z = v["L1minusL2_share"], v["zero_up_vs_down"]
        print(f"keyless {k:14} n={a['n']} A={a['mean']:+.4f}±{a['se']:.4f} >0 {a['share_gt0']:.1%} | Z={z['mean']:+.4f}±{z['se']:.4f} >0 {z['share_gt0']:.1%} | not±1 {v['changes_not_pm1']} dc {v['dc_changes']}")
    for k, v in res["key_frame_from_stats"].items():
        a = v["L1minusL2_share"]
        print(f"key     {k:14} n={a['n']} A={a['mean']:+.4f}±{a['se']:.4f} >0 {a['share_gt0']:.1%} L2 share {v['layer2_share_pooled']:.4f}")
    print(res["checks"])
