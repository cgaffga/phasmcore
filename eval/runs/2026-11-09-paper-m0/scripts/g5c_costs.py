"""G5(c): per-decile cost cross-check (plan M7 'Cost cross-check'). Core's own Ghost cost map
(examples/cost_dump of the abl5 knob tree = v0.6.0 core: dense_ac_costs, what the v3.1 encoder plans
with) against conseal 2025.11 J-UNIWARD (JUNIWARD_FIX_OFF_BY_ONE, compute_cost before the wet/boundary
adjustment) on the two cost inputs of the campaign's comparison arms:
  juni-same: the unrounded, unclamped decompression (gen_sim_exact.unrounded_spatial)
  juni-pub : the rounded, clamped 8-bit decompression (jpeglib.read_spatial)
Per image, Y AC coefficients only: deciles of the conseal cost, the median (and p10/p90) of the ratio
core / conseal in each decile; reported as the median over images. Plus the global max relative error.
Usage: g5c_costs.py <core cost dir> <names file> <n>"""
import sys, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

sys.path.insert(0, "/Volumes/EXTDISK/phasm-stego/phasm/eval/runs/2026-11-09-paper-m0/scripts")
COV = Path("/Volumes/EXTDISK/phasm-stego/phasm/eval/data/bossbase/jpeg_qf75")
OUT = Path("/Volumes/EXTDISK/tmp/phasm-marketing/gaps/g5c")


def work(args):
    core_dir, name = args
    import jpeglib, conseal as cl
    from conseal.juniward._costmap import compute_cost
    from gen_sim_exact import unrounded_spatial
    jpg = jpeglib.read_dct(str(COV / f"{name}.jpg"))
    y0, qt = jpg.Y, jpg.qt[0]
    bh, bw = y0.shape[:2]
    core = np.fromfile(Path(core_dir) / f"{name}.f32", dtype="<f4").astype(np.float64).reshape(bh, bw, 8, 8)
    xu = unrounded_spatial(y0, qt)
    xr = jpeglib.read_spatial(str(COV / f"{name}.jpg")).spatial[..., 0].astype(np.float64)
    ac = np.ones((bh, bw, 8, 8), bool); ac[..., 0, 0] = False
    res = {}
    for lab, x in (("unrounded", xu), ("rounded", xr)):
        ref = compute_cost(x0=x, qt=qt, dtype=np.float64, implementation=cl.JUNIWARD_FIX_OFF_BY_ONE)
        ok = ac & np.isfinite(ref) & np.isfinite(core) & (ref > 0)
        r, c = ref[ok], core[ok]
        ratio = c / r
        edges = np.percentile(r, np.arange(0, 101, 10))
        dec = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, 9)
        med = [float(np.median(ratio[dec == k])) for k in range(10)]
        p10 = [float(np.percentile(ratio[dec == k], 10)) for k in range(10)]
        p90 = [float(np.percentile(ratio[dec == k], 90)) for k in range(10)]
        res[lab] = {"n_ac": int(ok.sum()), "nonfinite_core": int((ac & ~np.isfinite(core)).sum()),
                    "median": med, "p10": p10, "p90": p90, "max_rel_err": float(np.max(np.abs(ratio - 1))),
                    "ratio_all_median": float(np.median(ratio)), "sum_ratio": float(c.sum() / r.sum())}
    return name, res


if __name__ == "__main__":
    core_dir, names_file, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    names = [ln.strip() for ln in Path(names_file).read_text().split() if ln.strip()][:n]
    with ProcessPoolExecutor(2) as ex:
        per = dict(ex.map(work, [(core_dir, nm) for nm in names]))
    out = {"n_images": len(names), "names_file": names_file, "per_image": per, "summary": {}}
    for lab in ("unrounded", "rounded"):
        M = np.array([per[nm][lab]["median"] for nm in names]); P10 = np.array([per[nm][lab]["p10"] for nm in names])
        P90 = np.array([per[nm][lab]["p90"] for nm in names])
        out["summary"][lab] = {
            "decile_median_of_image_medians": [float(x) for x in np.median(M, axis=0)],
            "decile_median_of_image_p10": [float(x) for x in np.median(P10, axis=0)],
            "decile_median_of_image_p90": [float(x) for x in np.median(P90, axis=0)],
            "max_rel_err_over_images": float(max(per[nm][lab]["max_rel_err"] for nm in names)),
            "median_image_sum_ratio": float(np.median([per[nm][lab]["sum_ratio"] for nm in names])),
            "nonfinite_core_ac_total": int(sum(per[nm][lab]["nonfinite_core"] for nm in names)),
        }
        s = out["summary"][lab]
        print(lab, "median per decile:", " ".join(f"{x:.4f}" for x in s["decile_median_of_image_medians"]))
        print(lab, "p10 per decile:   ", " ".join(f"{x:.4f}" for x in s["decile_median_of_image_p10"]))
        print(lab, "p90 per decile:   ", " ".join(f"{x:.4f}" for x in s["decile_median_of_image_p90"]))
        print(lab, "max rel err", s["max_rel_err_over_images"], "sum ratio", s["median_image_sum_ratio"], "nonfinite", s["nonfinite_core_ac_total"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "g5c_costs.json").write_text(json.dumps(out))
