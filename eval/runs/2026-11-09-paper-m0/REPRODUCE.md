# Reproducing the paper's measurements

This directory and its two siblings (`../2026-11-15-paper-srnet/`, `../2026-11-27-paper-jin/`) hold
the code of the measurement campaign behind the paper: the generators of the stego and cover sets,
the job queues, the detector and statistics scripts, the patches of the measurement builds and the
manifests. Each script's header says what it does, what it reads and how to run it; the queue
scripts are the exact command record (every job's command line, arguments and order). The block
labels in the headers (M0, M1, …) are the campaign's (table in §5).

## 1. What is here, and what is not

| path | content |
|---|---|
| `scripts/` | generators, queues, features, detectors and statistics (all blocks except the CNN training) |
| `knobs/` | patches of the measurement builds (§3) |
| `tools/` | sources of `frame_size` (frame length search) and `idct_parity` (a check), with their `Cargo.lock` |
| `manifests/` | SHA-256 of the inputs (`inputs.tsv`, `inputs_files_*.sha256`), of every stego and cover set (`sets.tsv`), of the builds, weights and reference archives (`tools.tsv`), of the SRNet checkpoints and score files (`srnet_runs.tsv`); the photo manifests (`photos*.tsv`, `photos_*.json`, `photos_files_*.sha256`); the Python packages (`pip-freeze.txt`); the machine (`system.txt`) |
| `cover1500.txt` | the 1,500 BOSSbase names of the first block |
| `../2026-11-15-paper-srnet/` | SRNet: `scripts/` and the fixed split `split/boss10k_srnet_split.json` |
| `../2026-11-27-paper-jin/` | JIN-SRNet: `scripts/` |

Not in the repository:
- **Result files and per-image scores** (the `results/*.json` the scripts write, the feature
  detectors' per-image scores, the SRNet and JIN-SRNet per-run outputs) are in the paper's data
  record. The table and statistics scripts read them from the paths their headers name.
- **The run notes** (READMEs, result write-ups, operation notes) are not part of the repository.
  Where a header cites one (for example `RESULTS.md §8.4` or README "P1"), it refers to those notes.
- **Stego and cover sets, features and checkpoints** (over 180 GB): regenerate them (§5);
  `manifests/` verifies them.
- **Datasets**: `eval/REPRO_DATASETS.md`.

## 2. Paths

The scripts and manifests carry the original machine's absolute paths. No environment variable or
config file sets them: edit the path constants at the top of each script before running it.
- `C`: the campaign's scratch directory (`/Volumes/EXTDISK/tmp/phasm-marketing/campaign`), with
  sets, features, builds (`p1/`, `abl/` to `abl5/`, `m6/`, `tools/`), logs and
  queue marks.
- `EVAL`, `DATA`, `RUN`, `PY`: this repository's `eval/` directory, its `data/`, this run
  directory and the Python of `eval/.venv` (under `/Volumes/EXTDISK/phasm-stego/phasm/`).
- `COV1500` (first block): a directory holding the BOSSbase QF75 covers named in `cover1500.txt`;
  `BOSSBASE_PGM` (`prep_m2.py`): the extracted BOSSbase PGMs.

`grep -rn /Volumes scripts ../*/scripts` lists every one. The paths in `manifests/*.tsv` are labels;
the digests do not depend on them.

## 3. Builds

All Rust builds use rustc 1.99.1 (58cf8f9c3 2026-10-13), the pin of the repository's
`rust-toolchain.toml`. Full SHA-256: `manifests/tools.tsv`.

| build | recipe | SHA-256 |
|---|---|---|
| first build (phasm 0.6.0) | `git archive v0.6.0` of this repository (commit `e200bcf9`), `cargo build --release -p phasm-cli --locked` | `69b5501e…0722` |
| ablation switches | first build + `knobs-v0.6.0.patch` | `cea1b220…5883` |
| guard switches | ablation tree + `knobs-m2-guard.patch` (also `--example guard_count`) | `f243906f…c0d1` |
| mask switch | guard tree + `knobs-m9-nodummywet.patch` | `19153f41…269a` |
| constraint-height switch | mask-switch tree + `knobs-m7-hsweep.patch` (also `--example cost_dump`) | `8faf5ce7…4b1e` |
| white-box coercer | mask-switch tree + `knobs-m4-coercer.patch` (`examples/coercer_view.rs`) | — |
| later build (phasm 0.10.0) | `cargo build --release -p phasm-cli`; core and CLI sources identical to this repository's commit `d23f55d5` (its `Cargo.lock` differs only in the optional AV1 encoder, which this build does not compile) | `e4291307…de4d` |
| later build, cover dump | later build + `knobs-m6-dumpcover.patch` | `2377ca03…fdfe` |
| `frame_size` | `tools/frame_size` against the first build's sources (`path` in its `Cargo.toml`) | `eb833347…93c2` |
| cover writer | the first build's `examples/deep_cover_writer.rs` | `852731db…a3fe` |
| `idct_parity` | `tools/idct_parity` (a check, no output used) | — |

- Apply the patches from the source tree's root: `patch -p8` for `knobs-v0.6.0`, `-m2-guard`,
  `-m9-nodummywet` and `-m4-coercer` (they carry absolute paths), `patch -p2` for `-m7-hsweep` and
  `-m6-dumpcover`.
- Without their environment variables the ablation, guard, mask and constraint-height builds write
  the same bytes as the first build. The later build writes the same bytes as the first on BOSSbase
  covers and on the camera JPEGs.

**Python:** 3.12.11 in `eval/.venv`; exact packages in `manifests/pip-freeze.txt` (among them torch
2.11.0, numpy 2.4.4, scikit-learn 1.8.0, xgboost 2.1.4, conseal 2025.11, jpeglib 1.0.2, Pillow
11.3.0). `eval/pyproject.toml` and `uv.lock` give ranges; the freeze is what ran.

**Third-party code and weights:**
- SRNet model: `https://github.com/albblgb/Deep-Steganalysis` at commit
  `1a5b8f88ce3c928e44ca22ad66010d23cd4a1262`, cloned to `eval/third_party/Deep-Steganalysis`.
- JIN-SRNet starting weights: the JIN authors' `epoch=56_val_wAUC=0.8921.pt`
  (`https://janbutora.github.io/downloads/`), SHA-256 in `tools.tsv`. Not redistributed: their
  authors state no licence.
- J-UNIWARD and UERD simulators: conseal 2025.11 (`JUNIWARD_FIX_OFF_BY_ONE`).
- DCTR, GFR and SCA-GFR: our ports (`scripts/rich_jpeg_features.py`) of the DDE Lab MATLAB code.
  The reference archives are not redistributed; their SHA-256 are in `tools.tsv`.

**Machine:** Apple M3 Max, 16 cores, 48 GB, macOS 27.2.1; the CNNs ran on the GPU through PyTorch's
MPS backend (`manifests/system.txt`). Jobs ran at low priority next to other work, so durations
named in the scripts are not benchmarks.

## 4. Inputs

- **BOSSbase 1.01:** archive SHA-256 and sources in `eval/REPRO_DATASETS.md`. The JPEG covers
  (`eval/data/bossbase/jpeg_qf75`, `jpeg_qf95`, 10,000 each) come from the PGMs through
  `eval/prep/encode_jpeg.py` (Pillow, `quality=q, subsampling=0, optimize=False`); Pillow 11.3.0
  with libjpeg-turbo 3.1.1 regenerates them byte for byte (checked on 30 images per QF). Digests:
  `manifests/inputs.tsv`, per file `manifests/inputs_files_jpeg_qf{75,95}.sha256`.
- **ALASKA-2:** the grayscale QF75 slice, `eval/REPRO_DATASETS.md` §2.1.
- **CNN split** (`../2026-11-15-paper-srnet/scripts/make_split.py`): every BOSSbase name except
  5906.jpg, sorted by sha256(name): 4,000 train, 1,000 validation, 4,800 test, 199 spare.
- **Precovers for side information:** `scripts/prep_m2.py`; digests in `inputs.tsv`, the raw PGMs
  per file in `inputs_files_m2_boss-pgm.sha256`.
- **Camera JPEGs and large photos** (Wikimedia Commons; 600 camera JPEGs and 1,000 photos of at
  least 8 MP): `scripts/fetch_*_photos.py`, checked by `audit_photos.py` and `dhash_overlap.py`.
  `manifests/photos_*.json` give each photo's page, author, licence and SHA-1; `photos.tsv` and
  `photos_files_*.sha256` the digests.

## 5. Blocks

Fixed for every set: `PHASM_DETERMINISTIC_SEED=2026`; the passphrase `phasm-paper-campaign` (except
the random-key check: one passphrase per image); messages from sha256(name | p | seed | attempt);
simulator seeds from sha256(arm | name | code | seed), seed 2026.

| block | topic | sets | features and detectors | statistics |
|---|---|---|---|---|
| M0, 10k | one message: feature detectors, coding loss | `gen_sets_1500.sh`, `gen_sets_10k.sh` (`gen_exact.py`); `queue_sim.py` (`gen_sim_exact.py`), `queue_dmatch.py` (`gen_sim_dmatch.py`) | `queue_night.py`, `queue_10k.py`, `queue_rich.py` (`hist_features.py`, `rich_jpeg_features.py`, `kodovsky_ensemble.py`, `detect.py`); `queue_dsub_rerun.py` | `campaign_stats.py`, `paper_ci.py`, `ci_check.py` |
| M1 | CNNs | the 10k sets | `queue_srnet.py` → `train_srnet_campaign.py`, `rescore_logits.py`; `queue_jin.py`, `queue_jin_qf95.py` → `train_jin_campaign.py` | `srnet_stats.py --seeds 42,43,44`, `jin_stats.py` |
| random key | one passphrase per image | `gen_randomkey_set.sh` | `run_randomkey_check.sh` | `randomkey_*.py` |
| M2 | side information | `prep_m2.py`, `gen_sets_m2.sh` | `queue_m2.py`, `queue_m2qf.py`; SRNet jobs of `queue_srnet.py` | `m2_tables.py`, `m2qf_tables.py`, `m2_srnet_stats.py` |
| M3 | shadow messages, outsider | `gen_sets_m3.sh` (`gen_shadow_exact.py`) | `queue_m3.py`, `m3_changes.py`; SRNet jobs | `detect.py`, `m3_srnet_stats.py` |
| M4 | shadow messages, coercer | `gen_sets_m4.sh` | `queue_m4.py`, `run_m4_dctrgfr.py`, `m4_quant.py`, `m4_changerate.py`, `m4_whitebox_run.sh`; `run_jin_m4_count.sh` | `analyze_m4_whitebox.py`, `m3m4_tail_stats.py` |
| M5 | other covers, mismatch | `gen_sets_qf95.sh`, `gen_sets_qf95_cl.sh`, `run_m5.sh` | `queue_qf95.py`, `queue_qf95_cl.py`, `cross_detect.py`, `m5_cnn_score.py` | `qf95_tables.py`, `qf95cl_tables.py` |
| M6 | camera JPEGs | `run_m6_sets.sh` (`m6_gen.py`), `run_m6_sqrt.sh` (`m6_sqrt_gen.py`), `run_m6_q100.sh` | `m6_tiles.py`, `m6_folds.py`, `queue_m6_jin.py`, `m6_score.py`, `m6_rjca.py` | `m6_stats.py`, `m6_sqrt_table.py`, `f8_capacity.py` |
| M7 | design ablations | `run_m7_cpu.sh`, `run_juni_ac.sh` | `m7_reprice.py`, `m7_reprice_10k.py`; SRNet jobs | `m7_srnet_stats.py` |
| M9 | side channels | `run_m9.sh` (`m9_covers.py`) | — | `m9_stats.py` |

Every queue skips finished jobs by its marks, and per-image feature files are skipped on a rerun, so
a stopped block resumes where it stopped (`scripts/resume_campaign.sh`).

## 6. What reproduces exactly

- **Stego sets: byte for byte.** The coder is deterministic under the fixed seed and passphrase,
  and the simulators are seeded per image. `manifests/sets.tsv` holds a content digest per set
  directory (method in `scripts/manifest.py`): a regenerated set is identical exactly when its
  digest matches.
- **Features:** deterministic numpy code. Bitwise identity on another machine (BLAS, FFT) is not
  checked; the detectors are insensitive to last-bit differences.
- **Feature detectors: seeded.** Folds sha256(name | seed) % 5; seeds 2026, 12345, 99; ensemble
  subspaces `default_rng(seed · 10 + fold)`; XGBoost `random_state = seed + fold`; the bootstrap a
  seeded `default_rng`. The same features and library versions give the same result file.
- **CNNs: seeded but not bit-exact.** Init and data order follow the seed (the shuffle of epoch e
  uses `seed · 1000 + e`, so a resumed run sees the order of an uninterrupted one), but MPS kernels
  are not deterministic: a retrained network differs in the last digits, which the three SRNet seeds
  measure. Scoring a stored checkpoint is deterministic; `manifests/srnet_runs.tsv` holds the
  SHA-256 of every `best.pt` and score file.
- **`srnet_stats.py`:** one `default_rng(7)` serves all runs in loop order, so the bootstrap CIs
  depend on the `--seeds` list; point values do not.

## 7. Verify a rebuild

1. Check the archives against `eval/REPRO_DATASETS.md`; regenerate the covers and compare with
   `manifests/inputs.tsv` (per file: `shasum -a 256 -c` on the `.sha256` lists).
2. Build the binaries (§3) and compare with `manifests/tools.tsv`.
3. Regenerate a set with its generator and compare its digest with `manifests/sets.tsv`
   (`python scripts/manifest.py --only sets` writes the digests of the current scratch).
4. Rerun a detector on the same features: the result file must equal the one in the data record.
5. CNNs: rescore a checkpoint with `rescore_logits.py` and compare with the data record's
   `test_logits.json`; compare a retrained network with the seed spread, not the digits.

## Coder-efficiency, constraint-height and cost-check scripts

`scripts/g3_coder_eff.py`, `g4_subset.py`, `g4_hsweep.py`, `g4_analyze.py`, `g5a_layers.py` and
`g5c_costs.py` produced the coder-efficiency figure, the constraint-height sweep, the layer balance
and the rounded-cost check. They were run from a separate scratch directory; their path constants
name it, so set them as for the other scripts. Their outputs are in the paper's data record.
