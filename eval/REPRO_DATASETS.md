# REPRO_DATASETS.md — Dataset integrity manifest

**Purpose.** Pin the SHA-256 of every *source* dataset behind the Phasm
paper, so a reviewer can verify their downloads match what we evaluated.
Closes the W5 action item in `runs/REPRO.md` ("compute SHA256 hash of each
dataset slice and pin it").

**What is pinned here:** the two source cover datasets (BOSSbase 1.01, ALASKA-II
covers) and the grayscale ALASKA-II QF75 slice the current paper version
measures on (§2.1). The BOSSbase JPEG covers' content digests are in
`runs/2026-11-09-paper-m0/manifests/inputs.tsv`. **What is *not*:** the other
derived slices (QF75/QF95 JPEG covers,
J-UNIWARD / Phasm stego, hand-crafted feature tables) — they regenerate
deterministically from the two sources via the `prep/` scripts + the pinned
`phasm` CLI (`bin/MANIFEST.md`) + the pinned Python env (`uv.lock`), inside
`eval/Dockerfile`.

Hashes computed 2026-06-29 on the eval host (`shasum -a 256`); §2.1 on
2026-12-12.

> **Canonical name.** This file is the dataset-hash manifest. The
> `eval/Dockerfile` header comment still points reviewers at
> `anc/DATASET_HASHES.md` — update that reference to `REPRO_DATASETS.md` when
> this lands (single source of truth).

---

## 1. BOSSbase 1.01 — primary grayscale cover source

| Field | Value |
|---|---|
| Archive | `data/bossbase/BOSSbase_1.01.7z` |
| Size | `1,405,584,456` bytes (1.31 GiB) |
| **SHA-256** | `5a772894316953edb440c25d3ccdd54690c377d616604fbedcf910a783248275` |
| Contents | 10,000 grayscale 512×512 PGM covers |
| Source | CTU mirror `http://agents.fel.cvut.cz/stegodata/PGMs.tgz`; Binghamton DDE Lab original `http://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip` |
| Fetch script | `prep/download_bossbase.py` |

**Archive-format caveat (read this).** The SHA above is for the `.7z`
distribution we hold locally. `prep/download_bossbase.py` fetches the
`.tgz`/`.zip` mirrors, which have *different* archive-level SHAs but extract to
the **same 10,000-PGM cover set** — that PGM set is the load-bearing invariant,
not the container format. (`download_bossbase.py` shipped with
`EXPECTED_SHA256 = None`; this manifest supplies the pin for the `.7z` we used.)

**Derived slices used in the paper:** `data/bossbase/jpeg_qf75/` and
`jpeg_qf95/` (10,000 images each), produced from the PGMs by
`prep/encode_jpeg.py` (libjpeg pinned in the Docker image).

**Verify:**
```bash
shasum -a 256 data/bossbase/BOSSbase_1.01.7z
# -> 5a772894316953edb440c25d3ccdd54690c377d616604fbedcf910a783248275
```

---

## 2. ALASKA-II covers — cross-source

### 2.1 Grayscale QF75 slice (current paper version)

| Field | Value |
|---|---|
| Slice | `data/alaska2/jpeg_qf75/` |
| Files | 484 grayscale JPEGs at QF 75 (`00001.jpg` …), 16,686,232 bytes |
| **Content digest** | `5eb4aaaea8c15100fbee952d10cd97d16df11c4bc1fc045a23e26db91a9ee769` |
| Digest method | `dir_digest()` of `runs/2026-11-09-paper-m0/scripts/manifest.py`: SHA-256 over the lines `<file name>  <file SHA-256>\n` of the directory's files, sorted by name (the method of that run's `manifests/sets.tsv` and `inputs.tsv`) |
| Made by | `prep/prepare_alaska_qf75.py` from the colour slice of §2.2: each cover converted to grayscale (Pillow `convert("L")`) and re-encoded once at quality 75, `subsampling=0`, `optimize=False`. Pillow 11.3.0 with libjpeg-turbo 3.1.1 regenerates the files byte for byte (checked 2026-12-12 on 30 random files, 30 / 30). |

**Verify** (run from `eval/data/`):
```bash
cd alaska2/jpeg_qf75 && ls | LC_ALL=C sort | while read f; do
  printf '%s  %s\n' "$f" "$(shasum -a 256 "$f" | cut -d' ' -f1)"; done | shasum -a 256
# -> 5eb4aaaea8c15100fbee952d10cd97d16df11c4bc1fc045a23e26db91a9ee769
```

### 2.2 Colour source slice (pin of the earlier paper version)

The source of §2.1. This pin dates from the earlier paper version and uses a
different digest method (file hashes only, no names), so it is not comparable
with §2.1.

| Field | Value |
|---|---|
| Slice | `data/alaska2/cover/` — the 484-image `Cover/` subset |
| Files | 484 color JPEGs (`00001.jpg` … by Kaggle listing order) |
| **Slice digest** | `355cb1dff478a51e9c0abe85104e935a36803f9b623d0ac1c4977cf1ebaea6aa` |
| Digest method | content-only: `sha256` of the sorted list of per-file `sha256`s (path-independent) |
| Source | Kaggle competition `alaska2-image-steganalysis`, `Cover/` class |
| Fetch script | `prep/download_alaska_covers.py` (needs `~/.kaggle/kaggle.json`) |

**Derived slice:** `data/alaska2/jpeg_qf75/` via `prep/prepare_alaska_qf75.py` (§2.1).

**Verify** (run from `eval/data/`):
```bash
find alaska2/cover -type f -iname '*.jpg' | sort \
  | xargs shasum -a 256 | awk '{print $1}' | shasum -a 256
# -> 355cb1dff478a51e9c0abe85104e935a36803f9b623d0ac1c4977cf1ebaea6aa
```

---

## 3. Out of scope (intentionally not pinned)

- **ImageNet / JIN pretrain** (`data/imagenet/`, `data/jin/`) — the JIN
  experiment (the §6.3 control) uses an ImageNet subset that is not
  redistributable; the JIN backbone reproduces from
  `prep/generate_jin_pretrain.py` against a disclosed substitute corpus (see
  that script and the JIN run's `RESULTS.md`). This applies to the earlier
  paper version; the current one starts from the JIN-SRNet weights the JIN
  authors published (SHA-256 in
  `runs/2026-11-09-paper-m0/manifests/tools.tsv`).
- **Derived stego / feature tables** — regenerate from the §1–2 sources via the
  `prep/generate_*.py` scripts; deterministic given the pinned CLI + Python env.

---

## Document history

- 2026-06-29: Initial manifest — BOSSbase 1.01 `.7z` + ALASKA-II 484-cover
  subset pinned. Supplies the dataset-SHA item in the W5 repro checklist.
- 2026-12-12: §2.1, the grayscale QF75 ALASKA-II slice of the current paper
  version, pinned by content digest; the colour-slice pin marked as the
  earlier version's (§2.2).
