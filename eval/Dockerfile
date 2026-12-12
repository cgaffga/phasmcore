# Reproduction image for the Phasm paper (paper v3.1).
#
# Purpose: regenerate the paper's stego images byte for byte with the phasm
# command-line tool, and run its evaluation scripts (eval/: dataset
# preparation, detectors, statistics). The image holds:
#   - Rust at the version rust-toolchain.toml pins (1.99.1) and the phasm CLI,
#     built from this tree with `cargo build --release -p phasm-cli --locked`
#     (default features: image steganography only, see PATENT SAFETY below);
#   - a build gate: the bit-exact pin tests tests/paper_pins.rs (the current
#     embedding) and tests/cross_platform.rs (deterministic math, PRNG), with
#     and without the `parallel` feature the CLI uses. A build whose pins
#     differ fails;
#   - Python 3.12 with the locked evaluation environment (eval/pyproject.toml,
#     eval/uv.lock, `uv sync --frozen`): PyTorch (CPU), conseal, jpeglib,
#     scikit-learn, xgboost, scipy, Pillow and the rest of the lock;
#   - p7zip, to unpack the BOSSbase 1.01 archive;
#   - PHASM_DETERMINISTIC_SEED=2026, the paper's fixed salt and nonce (see the
#     end of this file).
#
# Not in the image: datasets (BOSSbase, ALASKA-2; eval/REPRO_DATASETS.md),
# cover and stego sets, model checkpoints. Mount them from the host.
#
# Build context = the root of the phasmcore repository:
#   docker buildx build --platform linux/amd64 -f eval/Dockerfile \
#     -t phasm-repro:paper-v3.1 --load .
#
# Run with a host data directory:
#   docker run --rm -it -v "$PWD/data:/work/eval/data" phasm-repro:paper-v3.1
#
# Inside the container:
#   phasm --version
#   cargo test --release --locked --test paper_pins   # re-run the pins
#   cd eval && python scripts/<script>.py             # the eval venv is on PATH

# ===========================================================
# PATENT SAFETY (H.264, Via LA AVC pool)
# ===========================================================
# The phasm CLI in this image is built with default features only, like the
# published release binary. Every video code path (H.264 and AV1 stego, the
# OpenH264, dav1d and libaom bindings, the rav1e encoder) sits behind opt-in
# Cargo features (`video`, `h264-decoder`, `h264-encoder`, `av1-decoder`,
# `av1-encoder`, `photo-encoder`), all off here. The build below checks that
# no codec binding is in the CLI's dependency tree and that the CLI has no
# video subcommand.
#
# DO NOT add any of these features to the cargo commands below: the image
# must not contain an H.264 encoder. Video reproduction, if ever needed, is
# built from source with explicit features, not in this image.
# ===========================================================

# linux/amd64: most readers run x86_64, and it is the platform of the CI
# runners. On Apple silicon the build runs under emulation (Rosetta).
# Python 3.12.11 is the version the paper's evaluation ran on.
FROM --platform=linux/amd64 python:3.12.11-slim-bookworm

LABEL org.opencontainers.image.title="phasm-repro"
LABEL org.opencontainers.image.description="Phasm paper reproduction: the phasm CLI (image steganography only) and the evaluation environment"
LABEL org.opencontainers.image.licenses="GPL-3.0-only"
LABEL org.opencontainers.image.source="https://github.com/cgaffga/phasmcore"

# bash with pipefail for every RUN: a failing command inside a pipeline fails
# the build.
SHELL ["/bin/bash", "-euo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CARGO_TERM_COLOR=never

# ----------------------------------------------------------------
# System packages
# ----------------------------------------------------------------
# build-essential, pkg-config: C compiler and linker for Rust build scripts
#                              and any Python package built from source
# libjpeg-dev:                 headers for a Pillow source build (the locked
#                              wheels bundle their own libjpeg-turbo)
# p7zip-full:                  unpacks BOSSbase_1.01.7z
# ca-certificates, curl, git:  rustup installer, optional repository clones
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        git \
        libjpeg-dev \
        p7zip-full \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# ----------------------------------------------------------------
# Rust: rustup without a default toolchain; rust-toolchain.toml picks it
# ----------------------------------------------------------------
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --default-toolchain none --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /work

# The toolchain pin first, so the toolchain download is its own cached layer
# (and an unsatisfiable pin fails here, not halfway through the build).
COPY rust-toolchain.toml ./
RUN cargo --version && rustc --version

# ----------------------------------------------------------------
# Rust sources
# ----------------------------------------------------------------
COPY Cargo.toml Cargo.lock LICENSE THIRD_PARTY_LICENSES README.md BUILDING.md ./
COPY src/ ./src/
COPY cli/ ./cli/
COPY examples/ ./examples/
COPY tests/ ./tests/
COPY test-vectors/ ./test-vectors/
# The other workspace members (Cargo.toml [workspace] members). The CLI does
# not build them (their features are off), but cargo reads their manifests to
# load the workspace. Their C sources (the vendor/ submodules) are not needed
# and not copied.
COPY openh264-sys/ ./openh264-sys/
COPY dav1d-sys/ ./dav1d-sys/
COPY aom-sys/ ./aom-sys/

# ----------------------------------------------------------------
# The phasm CLI: DEFAULT FEATURES ONLY (see PATENT SAFETY)
# ----------------------------------------------------------------
RUN cargo build --release --locked -p phasm-cli \
    && install -m 0755 target/release/phasm /usr/local/bin/phasm \
    && phasm --version

# Patent-safety check: no codec binding or AV1 encoder in the CLI's
# dependency tree, no video subcommand in the CLI.
RUN cargo tree --locked -p phasm-cli -e normal --prefix none > /tmp/cli-deps.txt \
    && if grep -E '^(core-(openh264|dav1d|aom)-sys|rav1e) ' /tmp/cli-deps.txt; then \
           echo "ERROR: a video codec is in the CLI build" >&2; exit 1; fi \
    && phasm --help > /tmp/cli-help.txt \
    && if grep -E '^ *video-' /tmp/cli-help.txt; then \
           echo "ERROR: the CLI has video subcommands" >&2; exit 1; fi \
    && rm /tmp/cli-deps.txt /tmp/cli-help.txt

# ----------------------------------------------------------------
# Build gate: the bit-exact pins
# ----------------------------------------------------------------
# tests/paper_pins.rs pins the current embedding (costs, keyed order, codes,
# trellis, cover writer, full encodes); tests/cross_platform.rs pins the
# deterministic math and the PRNG. Run without and with `parallel` (the CLI
# above is built with it). Any failing pin fails the build.
RUN cargo test --release --locked --test paper_pins --test cross_platform \
    && cargo test --release --locked --features parallel --test paper_pins --test cross_platform

# ----------------------------------------------------------------
# Python evaluation environment
# ----------------------------------------------------------------
# uv at the version that wrote eval/uv.lock, from Astral's image. The
# interpreter is the image's Python (no download).
COPY --from=ghcr.io/astral-sh/uv:0.8.22 /uv /uvx /usr/local/bin/
ENV UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON_PREFERENCE=only-system \
    UV_LINK_MODE=copy

# Dependencies first (cached between source changes), then the project.
# Extra `classifier` = scikit-learn and xgboost. Not installed: the `notebook`
# and `tf-inference` extras and the dev group.
COPY eval/pyproject.toml eval/uv.lock eval/README.md ./eval/
RUN cd eval && uv sync --frozen --no-dev --extra classifier --no-install-project

COPY eval/scripts/   ./eval/scripts/
COPY eval/detectors/ ./eval/detectors/
COPY eval/prep/      ./eval/prep/
COPY eval/REPRO_DATASETS.md eval/.gitignore ./eval/
COPY eval/runs/REPRO.md ./eval/runs/REPRO.md
COPY eval/bin/MANIFEST.md ./eval/bin/MANIFEST.md
RUN cd eval && uv sync --frozen --no-dev --extra classifier

# The eval venv is the default Python; `uv run` uses it as it is.
ENV VIRTUAL_ENV=/work/eval/.venv \
    PATH="/work/eval/.venv/bin:${PATH}" \
    UV_NO_SYNC=1

# Import the heavy packages, so that a broken environment fails the build.
RUN python -c "import importlib.metadata as md, torch, torchvision, numpy, scipy, sklearn, xgboost, PIL, conseal, jpeglib; \
print(', '.join(f'{p} {md.version(p)}' for p in ('torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn', \
'xgboost', 'pillow', 'conseal', 'jpeglib')))"

# ----------------------------------------------------------------
# The paper's deterministic encodes
# ----------------------------------------------------------------
# Every encode of the paper ran with PHASM_DETERMINISTIC_SEED=2026, which
# fixes the salt and the nonce, so the same cover, message and passphrase
# give the same bytes. With it set, `phasm encode` here regenerates the
# paper's stego images byte for byte. It also gives every encode the same
# salt and nonce: this image is for reproduction only, never for hiding real
# messages.
ENV PHASM_DETERMINISTIC_SEED=2026

# A plain (non-login) shell: a login shell would reset PATH from /etc/profile.
ENTRYPOINT ["/bin/bash"]
