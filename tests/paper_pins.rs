// Copyright (c) 2026 Christoph Gaffga
// SPDX-License-Identifier: GPL-3.0-only
// https://github.com/cgaffga/phasmcore

//! Bit-exact pins of the current image embedding (Ghost v3.1), for the
//! paper's reproducibility artifact (paper v3.1, item R1).
//!
//! Every pin is a SHA-256 over a fixed computation on fixed inputs. The values
//! were recorded on aarch64-apple-darwin (rustc 1.99.1, phasm-core 0.10.0,
//! 2026-12-10) and checked the same day in debug and release, with and
//! without `parallel`, as x86_64-apple-darwin under Rosetta, and in Node 25
//! from both WASM builds. `.github/workflows/paper-pins.yml` runs this file on x86_64
//! and aarch64 Linux, aarch64 macOS and x86_64 Windows, with and without the
//! `parallel` feature, and computes the WASM-reachable pins in Node from the
//! wasm-bridge (SIMD128 and scalar builds). Equal values everywhere = the
//! embedding is bit-exact across those platforms.
//!
//! | pin | what it covers |
//! |---|---|
//! | `PIN_COST_MAP` | J-UNIWARD costs of every Y AC coefficient of the 640x480 cover, as the encoder computes them (separable pass on the unrounded decompressed image) |
//! | `PIN_IDCT_PROBE_JPEG`, `PIN_IDCT_PROBE_COSTS` | the probe fixture, and the same pass on its grid, built to drive every path of the cost pass's f64 IDCT |
//! | `PIN_TRELLIS_KERNEL` | the STC trellis kernel (`trellis_test_hash_hex`: h = 1..10, mixed-width v3.1 codes, wet and zero costs, both schedules) |
//! | `PIN_TRELLIS_COVER` | an h = 9 v3.1-shaped code planned on the cover's own bits and costs in the keyed order |
//! | `PIN_HHAT` | the v3.1 H-hat columns of both layers for one passphrase, every ladder width up to 200 |
//! | `PIN_STRUCTURAL_KEY`, `PIN_KEYED_ORDER`, `PIN_PAIR_BITS` | passphrase -> Argon2id structural key -> keyed embedding order and keyed pair bits |
//! | `PIN_CHACHA_STREAM` | the ChaCha20 stream the keyed shuffle uses (`chacha_stream_test_hash_hex`; the WASM build has its own SIMD128 stream) |
//! | `PIN_COST_KERNEL` | the J-UNIWARD cost kernel on its 8x8-block fixture (`cost_kernel_test_hash_hex`) |
//! | `PIN_DC_PIXELS`, `PIN_DC_COVER` | the synthetic 1920x1200 pixels and the Deep Cover cover JPEG core writes from them (IJG quality 92) |
//! | `PIN_ENCODE_PLAIN` | full Ghost encode of the 640x480 JPEG, fixed salt and nonce, one lane |
//! | `PIN_ENCODE_DEEP_COVER` | full Deep Cover encode (exact side information) of the 1920x1200 cover, two lanes |
//! | `PIN_ENCODE_LIB_CASE` | the inputs of `v31::tests::encode_is_deterministic_and_pinned`; the workflow hands this value to that test as `PHASM_V3_PIN` |
//!
//! Some pins re-state a few lines of core that are not public, and say so:
//! the four v3.1 seed labels (`v31::v31_seeds`), the layer code shape
//! (`v31::LayerShape`) and the pair keystream (`v31::PairKey`).
//! `restated_derivations_match_core_goldens` ties each re-statement to the
//! golden value the lib test `rng_golden_tests::golden_keyed_layouts` computes
//! with the real functions, read from that file's live table at compile time.
//!
//! What this file does not pin directly: the f64 output of the cost pass's
//! IDCT (`cost::uniward::idct_block`, private). The cost pass rounds those
//! samples to f32 before the wavelet filters, so `PIN_IDCT_PROBE_COSTS` sees
//! any IDCT change that reaches the costs (and so the stego), not a last-bit
//! f64 change that the f32 rounding absorbs.
//!
//! The WASM step of the workflow reads the `const` strings and integers of
//! this file (inputs and expected values), so the string constants below stay
//! plain ASCII without quotes or backslashes inside.
//!
//! Re-pin only for an intended change of the embedding (and then the paper's
//! table moves with it): run with `--nocapture`; every check prints
//! `PIN <name> <value>`.

use std::sync::{Mutex, MutexGuard};

use phasm_core::stego::cost::uniward::{
    compute_ac_costs_separable, cost_kernel_test_hash_hex, dense_ac_costs, gather_ac_costs,
};
use phasm_core::stego::rng_compat::WordRng;
use phasm_core::stego::stc::{hhat, trellis};
use phasm_core::stego::{chacha_stream, crypto, frame, permute};
use phasm_core::{
    compressed_payload_size, deep_cover_jpeg, ghost_capacity, ghost_capacity_si, ghost_encode, ghost_encode_si,
    smart_decode, JpegImage, QuantTable,
};
use rand::SeedableRng;
use sha2::{Digest, Sha256};

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// The JPEG cover (640x480, quality 75, 4:2:0; 60 block rows, so the cost
/// pass runs two strips).
const COVER_PLAIN: &str = "test-vectors/image/photo_640x480_q75_420.jpg";
/// The probe grid of `PIN_IDCT_PROBE_COSTS` (built by `idct_probe_jpeg`).
const IDCT_PROBE: &str = "tests/fixtures/paper_pins/idct_probe.jpg";
/// The container of the probe grid (its chroma and headers).
const IDCT_PROBE_BASE: &str = "test-vectors/image/photo_320x240_q75_420.jpg";

const PASS: &str = "phasm paper v3.1 pins";
/// Salt and nonce seed (`PHASM_DETERMINISTIC_SEED`; the WASM test-hooks
/// build's `__test_set_deterministic_seed`).
const SEED: u64 = 42;
const MSG_PLAIN: &str = "Phasm paper v3.1 reproducibility pin. A plain Ghost encode of a 640x480 JPEG cover with a fixed salt and nonce: any change to the costs, the keyed order, the pair bits, the codes, the trellis or the JPEG writer moves this hash.";
/// The Deep Cover message: `CHAIN_BLOCKS_DEEP` SHA-256 blocks in hex, chained
/// from this seed (about 1.5 KB compressed: a frame over 2 x 4096 bits, so
/// the 2.27 M AC positions of the cover split into two lanes).
const MSG_DEEP_SEED: &str = "phasm paper v3.1 deep cover message";
const CHAIN_BLOCKS_DEEP: u64 = 48;
/// Synthetic Deep Cover source (`synthetic_rgb`) and the cover quality (the
/// apps' Ghost quality).
const DC_WIDTH: u64 = 1920;
const DC_HEIGHT: u64 = 1200;
const DC_QUALITY: u64 = 92;

/// `v31::tests::encode_is_deterministic_and_pinned`'s inputs.
const LIB_SEED: u64 = 2026;
const LIB_MSG_UNIT: &str = "pinned message ";
const LIB_MSG_REPEAT: u64 = 40;
const LIB_PASS: &str = "pin";

/// The trellis pin's message: `TRELLIS_BITS` bits of a SHA-256 chain.
const TRELLIS_MSG_SEED: &str = "phasm paper v3.1 trellis message";
const TRELLIS_BITS: usize = 3000;

/// v3.1 wire constants (`v31::V31_STC_H`, `v31::HEADER_BLOCKS`).
const STC_H: usize = 9;
const HEADER_BLOCKS: usize = 48;

// ---------------------------------------------------------------------------
// Pins (aarch64-apple-darwin, rustc 1.99.1, 2026-12-10)
// ---------------------------------------------------------------------------

const PIN_COST_MAP: &str = "1bbd9877e04e38c05ab8ab4d745a462491f7273fc78bfec1375b756099cb1439";
const PIN_IDCT_PROBE_COSTS: &str = "50f47a61a885468bc14c1d363aa7a93c824326e221dc1d47aaf7df59ccec7adc";
const PIN_IDCT_PROBE_JPEG: &str = "840ea56cea7fb803694199cc7e78058b4dc07c586935c0e91e7b74fdbcfeff3c";
const PIN_TRELLIS_KERNEL: &str = "2390518fe2b3f2c1748932a72423fcd1e25d6e0817ed5964521e940fafdf25e8";
const PIN_TRELLIS_COVER: &str = "6092d2dd0b07906fca56b9b58261a4e0f0a5e0df5574266bd1c6139b38bbe169";
const PIN_HHAT: &str = "d2bed7c54d3010df04242e974c0963f707e8106ecb92d4c249492e0dfac7e78b";
const PIN_STRUCTURAL_KEY: &str = "f8b0447498a1ab023568a22271975fceb641a78ae915dd52bffb7bf45e30b5a9";
const PIN_KEYED_ORDER: &str = "2ac8b99b69327efb890e966e8d2d90df08e7be526d9ec481e5fcfbea6c28eb89";
const PIN_PAIR_BITS: &str = "3f2efead5f40b72343673a1ad0c994339780906cce94f7d198d1a2f5604f626d";
const PIN_CHACHA_STREAM: &str = "aa197740aecc5e8f0304f9be3d554e7a09694095c033a94b2288df31698003f8";
const PIN_COST_KERNEL: &str = "14156ec68d394b4b1b92fdcb796faded67ed0e97f957ca22e2b7733e354d44b5";
const PIN_DC_PIXELS: &str = "b767edc65f81724c3c621d707590031632ba69d80967e02c9dd17f68d1508b07";
/// Equals libjpeg-turbo 3.1.4.1 `cjpeg -quality 92` on the same pixels (as a
/// binary PPM), checked 2026-12-10.
const PIN_DC_COVER: &str = "a1e2588030883d6d0b689603b3adfc6362d27a8aebcaf3236a97a47aa1251fdf";
const PIN_ENCODE_PLAIN: &str = "b411b99ceca21250d62fc2d773a2cd8c1a0b1894001d6a4a38f07622c1aad408";
const PIN_ENCODE_DEEP_COVER: &str = "ce3112aafc289f88841fc77dc38e4e49ea2132590c46d2aff3350354d3c7e243";
const PIN_ENCODE_LIB_CASE: &str = "c96209da6dba5f91693c0a7678ca17774252d2fd95e4f59307baa857e7d3cd8e";

/// The source of `rng_golden_tests` (the lib test `golden_keyed_layouts`
/// checks these goldens with the real `v31` functions). Read here, not
/// copied, so the re-statements below are always checked against the live
/// table.
const GOLDEN_SOURCE: &str = include_str!("../src/stego/rng_golden_tests.rs");

/// The golden `("name", "hex")` entry of `GOLDEN_SOURCE` (exactly one).
fn golden(name: &str) -> &'static str {
    let key = format!("(\"{name}\", \"");
    let mut found = GOLDEN_SOURCE.match_indices(&key).map(|(i, _)| {
        let rest = &GOLDEN_SOURCE[i + key.len()..];
        &rest[..rest.find('"').expect("closing quote")]
    });
    let hex = found.next().unwrap_or_else(|| panic!("golden {name} not found in rng_golden_tests.rs"));
    assert!(found.next().is_none(), "golden {name} found twice in rng_golden_tests.rs");
    assert!(hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()), "golden {name}: {hex}");
    hex
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Every test holds this lock: the encode tests set the process-wide
/// `PHASM_DETERMINISTIC_SEED`, and no other test may run meanwhile.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

/// `PHASM_DETERMINISTIC_SEED` while alive (hold [`serial`]).
struct DeterministicSeed;

impl DeterministicSeed {
    fn set(seed: u64) -> Self {
        // SAFETY: every test of this binary holds `SERIAL`.
        unsafe { std::env::set_var("PHASM_DETERMINISTIC_SEED", seed.to_string()) };
        DeterministicSeed
    }
}

impl Drop for DeterministicSeed {
    fn drop(&mut self) {
        // SAFETY: as in `set`.
        unsafe { std::env::remove_var("PHASM_DETERMINISTIC_SEED") };
    }
}

fn read(rel: &str) -> Vec<u8> {
    let path = format!("{}/{rel}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read(&path).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn sha_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hash_u32s(v: impl IntoIterator<Item = u32>) -> String {
    let mut h = Sha256::new();
    for x in v {
        h.update(x.to_le_bytes());
    }
    hex(&h.finalize())
}

/// Collects pin mismatches of one test and reports all of them.
struct Pins {
    test: &'static str,
    bad: Vec<String>,
}

impl Pins {
    fn new(test: &'static str) -> Self {
        Self { test, bad: Vec::new() }
    }

    fn check(&mut self, name: &str, got: &str, want: &str) {
        println!("PIN {name} {got}");
        if got != want {
            self.bad.push(format!("  {name}: got {got}, pinned {want}"));
        }
    }

    fn finish(self) {
        assert!(
            self.bad.is_empty(),
            "{}: bit-exact pin mismatch on {} {} (the embedding's output changed on this \
             platform or build; re-pin only for an intended change):\n{}",
            self.test,
            std::env::consts::ARCH,
            std::env::consts::OS,
            self.bad.join("\n")
        );
    }
}

/// SHA-256 over `(flat index u32 LE, cost f32 bits LE)` of every finite cost:
/// the scheme of the WASM bridge's `__test_cost_positions_hash`.
fn cost_positions_hash(costs: &[f32]) -> String {
    let mut h = Sha256::new();
    for (fi, c) in costs.iter().enumerate().filter(|(_, c)| c.is_finite()) {
        h.update((fi as u32).to_le_bytes());
        h.update(c.to_bits().to_le_bytes());
    }
    hex(&h.finalize())
}

fn luma_qt(img: &JpegImage) -> &QuantTable {
    let id = img.frame_info().components[0].quant_table_id as usize;
    img.quant_table(id).expect("luma quant table")
}

/// `n` SHA-256 blocks chained from `seed`: `b0 = H(seed)`, `b(i+1) = H(b(i))`.
fn sha_chain(seed: &str, n: usize) -> Vec<[u8; 32]> {
    let mut out = Vec::with_capacity(n);
    let mut b: [u8; 32] = Sha256::digest(seed.as_bytes()).into();
    for _ in 0..n {
        out.push(b);
        b = Sha256::digest(b).into();
    }
    out
}

fn msg_deep() -> String {
    sha_chain(MSG_DEEP_SEED, CHAIN_BLOCKS_DEEP as usize).iter().map(|b| hex(b)).collect()
}

/// The first `bits` bits (LSB first per byte) of a SHA-256 chain.
fn chain_bits(seed: &str, bits: usize) -> Vec<u8> {
    let blocks = sha_chain(seed, bits.div_ceil(256));
    (0..bits).map(|i| (blocks[i / 256][(i % 256) / 8] >> (i % 8)) & 1).collect()
}

/// Synthetic RGB source of the Deep Cover pins: gradients with tiles of five
/// noise amplitudes (flat to strongly textured), xorshift32 noise. Integer
/// only; the workflow's Node script computes the same bytes (checked by
/// `PIN_DC_PIXELS`).
fn synthetic_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut s: u32 = 0x2545_F491;
    let mut out = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            let amp: u32 = [0, 2, 6, 18, 40][((x / 48) * 7 + (y / 48) * 3) % 5];
            let base = [x * 255 / (w - 1), y * 255 / (h - 1), (x + y) * 255 / (w + h - 2)];
            for b in base {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                let noise = if amp == 0 { 0 } else { (s % (2 * amp + 1)) as i32 - amp as i32 };
                out.push((b as i32 + noise).clamp(0, 255) as u8);
            }
        }
    }
    out
}

// --- Re-statements of private v3.1 code (tied to the goldens below) --------

/// `v31::V31Seeds`: SHA-256(label || structural key) per domain.
struct Seeds {
    perm: [u8; 32],
    hhat1: [u8; 32],
    hhat2: [u8; 32],
    pair: [u8; 32],
}

impl Seeds {
    fn of(key: &[u8; 64]) -> Self {
        let label = |l: &[u8]| -> [u8; 32] {
            let mut h = Sha256::new();
            h.update(l);
            h.update(key);
            h.finalize().into()
        };
        Self {
            perm: label(b"phasm-ghost-v3/perm\0"),
            hhat1: label(b"phasm-ghost-v3.1/hhat1"),
            hhat2: label(b"phasm-ghost-v3.1/hhat2"),
            pair: label(b"phasm-ghost-v3.1/pair"),
        }
    }
}

/// `v31::order_of_blocks`: every Y AC flat index (`block * 64 + k`, k = 1..63,
/// raster order), shuffled with the public `permute::shuffle_u32`.
fn keyed_order(blocks: usize, perm: &[u8; 32]) -> Vec<u32> {
    let mut o: Vec<u32> = (0..blocks as u32).flat_map(|b| (1..64u32).map(move |k| b * 64 + k)).collect();
    permute::shuffle_u32(&mut o, perm);
    o
}

/// `v31::PairKey`: bit `fi` of the ChaCha20 keystream of the pair seed.
fn pair_bits(seed: &[u8; 32], total: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; total.div_ceil(64) * 8];
    WordRng::fill_bytes(&mut rand_chacha::ChaCha20Rng::from_seed(*seed), &mut bytes);
    (0..total).map(|fi| (bytes[fi / 8] >> (fi % 8)) & 1).collect()
}

/// `v31::ladder`: 1..=16, then steps of w / 5.
fn ladder() -> impl Iterator<Item = usize> {
    let mut w = 1usize;
    std::iter::from_fn(move || {
        let cur = w;
        w = if w < 16 { w + 1 } else { w + w / 5 };
        Some(cur)
    })
}

/// `v31::v31_hhat` + `packed_cols`: end-set H-hat columns, bit `r` = row `r`.
fn packed_hhat(w: usize, seed: &[u8; 32]) -> Vec<u32> {
    if w == 0 {
        return Vec::new();
    }
    let hh = hhat::generate_hhat_end_set(STC_H, w, seed);
    (0..w).map(|c| hhat::column_packed(&hh, c)).collect()
}

/// `v31::LayerShape::new(n, m).code(seed, STC_H)`: the first min(48, m)
/// blocks of the ladder width, the other blocks sharing the remaining
/// positions (widths w and w + 1).
fn layer_code(n: usize, m: usize, seed: &[u8; 32]) -> trellis::Code {
    let head_w = ladder().take_while(|&w| m * w <= n).last().expect("m <= n");
    let head = HEADER_BLOCKS.min(m);
    let rest_n = n - head * head_w;
    let rm = m - head;
    let short_w = if rm > 0 { rest_n / rm } else { 0 };
    let long = if rm > 0 && rest_n % rm != 0 { packed_hhat(short_w + 1, seed) } else { Vec::new() };
    let rest = if rm > 0 { rest_n } else { 0 };
    trellis::Code::new(m, head, packed_hhat(head_w, seed), rest, packed_hhat(short_w, seed), long).expect("consistent code")
}

// --- The IDCT probe ---------------------------------------------------------

/// The probe grid: a 320x240 JPEG whose luma blocks cycle through all-zero
/// blocks (the only ones that take the IDCT's early return: it needs every
/// coefficient, DC included, to be zero), DC-only blocks (one column, u = 0),
/// single-basis blocks (each AC frequency, amplitudes 1 .. 1023, both signs,
/// with their DC: one or two columns of the sparse pass) and dense blocks
/// (all 64 non-zero: every column), with a luma quant table from 1 to 41
/// (unclamped samples far outside 0..255).
fn idct_probe_jpeg() -> Vec<u8> {
    let mut img = JpegImage::from_bytes(&read(IDCT_PROBE_BASE)).expect("probe base");
    let qt_id = img.frame_info().components[0].quant_table_id as usize;
    let mut q = [0u16; 64];
    for (i, v) in q.iter_mut().enumerate() {
        *v = [1u16, 2, 3, 5, 8, 13, 21, 34][i % 8] + (i / 8) as u16;
    }
    img.set_quant_table(qt_id, QuantTable::new(q));
    const AMPS: [i16; 8] = [1, -1, 3, -7, 31, -127, 511, -1023];
    let mut s: u32 = 0x9E37_79B9;
    let grid = img.dct_grid_mut(0);
    let (bw, bt) = (grid.blocks_wide(), grid.blocks_tall());
    for br in 0..bt {
        for bc in 0..bw {
            let b = br * bw + bc;
            let blk = grid.block_mut(br, bc);
            blk.fill(0);
            blk[0] = ((b * 37) % 255) as i16 - 127;
            match b % 4 {
                0 if b % 8 == 0 => blk[0] = 0,
                0 => {}
                1 | 2 => blk[1 + (b / 4) % 63] = AMPS[(b / 4 + b % 4) % 8],
                _ => {
                    for c in blk.iter_mut().skip(1) {
                        s ^= s << 13;
                        s ^= s >> 17;
                        s ^= s << 5;
                        let v = (s % 41) as i16 - 20;
                        *c = if v == 0 { 21 } else { v };
                    }
                }
            }
        }
    }
    img.rebuild_huffman_tables();
    img.to_bytes().expect("probe serializes")
}

// ---------------------------------------------------------------------------
// Pins
// ---------------------------------------------------------------------------

/// Pin 1: the J-UNIWARD cost map as the encoder computes it.
#[test]
fn cost_map_pin() {
    let _s = serial();
    let mut pins = Pins::new("cost_map_pin");
    let img = JpegImage::from_bytes(&read(COVER_PLAIN)).unwrap();
    let (grid, qt) = (img.dct_grid(0), luma_qt(&img));
    let costs = compute_ac_costs_separable(grid, qt).unwrap();
    pins.check("PIN_COST_MAP", &cost_positions_hash(&costs), PIN_COST_MAP);
    pins.check("PIN_COST_KERNEL", &cost_kernel_test_hash_hex(), PIN_COST_KERNEL);

    // The encoder reads these costs through `dense_ac_costs` (one cost group)
    // or `gather_ac_costs` (the keyed order, several groups): same bits.
    let dense = dense_ac_costs(grid, qt).unwrap();
    assert_eq!(costs.len(), dense.len(), "dense_ac_costs length");
    assert!(costs.iter().zip(&dense).all(|(a, b)| a.to_bits() == b.to_bits()), "dense_ac_costs != separable");
    let key = crypto::derive_structural_key(PASS).unwrap();
    let ord = keyed_order(grid.blocks_wide() * grid.blocks_tall(), &Seeds::of(&key).perm);
    let gathered = gather_ac_costs(grid, qt, &ord).unwrap();
    assert_eq!(gathered.len(), ord.len(), "gather_ac_costs length");
    assert!(
        ord.iter().zip(&gathered).all(|(&fi, c)| c.to_bits() == costs[fi as usize].to_bits()),
        "gather_ac_costs (keyed order) != separable"
    );
    pins.finish();
}

/// Pin 6 (indirect): the cost pass on the IDCT probe grid. The fixture is
/// checked against its generator, so its provenance is this file.
#[test]
fn idct_probe_cost_pin() {
    let _s = serial();
    let mut pins = Pins::new("idct_probe_cost_pin");
    let built = idct_probe_jpeg();
    let fixture = read(IDCT_PROBE);
    if built != fixture {
        let dir = std::env::var("PHASM_TMP").unwrap_or_else(|_| "/tmp".into());
        let out = format!("{dir}/paper_pins_idct_probe.jpg");
        let _ = std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&out, &built));
        panic!("{IDCT_PROBE} differs from idct_probe_jpeg() (rebuilt probe written to {out})");
    }
    pins.check("PIN_IDCT_PROBE_JPEG", &sha_hex(&fixture), PIN_IDCT_PROBE_JPEG);
    let img = JpegImage::from_bytes(&fixture).unwrap();
    let grid = img.dct_grid(0);
    // The probe parses back to what was written: every kind of block, quant
    // steps 1..41, amplitudes up to 1023.
    assert_eq!(luma_qt(&img).values[0], 1);
    let blocks: Vec<&[i16]> = grid.coeffs().chunks_exact(64).collect();
    let nz = |b: &[i16]| b.iter().filter(|&&c| c != 0).count();
    let all_zero = blocks.iter().filter(|b| nz(b) == 0).count();
    let dc_only = blocks.iter().filter(|b| b[0] != 0 && nz(b) == 1).count();
    let dense = blocks.iter().filter(|b| nz(b) == 64).count();
    assert!(all_zero >= 100 && dc_only >= 100 && dense >= 250, "probe blocks: {all_zero} zero, {dc_only} DC-only, {dense} dense");
    assert_eq!(nz(blocks[0]), 0, "block 0 is all zero");
    assert_eq!(nz(grid.block(0, 3)), 64, "block 3 is dense");
    assert_eq!(grid.coeffs().iter().map(|c| c.unsigned_abs()).max(), Some(1023));
    let costs = compute_ac_costs_separable(grid, luma_qt(&img)).unwrap();
    pins.check("PIN_IDCT_PROBE_COSTS", &cost_positions_hash(&costs), PIN_IDCT_PROBE_COSTS);
    pins.finish();
}

/// Pins 2-4: STC trellis, H-hat, structural key, keyed order and pair bits.
#[test]
fn keyed_structure_and_trellis_pins() {
    let _s = serial();
    let mut pins = Pins::new("keyed_structure_and_trellis_pins");
    pins.check("PIN_TRELLIS_KERNEL", &trellis::trellis_test_hash_hex(), PIN_TRELLIS_KERNEL);
    pins.check("PIN_CHACHA_STREAM", &chacha_stream::chacha_stream_test_hash_hex(), PIN_CHACHA_STREAM);

    let key = crypto::derive_structural_key(PASS).unwrap();
    pins.check("PIN_STRUCTURAL_KEY", &sha_hex(&key[..]), PIN_STRUCTURAL_KEY);
    let seeds = Seeds::of(&key);

    // H-hat: both layers, every ladder width up to 200 (h = 9; rows 0 and 8
    // all ones).
    let mut cols = Vec::new();
    for seed in [&seeds.hhat1, &seeds.hhat2] {
        for w in ladder().take_while(|&w| w <= 200) {
            cols.extend(packed_hhat(w, seed));
        }
    }
    assert!(cols.iter().all(|&c| c & 1 == 1 && (c >> (STC_H - 1)) & 1 == 1 && c >> STC_H == 0));
    pins.check("PIN_HHAT", &hash_u32s(cols), PIN_HHAT);

    // Keyed order and pair bits of the 640x480 cover.
    let img = JpegImage::from_bytes(&read(COVER_PLAIN)).unwrap();
    let (grid, qt) = (img.dct_grid(0), luma_qt(&img));
    let ord = keyed_order(grid.blocks_wide() * grid.blocks_tall(), &seeds.perm);
    pins.check("PIN_KEYED_ORDER", &hash_u32s(ord.iter().copied()), PIN_KEYED_ORDER);
    let pairs = pair_bits(&seeds.pair, grid.coeffs().len());
    pins.check("PIN_PAIR_BITS", &hash_u32s(pairs.iter().map(|&b| b as u32)), PIN_PAIR_BITS);

    // Trellis on the cover itself: its P1 bits and J-UNIWARD costs in the
    // keyed order, a v3.1-shaped code (head of the ladder width, then w and
    // w + 1) with layer 1's H-hat. Every schedule plans the same bits.
    let costs = gather_ac_costs(grid, qt, &ord).unwrap();
    let cover: Vec<u8> = ord.iter().map(|&fi| (grid.coeffs()[fi as usize] & 1) as u8).collect();
    let msg = chain_bits(TRELLIS_MSG_SEED, TRELLIS_BITS);
    let code = layer_code(ord.len(), msg.len(), &seeds.hhat1);
    let (head, head_w) = code.head();
    assert!(head == HEADER_BLOCKS && head_w > 1 && code.max_width() > code.column_sets()[1].len(), "code shape");
    let mut plans = Vec::new();
    for (limit, threads) in [(usize::MAX, 1), (0, 1), (0, 4)] {
        let p = trellis::embed_code(&cover, &costs, &msg, &code, STC_H, limit, threads, &|_| {})
            .expect("not cancelled")
            .expect("feasible");
        plans.push(p);
    }
    for p in &plans[1..] {
        assert_eq!(p.stego_bits, plans[0].stego_bits, "trellis schedules disagree");
        assert_eq!(p.total_cost.to_bits(), plans[0].total_cost.to_bits(), "trellis schedules disagree");
    }
    let p = &plans[0];
    assert_eq!(trellis::syndrome_prefix(&code, msg.len(), |j| p.stego_bits[j] & 1 == 1), msg, "syndrome != message");
    let mut h = Sha256::new();
    h.update(&p.stego_bits);
    h.update(p.total_cost.to_bits().to_le_bytes());
    h.update((p.changes as u64).to_le_bytes());
    pins.check("PIN_TRELLIS_COVER", &hex(&h.finalize()), PIN_TRELLIS_COVER);
    pins.finish();
}

/// The re-statements above compute exactly what core's private `v31`
/// functions compute: the goldens of `rng_golden_tests::golden_keyed_layouts`
/// (same passphrase, same cover, same hashing).
#[test]
fn restated_derivations_match_core_goldens() {
    let _s = serial();
    let img = JpegImage::from_bytes(&read("test-vectors/image/photo_320x240_q75_420.jpg")).unwrap();
    let grid = img.dct_grid(0);
    let key = crypto::derive_structural_key("golden ghost passphrase").unwrap();
    let seeds = Seeds::of(&key);
    let ord = keyed_order(grid.blocks_wide() * grid.blocks_tall(), &seeds.perm);
    assert_eq!(hash_u32s(ord), golden("ghost_v3_order"), "keyed_order / Seeds::of != v31::order / v31_seeds");
    let mut cols = Vec::new();
    for (nk, m) in [(1000usize, 900usize), (5000, 700), (100_000, 2345)] {
        // `LaneGeom::new(nk, 2m)`: layer_split(2m) = (m, m).
        for seed in [&seeds.hhat1, &seeds.hhat2] {
            for set in layer_code(nk, m, seed).column_sets() {
                cols.extend_from_slice(set);
            }
        }
    }
    assert_eq!(hash_u32s(cols), golden("ghost_v31_hhat_cols"), "layer_code != v31::layer_code");
    let pairs = pair_bits(&seeds.pair, 100_000);
    assert_eq!(hash_u32s(pairs.iter().map(|&b| b as u32)), golden("ghost_v31_pairs"), "pair_bits != v31::PairKey");
}

/// Pin 5: the Deep Cover cover writer.
#[test]
fn cover_writer_pin() {
    let _s = serial();
    let mut pins = Pins::new("cover_writer_pin");
    let (w, h) = (DC_WIDTH as usize, DC_HEIGHT as usize);
    let px = synthetic_rgb(w, h);
    pins.check("PIN_DC_PIXELS", &sha_hex(&px), PIN_DC_PIXELS);
    let cover = deep_cover_jpeg(&px, w as u32, h as u32, DC_QUALITY as u8).unwrap();
    pins.check("PIN_DC_COVER", &sha_hex(&cover), PIN_DC_COVER);
    let img = JpegImage::from_bytes(&cover).unwrap();
    assert_eq!((img.frame_info().width as usize, img.frame_info().height as usize), (w, h));
    pins.finish();
}

/// Pin 7: full encodes with a fixed salt and nonce, then decode.
#[test]
fn full_encode_pins() {
    let _s = serial();
    let mut pins = Pins::new("full_encode_pins");

    // Plain Ghost, JPEG cover, one lane.
    let cover = read(COVER_PLAIN);
    let stego = {
        let _seed = DeterministicSeed::set(SEED);
        let a = ghost_encode(&cover, MSG_PLAIN, PASS).unwrap();
        let b = ghost_encode(&cover, MSG_PLAIN, PASS).unwrap();
        assert_eq!(a, b, "two encodes with the same seed differ");
        a
    };
    pins.check("PIN_ENCODE_PLAIN", &sha_hex(&stego), PIN_ENCODE_PLAIN);
    let (payload, q) = smart_decode(&stego, PASS).expect("decode");
    assert_eq!((payload.text.as_str(), q.mode), (MSG_PLAIN, frame::MODE_GHOST));
    assert!(smart_decode(&stego, "not the passphrase").is_err(), "a wrong passphrase decoded");

    // `v31::tests::encode_is_deterministic_and_pinned`'s case.
    let lib_msg = LIB_MSG_UNIT.repeat(LIB_MSG_REPEAT as usize);
    let lib = {
        let _seed = DeterministicSeed::set(LIB_SEED);
        ghost_encode(&cover, &lib_msg, LIB_PASS).unwrap()
    };
    pins.check("PIN_ENCODE_LIB_CASE", &sha_hex(&lib), PIN_ENCODE_LIB_CASE);
    assert_eq!(smart_decode(&lib, LIB_PASS).expect("decode").0.text, lib_msg);

    // Deep Cover: exact side information, two lanes.
    let (w, h) = (DC_WIDTH as u32, DC_HEIGHT as u32);
    let px = synthetic_rgb(w as usize, h as usize);
    let dc = deep_cover_jpeg(&px, w, h, DC_QUALITY as u8).unwrap();
    let img = JpegImage::from_bytes(&dc).unwrap();
    // Exact side information is recognised (nzAC/4 instead of nzAC/5).
    assert!(ghost_capacity_si(&img, &px, w, h).unwrap() > ghost_capacity(&img).unwrap(), "exact SI not recognised");
    let msg = msg_deep();
    // Two lanes: 2.27 M AC positions >= 2 * 2^20 and a frame >= 2 * 4096 bits.
    assert!(img.dct_grid(0).blocks_wide() * img.dct_grid(0).blocks_tall() * 63 >= 2 << 20);
    assert!((compressed_payload_size(&msg, &[]) + frame::FRAME_OVERHEAD) * 8 >= 2 * 4096);
    let stego = {
        let _seed = DeterministicSeed::set(SEED);
        ghost_encode_si(&dc, &px, w, h, &msg, PASS).unwrap()
    };
    pins.check("PIN_ENCODE_DEEP_COVER", &sha_hex(&stego), PIN_ENCODE_DEEP_COVER);
    let (payload, q) = smart_decode(&stego, PASS).expect("decode");
    assert_eq!((payload.text.as_str(), q.mode), (msg.as_str(), frame::MODE_GHOST));
    pins.finish();
}

/// Writes the IDCT probe fixture (`cargo test --test paper_pins -- --ignored
/// write_idct_probe_fixture`). Only for an intended change of the probe.
#[test]
#[ignore]
fn write_idct_probe_fixture() {
    let _s = serial();
    let path = format!("{}/{IDCT_PROBE}", env!("CARGO_MANIFEST_DIR"));
    std::fs::create_dir_all(std::path::Path::new(&path).parent().unwrap()).unwrap();
    std::fs::write(&path, idct_probe_jpeg()).unwrap();
    println!("wrote {path}");
}
