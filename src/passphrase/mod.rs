// Copyright (c) 2026 Christoph Gaffga
// SPDX-License-Identifier: GPL-3.0-only
// https://github.com/cgaffga/phasmcore

//! Passphrase strength: how many guesses an offline cracker would need for a
//! passphrase, for the apps' and the web tool's strength meter.
//!
//! A phasm image can be attacked offline forever: every guess costs one
//! Argon2id run (19 MiB, 2 passes) plus an extraction, and nothing else stands
//! between a guesser and the message. So the passphrase is the whole defence,
//! and the meter has to judge it the way crackers (rule engines, Markov and
//! language models) guess, not by counting character classes.
//!
//! The estimate, modelled on Dropbox's zxcvbn (own code, no library): the
//! passphrase is split into the pieces that are cheapest to guess, and the
//! guesses of the pieces multiply (bits add). A piece is
//!
//! - a common password, dictionary word, name or Phasm generator word of
//!   ≥ 3 characters, at the log2 of its frequency rank, plus capitalisation,
//!   letter-for-symbol swaps (`p@ssw0rd`) or reversal;
//! - a year, or a date with or without separators;
//! - a keyboard walk of ≥ 4 keys (QWERTY, QWERTZ, AZERTY, number pad);
//! - a sequence (`abcd`, `9753`) or a repeat (`aaaa`, `abcabc`);
//! - a separator between two words (space, `-`, `_`, ...);
//! - a word the lists do not know, in any language (word-like letters);
//! - anything else: runs of random characters at the size of their classes.
//!
//! Every piece costs a little extra (an attacker also has to guess the shape
//! of the passphrase), so the cheapest split is not "one piece per letter".
//!
//! Three rules score Phasm's own generators by their real entropy: a whole
//! passphrase of three or more different words from the generator's list
//! joined by one separator counts log2(list size) per word (6 words: 62.0
//! bits); a string made only of the 12-character generator's 73 characters
//! counts at most log2(73) per character; and a string with that generator's
//! exact shape counts at least its 72 bits unless it holds a pattern people
//! use (a word of ≥ 6 characters, or of 4-5 plainly capitalised, a walk,
//! sequence or repeat of ≥ 4 characters, a repeated unit, two short common
//! words, a year or a date). The apps redraw the rare generated string that
//! still reads below Strong (`PassphraseMeter.strongCharPassphrase`). Example
//! passphrases people have seen (the apps' guide, the store media, xkcd) are
//! rank-1 words and never get the generator rules.
//!
//! The levels: Weak below 40 bits, Fair from 40, Strong from 60, Very strong
//! from 80 (`docs/design/app/passphrase-strength.md` has the reasoning: at
//! ~5000 Argon2id guesses per second per server, 40 bits falls to a thousand
//! servers in days, 60 bits holds against them for millennia, 80 bits against
//! a state for longer than anyone cares).
//!
//! Word lists (`data/`): the zxcvbn frequency lists (MIT, `LICENSE-zxcvbn.txt`;
//! common passwords from the Xato corpus, English Wikipedia words, US census
//! names), trimmed and deduplicated by `core/scripts/build-passphrase-lists.py`, and the apps' copy of the EFF Short Wordlist #1 (CC BY 3.0 US).
//! Words of other languages: accents fold to their base letter (plus a bit),
//! and a run of letters that looks like a word (letter-pair model trained on
//! the app's 26 Latin-script translations; any run in another alphabet) costs
//! about one word of an everyday vocabulary, not random letters.
//!
//! Joiners (ZWJ, variation selectors, skin tones, tags) cost nothing, a
//! combining mark costs what the accent of a composed letter costs (so a
//! decomposed `München` reads like the composed one), and an emoji cluster
//! is one pick from a few thousand. Characters past the 128th are priced at
//! the average of the first 128 (a held key stays cheap), never above random.
//!
//! Pure IEEE arithmetic and [`det_ln`], so every platform gets the same bits.

use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use crate::det_math::det_ln;

mod data;
mod languages;

/// Where the matchers report a piece: `(start, end, bits, kind)`.
trait Push: FnMut(usize, usize, f64, &'static str) {}
impl<T: FnMut(usize, usize, f64, &'static str)> Push for T {}

/// Estimated bits (log2 of the guesses) at which the meter steps up a level:
/// Fair from 40, Strong from 60, Very strong from 80.
pub const STRENGTH_LEVEL_BITS: [f64; 3] = [40.0, 60.0, 80.0];

/// The meter's verdict on one passphrase.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassphraseStrength {
    /// 0 = weak, 1 = fair, 2 = strong, 3 = very strong.
    pub level: u8,
    /// log2 of the estimated number of guesses.
    pub bits: f64,
}

/// Estimate how hard `passphrase` is to guess (see the module docs).
///
/// Deterministic and fast enough for every keystroke: the first 128
/// characters are analysed, further ones by chunks (see `tail_bits`). The
/// first call unpacks the word data (35 ms in WASM on an M3 Mac;
/// [`passphrase_meter_warm_up`] does it ahead).
pub fn passphrase_strength(passphrase: &str) -> PassphraseStrength {
    let bits = estimate_bits(passphrase);
    let level = STRENGTH_LEVEL_BITS.iter().filter(|&&t| bits >= t).count() as u8;
    PassphraseStrength { level, bits }
}

/// Unpack the meter's data and build its tables now (35 ms in WASM on an M3
/// Mac, more on slow phones), so the first keystroke does not wait for it.
/// The apps call it when a passphrase field appears, off the UI thread. Any
/// number of calls from any thread; later ones return at once.
pub fn passphrase_meter_warm_up() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let _ = data::data();
        let _ = languages::models();
        let _ = layouts();
        let _ = class_mask_bits();
        let _ = estimate_bits("warm-up 1qaz P@ss 2024 привет 我爱 woaini");
    });
}

// ─── Tuning constants ────────────────────────────────────────────────

/// Characters split into pieces; the rest count as random characters.
const MAX_ANALYZED_CHARS: usize = 128;
/// Characters looked at at all (a pasted novel stays cheap).
const MAX_COUNTED_CHARS: usize = 4096;
/// Extra cost of each piece that is a pattern (word, date, walk, ...): the
/// attacker also guesses the passphrase's shape.
const PIECE_BITS: f64 = 1.5;
/// Extra cost of each run of random characters: where the run starts and
/// which classes it uses. A mask attack guesses the class pattern; for a
/// 12-character string with 7 runs that is C(11,6) boundaries × 4·3⁶ class
/// choices ≈ 2^20, about 3 bits per run.
const RANDOM_PIECE_BITS: f64 = 3.0;
/// Cost of one separator character between two words (`tulip-frost`,
/// `correct horse`); elsewhere it is a random symbol.
const SEPARATOR_BITS: f64 = 1.0;
/// Characters that separate words.
const SEPARATORS: [char; 7] = [' ', '-', '_', '.', ',', '/', '+'];
/// Characters that separate the parts of a date.
const DATE_SEPARATORS: [char; 6] = [' ', '-', '/', '\\', '_', '.'];
/// Years are guessed outward from here (fixed, so the estimate does not
/// depend on the device clock).
const REFERENCE_YEAR: i32 = 2026;
/// Even a year next to the reference year costs this many candidates.
const MIN_YEAR_SPACE: i32 = 20;
/// The 12-character generator's symbols (iOS `generateCharPassphrase`,
/// Android `EFFWordList.kt`); with letters and digits, 73 characters.
const GENERATOR_SYMBOLS: &str = "!@#$%&*+-=?";
const GENERATOR_ALPHABET: f64 = 73.0;
/// The 12-character generator's entropy: two different symbols in two of the
/// 12 positions (log2(66 · 11 · 10) = 12.8 bits) and ten letters or digits
/// with at least one lower, one upper and one digit (log2 of
/// 62¹⁰ − 2·36¹⁰ − 52¹⁰ + 10¹⁰ + 2·26¹⁰ = 59.3 bits).
const GENERATED_CHARS_BITS: f64 = 72.0;
/// The longest dictionary token looked up, in characters (the longest
/// published example has 35).
const MAX_TOKEN_LEN: usize = 40;
/// The longest word-like, pinyin or Chinese piece, in characters: longer runs
/// are several pieces, and the cap keeps every keystroke cheap.
const MAX_PIECE_CHARS: usize = 32;
/// An emoji cluster (`👍🏽`, `👨‍👩‍👧`, a flag): one pick from a few thousand.
const EMOJI_BITS: f64 = 12.0;
/// An accented Latin letter (`ü`, `é`, `ł`) costs its base letter plus this
/// (which accent); dictionary and word-like lookups use the base letter.
const ACCENT_BITS: f64 = 1.0;
/// A word of an unknown language: one of 2^15 = 32,768 words (an everyday
/// vocabulary), per started 8 letters (long runs are several words).
const WORD_BITS: f64 = 15.0;
const WORD_LETTERS: usize = 8;


// ─── Estimate ────────────────────────────────────────────────────────

fn estimate_bits(passphrase: &str) -> f64 {
    let all: Vec<char> = passphrase.chars().take(MAX_COUNTED_CHARS).collect();
    if all.is_empty() {
        return 0.0;
    }
    // A published example is a rank-1 word (the dictionary prices it), never
    // a generated passphrase, however it was made.
    let lower: String = all.iter().flat_map(|c| c.to_lowercase()).collect();
    let published = data::data().examples.contains(&lower);
    if !published && let Some(bits) = generated_words_bits(&all) {
        return bits;
    }
    let (head, tail) = all.split_at(all.len().min(MAX_ANALYZED_CHARS));
    let mut bits = split_bits(head, 0);
    if !tail.is_empty() {
        bits += tail_bits(&all, bits);
    }
    if all.iter().all(|&c| c.is_ascii_alphanumeric() || GENERATOR_SYMBOLS.contains(c)) {
        bits = bits.min(all.len() as f64 * lg(GENERATOR_ALPHABET));
    }
    // The 12-character generator's output scores its entropy, unless it holds
    // a pattern people use (then it is scored like anything else). Without
    // this, chance matches in random characters (a 3-letter name, a 3-key
    // walk) pull some generated strings below Strong.
    if !published && generator_shaped(&all) && !has_human_pattern(&all) {
        bits = bits.max(GENERATED_CHARS_BITS);
    }
    bits
}

/// The 12-character generator's output shape (iOS `generateCharPassphrase`,
/// Android `EFFWordList.kt`): 12 characters, exactly two different symbols
/// from its set, the rest letters and digits with at least one lower, one
/// upper and one digit.
fn generator_shaped(chars: &[char]) -> bool {
    let symbols: Vec<char> = chars.iter().copied().filter(|&c| GENERATOR_SYMBOLS.contains(c)).collect();
    chars.len() == 12
        && symbols.len() == 2
        && symbols[0] != symbols[1]
        && chars.iter().all(|&c| c.is_ascii_alphanumeric() || GENERATOR_SYMBOLS.contains(c))
        && chars.iter().any(char::is_ascii_lowercase)
        && chars.iter().any(char::is_ascii_uppercase)
        && chars.iter().any(char::is_ascii_digit)
}

/// A pattern people use, in a string with the 12-character generator's
/// shape:
/// - a dictionary word of ≥ 6 characters in any case (never a chance hit in
///   12 random characters; `PaSsWoRd` is a cracking rule), or of 4-5
///   characters (5 with swapped symbols) written lower case, Capitalised or
///   ALL CAPS (a chance word mostly has scattered capitals);
/// - a word of another language or pinyin (word-like letters) of ≥ 4
///   characters, written lower case, Capitalised or ALL CAPS;
/// - two or more common 3-letter words, plainly capitalised, each between
///   non-letters (`Mia+Leo=2Max`);
/// - a keyboard walk, sequence or single-character repeat of ≥ 4
///   characters, any repeated unit (`Ab12Ab12`), a year or a date.
fn has_human_pattern(chars: &[char]) -> bool {
    let n = chars.len();
    let bounded = |i: usize, j: usize| (i == 0 || !chars[i - 1].is_alphabetic()) && (j == n || !chars[j].is_alphabetic());
    let mut found = false;
    let mut short_words: Vec<(usize, usize)> = Vec::new();
    let mut check = |i: usize, j: usize, bits: f64, kind: &'static str| {
        let len = j - i;
        let plain = caps_bits(&chars[i..j]) <= 1.0;
        found |= match kind {
            "year" | "date" => true,
            "word" | "reversed" | "layout" => len >= 6 || (len >= 4 && plain),
            "l33t" => len >= 6 || (len >= 5 && plain),
            // A word of another language or pinyin, written the way people write words.
            "word-like" | "pinyin" => len >= 4 && plain,
            "keyboard" | "sequence" | "repeat" => len >= 4,
            _ => false,
        };
        // Rank ≤ 2048 (plus a capital): names and everyday words.
        if kind == "word" && len == 3 && plain && bits <= 12.0 && bounded(i, j) && !short_words.contains(&(i, j)) {
            short_words.push((i, j));
        }
    };
    dictionary_matches(chars, &mut check);
    languages::layout_matches(chars, &mut check);
    sequence_matches(chars, &mut check);
    repeat_matches(chars, 1, &mut check);
    spatial_matches(chars, &mut check);
    date_matches(chars, &mut check);
    found || short_words.len() >= 2 || has_unit_repeat(chars)
}

/// The characters past the first [`MAX_ANALYZED_CHARS`] of `all`, in chunks of
/// that size: a chunk that repeats the text a period of at most that size
/// before it (a held key, a repeated word, any repeat the analysed part holds)
/// is a repeat, and all of them together cost log2(count + 1) like any repeat
/// count; any other chunk costs the average bits per character of the
/// analysed part. At most as random characters.
fn tail_bits(all: &[char], head_bits: f64) -> f64 {
    let head = MAX_ANALYZED_CHARS;
    let average = head_bits / head as f64;
    let (mut bits, mut repeated) = (0.0, 0usize);
    let mut s = head;
    while s < all.len() {
        let e = (s + head).min(all.len());
        if (1..=head).any(|p| all[s..e] == all[s - p..e - p]) {
            repeated += 1;
        } else {
            bits += (e - s) as f64 * average;
        }
        s = e;
    }
    bits += lg((repeated + 1) as f64);
    let tail = &all[head..];
    bits.min(tail.len() as f64 * class_mask_bits()[class_mask(tail)])
}

/// Does a unit of ≥ 2 characters repeat right after itself somewhere?
fn has_unit_repeat(chars: &[char]) -> bool {
    let n = chars.len();
    (0..n).any(|i| (2..=(n - i) / 2).any(|u| chars[i..i + u] == chars[i + u..i + 2 * u]))
}

/// A whole passphrase of ≥ 3 different generator words joined by one separator, scored
/// as the word generator's output: log2(list size) per word, plus case
/// changes, plus one bit for a separator other than the generator's `-`.
fn generated_words_bits(chars: &[char]) -> Option<f64> {
    let sep = chars.iter().copied().find(|c| SEPARATORS.contains(c))?;
    let text: String = chars.iter().collect();
    let d = data::data();
    let mut bits = if sep == '-' { 0.0 } else { SEPARATOR_BITS };
    let mut words = 0;
    let mut seen: Vec<String> = Vec::new();
    for word in text.split(sep) {
        let lower = word.to_ascii_lowercase();
        // The generators draw different words; a repeated word is a person's
        // choice (`acid-acid-acid`) and is priced like any other text.
        if word.is_empty() || !d.eff.contains(lower.as_str()) || seen.contains(&lower) {
            return None;
        }
        seen.push(lower);
        let w: Vec<char> = word.chars().collect();
        bits += d.eff_bits + caps_bits(&w);
        words += 1;
    }
    (words >= 3).then_some(bits)
}

/// The cheapest split of `chars` into pieces: bits of the pieces plus their
/// piece costs. `depth` > 0 inside a repeat's unit (no nested repeats).
fn split_bits(chars: &[char], depth: u8) -> f64 {
    split(chars, depth, None)
}

/// [`split_bits`], optionally recording the chosen pieces (text, kind, bits
/// including the piece cost) for the calibration test.
fn split(chars: &[char], depth: u8, trace: Option<&mut Vec<(String, &'static str, f64)>>) -> f64 {
    let n = chars.len();
    if n == 0 {
        return 0.0;
    }
    let mut starts: Vec<Vec<(usize, f64, &'static str)>> = vec![Vec::new(); n];
    let mut push = |i: usize, j: usize, bits: f64, kind: &'static str| starts[i].push((j, bits, kind));
    dictionary_matches(chars, &mut push);
    word_like_matches(chars, &mut push);
    languages::han_matches(chars, &mut push);
    languages::pinyin_matches(chars, &mut push);
    languages::layout_matches(chars, &mut push);
    sequence_matches(chars, &mut push);
    repeat_matches(chars, depth, &mut push);
    spatial_matches(chars, &mut push);
    date_matches(chars, &mut push);
    emoji_matches(chars, &mut push);

    let random = class_mask_bits();
    let mut best = vec![f64::INFINITY; n + 1];
    // (start, piece bits, kind) of the best piece ending at each position.
    let mut back: Vec<(usize, f64, &'static str)> = vec![(0, 0.0, ""); n + 1];
    best[0] = 0.0;
    let relax = |best: &mut [f64], back: &mut [(usize, f64, &'static str)], j: usize, from: usize, bits: f64, kind: &'static str| {
        let candidate = best[from] + bits;
        if candidate < best[j] {
            best[j] = candidate;
            back[j] = (from, bits, kind);
        }
    };
    // A separator joins a word to another word or pattern (`tulip-frost`,
    // `München 2024`): a word piece on one side, a pattern on the other.
    let is_word = |kind: &str| matches!(kind, "word" | "l33t" | "reversed" | "word-like" | "layout" | "pinyin" | "chinese");
    let mut word_end = vec![false; n + 1];
    let mut pattern_end = vec![false; n + 1];
    for list in &starts {
        for &(j, _, kind) in list {
            word_end[j] |= is_word(kind);
            pattern_end[j] = true;
        }
    }
    let word_start = |i: usize| starts.get(i).is_some_and(|l| l.iter().any(|&(_, _, k)| is_word(k)));
    let pattern_start = |i: usize| starts.get(i).is_some_and(|l| !l.is_empty());
    for i in 0..n {
        let (mut mask, mut counted, mut accents) = (0, 0usize, 0usize);
        for j in i + 1..=n {
            let c = chars[j - 1];
            // Joiners cost nothing; a combining mark costs an accent.
            if is_combining(c) {
                accents += 1;
            } else if !is_zero_width(c) {
                mask |= class_bit(c);
                counted += 1;
                accents += is_accented(c) as usize;
            }
            let bits = counted as f64 * random[mask] + accents as f64 * ACCENT_BITS + RANDOM_PIECE_BITS;
            relax(&mut best, &mut back, j, i, bits, "random");
        }
        let joins = (word_end[i] && pattern_start(i + 1)) || (pattern_end[i] && word_start(i + 1));
        if joins && SEPARATORS.contains(&chars[i]) {
            relax(&mut best, &mut back, i + 1, i, SEPARATOR_BITS, "separator");
        }
        for &(j, bits, kind) in &starts[i] {
            relax(&mut best, &mut back, j, i, bits + PIECE_BITS, kind);
        }
    }
    if let Some(trace) = trace {
        let mut j = n;
        while j > 0 {
            let (i, bits, kind) = back[j];
            trace.push((chars[i..j].iter().collect(), kind, bits));
            j = i;
        }
        trace.reverse();
    }
    best[n]
}

fn lg(x: f64) -> f64 {
    det_ln(x) / std::f64::consts::LN_2
}

fn binom(n: usize, k: usize) -> f64 {
    let mut r = 1.0;
    for i in 1..=k {
        r = r * (n - k + i) as f64 / i as f64;
    }
    r
}

/// log2 of Σ_{k=1..=min(a,b)} C(a+b, k): the ways to place the rarer of two
/// kinds of characters (zxcvbn's case and substitution variations).
fn variation_bits(a: usize, b: usize) -> f64 {
    let sum: f64 = (1..=a.min(b)).map(|k| binom(a + b, k)).sum();
    lg(sum)
}

// ─── Character classes ───────────────────────────────────────────────

/// Lower, upper, digit, ASCII symbol (space included), anything else,
/// Chinese characters (about 20,000 in use), emoji (a few thousand). An
/// accented Latin letter is in its base letter's class (plus
/// [`ACCENT_BITS`]); joiners and combining marks have no class (see `split`).
const CLASS_SIZES: [f64; 7] = [26.0, 26.0, 10.0, 33.0, 100.0, 20_000.0, 4096.0];

fn class_index(c: char) -> usize {
    match c {
        'a'..='z' => 0,
        'A'..='Z' => 1,
        '0'..='9' => 2,
        _ if c.is_ascii() => 3,
        _ if languages::is_han(c) => 5,
        _ if is_emoji(c) => 6,
        _ => match fold_letter(c) {
            Some(b) if b.is_ascii_lowercase() => 0,
            Some(_) => 1,
            None => 4,
        },
    }
}

/// Accented Latin letter → its base letter, same case (the accent table in
/// the meter data, built by `core/scripts/build-passphrase-languages.py`).
fn latin_fold() -> &'static HashMap<char, char> {
    &data::data().fold
}

/// The a-z (or A-Z) letter `c` is or folds to; `None` for anything else.
fn fold_letter(c: char) -> Option<char> {
    if c.is_ascii_alphabetic() { Some(c) } else if c.is_ascii() { None } else { latin_fold().get(&c).copied() }
}

fn is_accented(c: char) -> bool {
    !c.is_ascii() && latin_fold().contains_key(&c)
}

/// Accents of a piece: composed accented letters and combining marks alike.
fn accent_bits(chars: &[char]) -> f64 {
    chars.iter().filter(|&&c| is_accented(c) || is_combining(c)).count() as f64 * ACCENT_BITS
}

/// Joiners and modifiers that add nothing a guesser must pick: ZWJ, ZWNJ,
/// variation selectors, emoji skin tones, tag characters, the keycap mark.
fn is_zero_width(c: char) -> bool {
    matches!(c as u32, 0x200C | 0x200D | 0xFE00..=0xFE0F | 0x1F3FB..=0x1F3FF | 0xE0020..=0xE007F | 0xE0100..=0xE01EF | 0x20E3)
}

/// Combining marks (a decomposed accent: `u` + U+0308 is `ü`).
fn is_combining(c: char) -> bool {
    matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20E2 | 0x20E4..=0x20FF | 0xFE20..=0xFE2F)
}

/// Emoji and pictographs (regional indicators included: two make a flag).
fn is_emoji(c: char) -> bool {
    matches!(c as u32, 0x1F000..=0x1FAFF | 0x2600..=0x27BF | 0x2B00..=0x2BFF | 0x3030 | 0x303D) && !is_zero_width(c)
}

fn class_bit(c: char) -> usize {
    1 << class_index(c)
}

fn class_mask(chars: &[char]) -> usize {
    chars.iter().fold(0, |m, &c| m | class_bit(c))
}

/// log2 of the character count of each class combination.
fn class_mask_bits() -> &'static [f64; 128] {
    static BITS: OnceLock<[f64; 128]> = OnceLock::new();
    BITS.get_or_init(|| {
        let mut t = [0.0; 128];
        for (mask, slot) in t.iter_mut().enumerate().skip(1) {
            let size: f64 = (0..7).filter(|k| mask & (1 << k) != 0).map(|k| CLASS_SIZES[k]).sum();
            *slot = lg(size);
        }
        t
    })
}

/// Capitalisation of a piece: none 0, all caps or just the first or last
/// letter 1 bit, else the ways to place the upper-case letters.
fn caps_bits(chars: &[char]) -> f64 {
    let upper = chars.iter().filter(|c| c.is_uppercase()).count();
    let lower = chars.iter().filter(|c| c.is_lowercase()).count();
    let first = chars.first().is_some_and(|c| c.is_uppercase());
    let last = chars.last().is_some_and(|c| c.is_uppercase());
    caps_from_counts(upper, lower, first, last)
}

/// [`caps_bits`] from counts kept while a piece grows.
fn caps_from_counts(upper: usize, lower: usize, first_upper: bool, last_upper: bool) -> f64 {
    if upper == 0 {
        0.0
    } else if lower == 0 || (upper == 1 && (first_upper || last_upper)) {
        1.0
    } else {
        variation_bits(upper, lower)
    }
}

// ─── Dictionaries ────────────────────────────────────────────────────

/// Narrow `range` of the merged word list (entries sharing their first
/// `depth` bytes) to the entries whose next byte is `c`. The entry equal to
/// the prefix sorts first, so an exact word of `depth + 1` bytes is at the
/// start. A prefix walk with this stops as soon as no word continues.
fn narrow(dict: &data::Dictionary, range: (usize, usize), depth: usize, c: u8) -> (usize, usize) {
    let key = |i: usize| dict.word(i).get(depth).copied();
    let lo = partition(range.0, range.1, |i| key(i) < Some(c));
    let hi = partition(lo, range.1, |i| key(i) <= Some(c));
    (lo, hi)
}

/// The first index in `lo..hi` where `before` turns false (it must be true
/// then false along the range).
fn partition(mut lo: usize, mut hi: usize, before: impl Fn(usize) -> bool) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if before(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Letter-for-symbol swaps: the symbol and the letters it can stand for.
const L33T: [(char, &[u8]); 20] = [
    ('4', b"a"), ('@', b"a"), ('8', b"b"), ('(', b"c"), ('{', b"c"), ('[', b"c"), ('<', b"c"),
    ('3', b"e"), ('6', b"g"), ('9', b"g"), ('1', b"il"), ('!', b"i"), ('|', b"il"), ('7', b"lt"),
    ('0', b"o"), ('$', b"s"), ('5', b"s"), ('+', b"t"), ('%', b"x"), ('2', b"z"),
];

/// The lower-case ASCII byte of `c` (accented letters folded), 0 for
/// anything with no ASCII form; for counting swapped letters.
fn lower_byte(c: char) -> u8 {
    match fold_letter(c) {
        Some(b) => b.to_ascii_lowercase() as u8,
        None if c.is_ascii() => c.to_ascii_lowercase() as u8,
        None => 0,
    }
}

/// The dictionary bytes of every character ([`languages::dict_form`]), as
/// one buffer with each character's start; `None` where a character has no
/// dictionary form. A swapped symbol is read as its letter.
fn dict_forms(chars: &[char], subs: &[Option<(char, u8)>]) -> (Vec<u8>, Vec<usize>, Vec<bool>) {
    let mut bytes = Vec::with_capacity(chars.len() * 2);
    let mut start = Vec::with_capacity(chars.len() + 1);
    let mut has = Vec::with_capacity(chars.len());
    let letter = |k: usize| chars.get(k).is_some_and(|c| c.is_alphabetic());
    for (p, &c) in chars.iter().enumerate() {
        start.push(bytes.len());
        match subs[p] {
            Some((_, letter)) => {
                bytes.push(letter);
                has.push(true);
            }
            // An apostrophe between letters is part of the word and adds
            // nothing (`don't` is the word `dont`, as the lists spell it).
            None if languages::is_apostrophe(c) && p > 0 && letter(p - 1) && letter(p + 1) => has.push(true),
            None => has.push(languages::dict_form(c, &mut bytes)),
        }
    }
    start.push(bytes.len());
    (bytes, start, has)
}

/// Dictionary words of ≥ 3 characters in `chars` (2 when they stand alone
/// between word separators), in every language the lists hold: plain, with
/// swapped symbols read as letters, and plain words reversed.
fn dictionary_matches(chars: &[char], push: &mut impl Push) {
    let none = vec![None; chars.len()];
    dictionary_scan(chars, &none, false, push);

    let present: Vec<(char, &[u8])> = L33T.iter().copied().filter(|(s, _)| chars.contains(s)).collect();
    if present.is_empty() {
        return;
    }
    // Every combination of readings of the ambiguous symbols (1, |, 7): at
    // most 8 variants.
    let combos: usize = present.iter().map(|(_, l)| l.len()).product();
    for combo in 0..combos {
        let mut rest = combo;
        let mut reading: Vec<(char, u8)> = Vec::with_capacity(present.len());
        for &(sym, letters) in &present {
            reading.push((sym, letters[rest % letters.len()]));
            rest /= letters.len();
        }
        let subs: Vec<Option<(char, u8)>> =
            chars.iter().map(|&c| reading.iter().find(|(s, _)| *s == c).copied()).collect();
        dictionary_scan(chars, &subs, true, push);
    }
}

fn dictionary_scan(chars: &[char], subs: &[Option<(char, u8)>], swapped: bool, push: &mut impl Push) {
    let dict = &data::data().dictionary;
    let n = chars.len();
    let (bytes, start, has) = dict_forms(chars, subs);
    let mut found = |i: usize, j: usize, rank_bits: f64, reversed: bool| {
        if swapped {
            // A swapped word has at least 4 characters, at least half of them
            // real letters (`p@ss`, not `1+` read as "it").
            let swaps = subs[i..j].iter().filter(|s| s.is_some()).count();
            if swaps == 0 || j - i < 4 || 2 * swaps > j - i {
                return;
            }
        }
        let mut bits = rank_bits + caps_bits(&chars[i..j]) + accent_bits(&chars[i..j]);
        if swapped {
            bits += l33t_bits(chars, subs, i, j);
        }
        if reversed {
            bits += 1.0;
        }
        push(i, j, bits, if reversed { "reversed" } else if swapped { "l33t" } else { "word" });
    };
    // Forward: tokens spelled by the characters i..j.
    for i in 0..n {
        if !has[i] || start[i] == start[i + 1] {
            continue;
        }
        let (mut range, mut depth) = ((0, dict.len()), 0);
        for j in i + 1..=n.min(i + MAX_TOKEN_LEN) {
            if !has[j - 1] {
                break;
            }
            for &byte in &bytes[start[j - 1]..start[j]] {
                range = narrow(dict, range, depth, byte);
                depth += 1;
            }
            if range.0 == range.1 {
                break;
            }
            // A match ends on a character with a form (not on a mark or an
            // apostrophe, which would repeat the shorter match).
            if start[j - 1] == start[j] {
                continue;
            }
            // Two-letter words (`mi`, `te`, `je`) only stand alone between
            // word separators (a phrase); inside other characters they turn
            // up by chance.
            let before = i == 0 || SEPARATORS.contains(&chars[i - 1]);
            let after = j == n || SEPARATORS.contains(&chars[j]);
            let two_letter_word = j - i == 2 && !swapped && before && after && (i > 0 || j < n);
            if (j - i >= 3 || two_letter_word) && depth > 0 && dict.word(range.0).len() == depth {
                found(i, j, dict.bits(range.0), false);
            }
        }
    }
    if swapped {
        return;
    }
    // Reversed plain words: the characters i..j read backwards.
    for j in 1..=n {
        if !has[j - 1] || start[j - 1] == start[j] {
            continue;
        }
        let (mut range, mut depth) = ((0, dict.len()), 0);
        for i in (j.saturating_sub(MAX_TOKEN_LEN)..j).rev() {
            if !has[i] {
                break;
            }
            for &byte in &bytes[start[i]..start[i + 1]] {
                range = narrow(dict, range, depth, byte);
                depth += 1;
            }
            if range.0 == range.1 {
                break;
            }
            if j - i >= 3 && depth > 0 && start[i] < start[i + 1] && dict.word(range.0).len() == depth {
                found(i, j, dict.bits(range.0), true);
            }
        }
    }
}

/// Swapped symbols in `i..j`: per symbol, one bit if every occurrence of its
/// letter is swapped, else the ways to choose which ones are.
fn l33t_bits(chars: &[char], subs: &[Option<(char, u8)>], i: usize, j: usize) -> f64 {
    let mut done: Vec<(char, u8)> = Vec::new();
    let mut bits = 0.0;
    for sub in subs[i..j].iter().flatten() {
        if done.contains(sub) {
            continue;
        }
        done.push(*sub);
        let (sym, letter) = *sub;
        let swapped = chars[i..j].iter().filter(|&&c| c == sym).count();
        let kept = chars[i..j].iter().filter(|&&c| lower_byte(c) == letter).count();
        bits += if kept == 0 { 1.0 } else { variation_bits(swapped, kept) };
    }
    bits
}

// ─── Words of other languages ────────────────────────────────────────

/// CJK ideographs, kana and Hangul: no letter runs (Chinese characters have
/// their own model, kana and Hangul count as random characters).
fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x1100..=0x11FF | 0x3040..=0x30FF | 0x3130..=0x318F | 0x31F0..=0x31FF
        | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xAC00..=0xD7AF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F)
}

/// Words the dictionaries do not know, in any language:
///
/// - a run of ≥ 3 Latin, Cyrillic or Arabic letters (a whole run of 2-4
///   letters with more slack; accents folded, an apostrophe or Arabic mark
///   inside counts 1 bit) that its script's letter-pair model finds
///   word-like, at the cheaper of the model's price and one word of an
///   everyday vocabulary per started 8 letters ([`WORD_BITS`]); the models
///   are trained on Wikipedia words of eight languages, the English lists
///   and the app's translations (`core/scripts/build-passphrase-languages.py`);
/// - a run of ≥ 2 letters of an alphabet without a model (Greek, Hebrew,
///   Devanagari, Thai, ...) as such words: random letters of those scripts
///   are rare in passphrases.
fn word_like_matches(chars: &[char], push: &mut impl Push) {
    use languages::Sym;
    let n = chars.len();
    let models = languages::models();
    let syms = languages::model_syms(chars);
    let model_of = |k: usize| match syms[k] {
        Some(Sym::Letter(m, _)) => Some(m),
        _ => None,
    };
    let mut a = 0;
    while a < n {
        let Some(m) = model_of(a) else {
            a += 1;
            continue;
        };
        let b = (a..n)
            .find(|&k| match syms[k] {
                Some(Sym::Letter(mm, _)) => mm != m,
                Some(Sym::Joiner) => false,
                None => true,
            })
            .unwrap_or(n);
        let model = &models[m];
        for i in (a..b).filter(|&k| model_of(k).is_some()) {
            let Some(Sym::Letter(_, first)) = syms[i] else { continue };
            let (mut last, mut inner, mut letters, mut joiners) = (first, 0.0, 1usize, 0usize);
            // Case and accents counted as the piece grows (not per piece).
            let first_upper = chars[i].is_uppercase();
            let (mut upper, mut lower) = (first_upper as usize, chars[i].is_lowercase() as usize);
            let mut accents = is_accented(chars[i]) as usize;
            for j in i + 1..=b.min(i + MAX_PIECE_CHARS) {
                if j > i + 1 {
                    let c = chars[j - 1];
                    match syms[j - 1] {
                        Some(Sym::Letter(_, l)) => {
                            inner += model.pair(last, l);
                            last = l;
                            letters += 1;
                            upper += c.is_uppercase() as usize;
                            lower += c.is_lowercase() as usize;
                            accents += is_accented(c) as usize;
                        }
                        _ => {
                            joiners += 1;
                            continue;
                        }
                    }
                }
                // A whole run of 2-4 letters (between spaces, digits or
                // symbols) is most likely a short word (`mi`, `se`, `aus`):
                // allowed from 2 letters, with more slack for the word
                // boundaries that weigh heavily in short words.
                let short_run = i == a && j == b && letters <= 4;
                if letters < if short_run { 2 } else { 3 } {
                    continue;
                }
                let bits = model.pair(model.boundary(), first) + inner + model.pair(last, model.boundary());
                if model.word_like(bits, letters, if short_run { 2.0 } else { 0.0 }) {
                    let word = WORD_BITS * letters.div_ceil(WORD_LETTERS) as f64;
                    let case = caps_from_counts(upper, lower, first_upper, chars[j - 1].is_uppercase());
                    let extra = case + accents as f64 * ACCENT_BITS + joiners as f64;
                    push(i, j, bits.min(word) + extra, "word-like");
                }
            }
        }
        a = b;
    }
    let other = |c: char| c.is_alphabetic() && languages::model_letter(c).is_none() && !is_cjk(c);
    let mut a = 0;
    while a < n {
        if !other(chars[a]) {
            a += 1;
            continue;
        }
        let b = (a..n).find(|&k| !other(chars[k])).unwrap_or(n);
        if b - a >= 2 {
            let bits = WORD_BITS * (b - a).div_ceil(WORD_LETTERS) as f64 + caps_bits(&chars[a..b]);
            push(a, b, bits, "word-like");
        }
        a = b;
    }
}

// ─── Sequences and repeats ───────────────────────────────────────────

/// Runs of ≥ 3 letters or digits with a constant step of 1 to 3
/// (`abcd`, `4321`, `aceg`).
fn sequence_matches(chars: &[char], push: &mut impl Push) {
    let n = chars.len();
    let kind = |c: char| match c {
        'a'..='z' => Some(0),
        'A'..='Z' => Some(1),
        '0'..='9' => Some(2),
        _ => None,
    };
    for i in 0..n.saturating_sub(2) {
        let Some(k) = kind(chars[i]) else { continue };
        let step = chars[i + 1] as i32 - chars[i] as i32;
        if step == 0 || step.abs() > 3 || kind(chars[i + 1]) != Some(k) {
            continue;
        }
        let mut j = i + 2;
        while j < n && kind(chars[j]) == Some(k) && chars[j] as i32 - chars[j - 1] as i32 == step {
            j += 1;
        }
        if j - i < 3 {
            continue;
        }
        let first = chars[i];
        let base = if "aAzZ019".contains(first) {
            4.0
        } else if k == 2 {
            10.0
        } else {
            26.0
        };
        let direction = if step < 0 { 2.0 } else { 1.0 };
        push(i, j, lg(base * (j - i) as f64 * direction * step.abs() as f64), "sequence");
    }
}

/// One character ≥ 3 times (`aaaa`), or a unit of ≥ 2 characters ≥ 2 times
/// (`abcabc`, `1qaz1qaz`): the unit's own cost plus the repeat count.
fn repeat_matches(chars: &[char], depth: u8, push: &mut impl Push) {
    let n = chars.len();
    for i in 0..n {
        let mut j = i + 1;
        while j < n && chars[j] == chars[i] {
            j += 1;
        }
        if j - i >= 3 {
            push(i, j, lg(CLASS_SIZES[class_index(chars[i])] * (j - i) as f64), "repeat");
        }
    }
    if depth > 0 {
        return;
    }
    let mut unit_cost: HashMap<&[char], f64> = HashMap::new();
    for i in 0..n {
        for u in 2..=(n - i) / 2 {
            let unit = &chars[i..i + u];
            // Only primitive units: `abab` repeated is `ab` repeated, already
            // found (and pricing every multiple made `ab…ab` quadratic twice).
            if !is_primitive(unit) {
                continue;
            }
            let mut k = 1;
            while i + (k + 1) * u <= n && &chars[i + k * u..i + (k + 1) * u] == unit {
                k += 1;
            }
            if k >= 2 {
                let cost = *unit_cost.entry(unit).or_insert_with(|| split_bits(unit, depth + 1));
                push(i, i + k * u, cost + lg(k as f64), "repeat");
            }
        }
    }
}

/// Is `unit` not itself a repeat of a shorter unit?
fn is_primitive(unit: &[char]) -> bool {
    let u = unit.len();
    !(1..u).any(|d| u.is_multiple_of(d) && (d..u).all(|k| unit[k] == unit[k - d]))
}

/// Emoji clusters (`👍🏽`, `👨‍👩‍👧`, a flag): one piece each at
/// [`EMOJI_BITS`], whatever the number of code points.
fn emoji_matches(chars: &[char], push: &mut impl Push) {
    let n = chars.len();
    let regional = |c: char| matches!(c as u32, 0x1F1E6..=0x1F1FF);
    let mut i = 0;
    while i < n {
        if !is_emoji(chars[i]) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        if regional(chars[i]) && j < n && regional(chars[j]) {
            j += 1;
        }
        while j < n && is_zero_width(chars[j]) {
            // A joiner followed by an emoji continues the cluster.
            if chars[j] == '\u{200D}' && j + 1 < n && is_emoji(chars[j + 1]) {
                j += 2;
            } else {
                j += 1;
            }
        }
        push(i, j, EMOJI_BITS, "emoji");
        i = j;
    }
}

// ─── Keyboard walks ──────────────────────────────────────────────────

struct Layout {
    /// Character → (row, column, typed with shift).
    keys: HashMap<char, (i32, i32, bool)>,
    /// Neighbour offsets (row, column); a walk turns when the offset changes.
    dirs: &'static [(i32, i32)],
    /// Number of keys.
    starts: f64,
    /// Average number of neighbours per key.
    degree: f64,
}

/// Staggered keyboard rows: a key at (r, x) touches (r, x±1), (r−1, x),
/// (r−1, x+1), (r+1, x−1), (r+1, x).
const SLANTED: [(i32, i32); 6] = [(0, -1), (0, 1), (-1, 0), (-1, 1), (1, -1), (1, 0)];
/// Number pad: a key touches all eight around it.
const ALIGNED: [(i32, i32); 8] = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)];

/// (unshifted row, shifted row, column of the first key)
type Rows = &'static [(&'static str, &'static str, i32)];

const QWERTY: Rows = &[
    ("`1234567890-=", "~!@#$%^&*()_+", 0),
    ("qwertyuiop[]\\", "QWERTYUIOP{}|", 1),
    ("asdfghjkl;'", "ASDFGHJKL:\"", 1),
    ("zxcvbnm,./", "ZXCVBNM<>?", 1),
];
const QWERTZ: Rows = &[
    ("^1234567890ß´", "°!\"§$%&/()=?`", 0),
    ("qwertzuiopü+", "QWERTZUIOPÜ*", 1),
    ("asdfghjklöä#", "ASDFGHJKLÖÄ'", 1),
    ("<yxcvbnm,.-", ">YXCVBNM;:_", 0),
];
const AZERTY: Rows = &[
    ("²&é\"'(-è_çà)=", "~1234567890°+", 0),
    ("azertyuiop^$", "AZERTYUIOP¨£", 1),
    ("qsdfghjklmù*", "QSDFGHJKLM%µ", 1),
    ("<wxcvbn,;:!", ">WXCVBN?./§", 0),
];
const KEYPAD: Rows = &[("789", "789", 0), ("456", "456", 0), ("123", "123", 0), ("0", "0", 0)];

fn build_layout(rows: Rows, dirs: &'static [(i32, i32)]) -> Layout {
    let mut keys = HashMap::new();
    let mut cells = HashSet::new();
    for (r, &(plain, shifted, x0)) in rows.iter().enumerate() {
        for (k, (a, b)) in plain.chars().zip(shifted.chars()).enumerate() {
            let cell = (r as i32, x0 + k as i32);
            cells.insert(cell);
            keys.insert(b, (cell.0, cell.1, b != a));
            keys.insert(a, (cell.0, cell.1, false));
        }
    }
    let links: usize = cells
        .iter()
        .map(|&(r, x)| dirs.iter().filter(|&&(dr, dx)| cells.contains(&(r + dr, x + dx))).count())
        .sum();
    Layout { keys, dirs, starts: cells.len() as f64, degree: links as f64 / cells.len() as f64 }
}

fn layouts() -> &'static [Layout; 4] {
    static L: OnceLock<[Layout; 4]> = OnceLock::new();
    L.get_or_init(|| {
        [
            build_layout(QWERTY, &SLANTED),
            build_layout(QWERTZ, &SLANTED),
            build_layout(AZERTY, &SLANTED),
            build_layout(KEYPAD, &ALIGNED),
        ]
    })
}

/// Walks of ≥ 4 neighbouring keys on any layout (`qwer`, `zaq1`, `7412`;
/// three keys turn up by chance in random characters):
/// zxcvbn's count of walks up to this length and number of turns.
fn spatial_matches(chars: &[char], push: &mut impl Push) {
    let n = chars.len();
    for layout in layouts() {
        for i in 0..n.saturating_sub(3) {
            let Some(&(_, _, first_shift)) = layout.keys.get(&chars[i]) else { continue };
            let mut shifted = first_shift as usize;
            let mut turns = 0;
            let mut last_dir = None;
            let mut j = i + 1;
            while j < n {
                let (Some(&(r0, x0, _)), Some(&(r1, x1, s1))) = (layout.keys.get(&chars[j - 1]), layout.keys.get(&chars[j]))
                else {
                    break;
                };
                let Some(dir) = layout.dirs.iter().position(|&d| d == (r1 - r0, x1 - x0)) else { break };
                if last_dir != Some(dir) {
                    turns += 1;
                    last_dir = Some(dir);
                }
                shifted += s1 as usize;
                j += 1;
            }
            if j - i >= 4 {
                push(i, j, spatial_bits(layout, j - i, turns, shifted), "keyboard");
            }
        }
    }
}

fn spatial_bits(layout: &Layout, len: usize, turns: usize, shifted: usize) -> f64 {
    let mut guesses = 0.0;
    for i in 2..=len {
        let mut degree_pow = 1.0;
        for t in 1..=turns.min(i - 1) {
            degree_pow *= layout.degree;
            guesses += binom(i - 1, t - 1) * layout.starts * degree_pow;
        }
    }
    let kept = len - shifted;
    let mut bits = lg(guesses);
    if shifted > 0 {
        bits += if kept == 0 { 1.0 } else { variation_bits(shifted, kept) };
    }
    bits
}

// ─── Years and dates ─────────────────────────────────────────────────

fn year_space(year: i32) -> f64 {
    (year - REFERENCE_YEAR).abs().max(MIN_YEAR_SPACE) as f64
}

/// A date's year from its digits: four digits 1900-2099, two digits as
/// 19xx/20xx (below 50: 20xx).
fn date_year(digits: &[char]) -> Option<i32> {
    let v = number(digits)?;
    match digits.len() {
        4 if (1900..=2099).contains(&v) => Some(v),
        2 => Some(if v < 50 { 2000 + v } else { 1900 + v }),
        _ => None,
    }
}

fn number(digits: &[char]) -> Option<i32> {
    digits.iter().try_fold(0i32, |v, c| c.to_digit(10).map(|d| v * 10 + d as i32))
}

/// The year of a valid day-month-year, month-day-year or year-month-day.
fn date_parts_year(a: &[char], b: &[char], c: &[char]) -> Option<i32> {
    let day = |p: &[char]| p.len() <= 2 && number(p).is_some_and(|v| (1..=31).contains(&v));
    let month = |p: &[char]| p.len() <= 2 && number(p).is_some_and(|v| (1..=12).contains(&v));
    let day_month = (day(a) && month(b)) || (month(a) && day(b));
    if let Some(y) = date_year(c).filter(|_| day_month) {
        return Some(y);
    }
    if month(b) && day(c) {
        return date_year(a);
    }
    None
}

/// Years (`1987`), dates without separators (`010190`, `19900101`) and with
/// one separator twice (`1.1.1990`, `1990-01-01`).
fn date_matches(chars: &[char], push: &mut impl Push) {
    let n = chars.len();
    let is_digit = |c: char| c.is_ascii_digit();
    for i in 0..n {
        if let Some(y) = chars.get(i..i + 4).and_then(number).filter(|y| (1900..=2099).contains(y)) {
            push(i, i + 4, lg(year_space(y)), "year");
        }
        // Digits only, 4 to 8 of them, split into parts of 1, 2 or 4.
        for len in 4..=8 {
            if i + len > n || !chars[i..i + len].iter().all(|&c| is_digit(c)) {
                break;
            }
            let s = &chars[i..i + len];
            let mut best: Option<f64> = None;
            for la in [1, 2, 4] {
                for lb in [1, 2, 4] {
                    if la + lb >= len {
                        continue;
                    }
                    let lc = len - la - lb;
                    if ![1, 2, 4].contains(&lc) {
                        continue;
                    }
                    if let Some(y) = date_parts_year(&s[..la], &s[la..la + lb], &s[la + lb..]) {
                        let bits = lg(365.0 * year_space(y));
                        best = Some(best.map_or(bits, |b: f64| b.min(bits)));
                    }
                }
            }
            if let Some(bits) = best {
                push(i, i + len, bits, "date");
            }
        }
        // digits sep digits sep digits, one separator character twice.
        let run = |from: usize| (from..n).take_while(|&k| is_digit(chars[k])).count();
        let la = run(i);
        if !(1..=4).contains(&la) || (i > 0 && is_digit(chars[i - 1])) {
            continue;
        }
        let s1 = i + la;
        if s1 >= n || !DATE_SEPARATORS.contains(&chars[s1]) {
            continue;
        }
        let lb = run(s1 + 1);
        let s2 = s1 + 1 + lb;
        if !(1..=2).contains(&lb) || s2 >= n || chars[s2] != chars[s1] {
            continue;
        }
        let lc = run(s2 + 1);
        if !(1..=4).contains(&lc) {
            continue;
        }
        let end = s2 + 1 + lc;
        if let Some(y) = date_parts_year(&chars[i..s1], &chars[s1 + 1..s2], &chars[s2 + 1..end]) {
            push(i, end, lg(365.0 * year_space(y)) + 2.0, "date");
        }
    }
}

// ─── Tests ───────────────────────────────────────────────────────────

/// The pieces the estimate chose, for test messages and calibration.
#[cfg(test)]
fn explain(p: &str) -> String {
    let chars: Vec<char> = p.chars().take(MAX_ANALYZED_CHARS).collect();
    let mut trace = Vec::new();
    split(&chars, 0, Some(&mut trace));
    trace.iter().map(|(t, kind, bits)| format!("{t:?} {kind} {bits:.1}")).collect::<Vec<_>>().join(" + ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(p: &str) -> u8 {
        passphrase_strength(p).level
    }

    fn bits(p: &str) -> f64 {
        passphrase_strength(p).bits
    }

    #[test]
    fn empty_is_weak_zero() {
        assert_eq!(passphrase_strength(""), PassphraseStrength { level: 0, bits: 0.0 });
    }

    #[test]
    fn common_and_patterned_passwords_are_weak() {
        for p in [
            "password", "123456", "qwerty", "iloveyou", "Password1", "P@ssw0rd!", "letmein123",
            "Sunshine2019!", "qwertz123456", "aaaaaaaaaaaa", "abcdefghijkl", "01.01.1990",
            "19900101", "zaq12wsx", "1qaz2wsx3edc", "Phasm2026!", "dragon123dragon123",
            "asdfghjkl", "Michael1987", "trustno1", "k7R#mQ",
        ] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits", bits(p));
        }
    }

    #[test]
    fn generated_word_passphrases_score_the_generator() {
        let per_word = lg(data::data().eff.len() as f64);
        assert_eq!(data::data().eff.len(), 1294);
        // Different generator words that are no published example.
        let four = "acid-zebra-yoga-wolf";
        let six = "acid-zebra-yoga-wolf-lemon-cedar";
        let eight = "acid-zebra-yoga-wolf-lemon-cedar-mango-robin";
        assert!((bits(four) - 4.0 * per_word).abs() < 1e-9);
        assert!((bits(six) - 6.0 * per_word).abs() < 1e-9);
        assert!((bits(eight) - 8.0 * per_word).abs() < 1e-9);
        assert_eq!((level(four), level(six), level(eight)), (1, 2, 3));
        // Capitals and another separator cost the attacker a little more.
        let caps = "Acid-Zebra-Yoga-Wolf-Lemon-Cedar";
        assert!((bits(caps) - 6.0 * (per_word + 1.0)).abs() < 1e-9);
        assert!((bits("acid zebra yoga wolf lemon cedar") - (6.0 * per_word + 1.0)).abs() < 1e-9);
        // Two words are no generated passphrase; a stray word breaks the rule.
        assert!(generated_words_bits(&"tulip-frost".chars().collect::<Vec<_>>()).is_none());
        assert!(generated_words_bits(&"tulip-frost-mango-xqzv".chars().collect::<Vec<_>>()).is_none());
    }

    #[test]
    fn generated_char_passphrases_are_strong() {
        let cap = 12.0 * lg(GENERATOR_ALPHABET);
        for p in ["Zq8!vT3@hN6=", "b$9Wm+4Kx?eR", "H2&pw7%Lq-Yd", "x4G=tK9!bQ2w"] {
            let b = bits(p);
            assert!(b <= cap + 1e-9, "{p}: {b:.1}");
            assert_eq!(level(p), 2, "{p}: {b:.1} bits");
        }
        for p in ["x4G=tK9!bQ2wT4!s", "Zq8!vT3@hN6=bW2%9x"] {
            assert_eq!(level(p), 3, "{p}: {:.1} bits", bits(p));
        }
    }

    /// The apps' 12-character generator (iOS `generateCharPassphrase`,
    /// Android `EFFWordList.kt`): one lower, one upper, one digit, two
    /// different symbols, seven letters or digits, shuffled. Almost every
    /// draw reads Strong; the apps draw again until one does
    /// (`PassphraseMeter.strongCharPassphrase`), which must stay rare.
    #[test]
    fn generated_char_strings_rarely_redrawn() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut pick = |n: usize| {
            // splitmix64; the modulo bias is irrelevant here.
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) % n as u64) as usize
        };
        let lower: Vec<char> = ('a'..='z').collect();
        let upper: Vec<char> = ('A'..='Z').collect();
        let digits: Vec<char> = ('0'..='9').collect();
        let symbols: Vec<char> = GENERATOR_SYMBOLS.chars().collect();
        let fill: Vec<char> = lower.iter().chain(&upper).chain(&digits).copied().collect();
        let draws = 20_000;
        let mut redraws = 0;
        for _ in 0..draws {
            let mut c = vec![lower[pick(26)], upper[pick(26)], digits[pick(10)]];
            let s1 = pick(11);
            let mut s2 = pick(10);
            if s2 >= s1 {
                s2 += 1;
            }
            c.push(symbols[s1]);
            c.push(symbols[s2]);
            for _ in 0..7 {
                c.push(fill[pick(62)]);
            }
            for i in (1..12).rev() {
                c.swap(i, pick(i + 1));
            }
            let p: String = c.iter().collect();
            let s = passphrase_strength(&p);
            assert!(s.level >= 1, "{p}: {:.1} bits = {}", s.bits, explain(&p));
            if s.level < 2 {
                redraws += 1;
            }
        }
        println!("generated 12-character passphrases redrawn: {redraws} of {draws}");
        assert!(redraws * 200 < draws, "{redraws} of {draws} redrawn");
    }

    #[test]
    fn generator_shape_does_not_hide_human_patterns() {
        for p in ["Password12!@", "Sunshine20#$", "Abcd1234!@xy", "Qwer56$%tyui", "Hamburg1987!?"] {
            assert!(level(p) <= 1, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        assert!(bits("Zq8!vT3@hN6=") >= GENERATED_CHARS_BITS);
    }

    /// Generator-shaped strings people make (review 2026-11-29): a toggled-
    /// case word, a repeated unit, short names. None may get the 72 bits.
    #[test]
    fn generator_shape_lift_needs_no_human_pattern() {
        for p in ["PaSsWoRd4!?k", "MiChAeL7!?qz", "Ab12Ab12#?xy", "Mia+Leo=2Max", "Tom&Ann#2Kid"] {
            assert!(bits(p) < GENERATED_CHARS_BITS, "{p}: {:.1} bits = {}", bits(p), explain(p));
            assert!(level(p) <= 1, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
    }

    /// Example passphrases people have seen read Weak, and a repeated word
    /// is not a generated passphrase.
    #[test]
    fn published_examples_and_repeated_words() {
        for p in ["tulip-frost-mango-robin-cedar-lemon", "Tulip-Frost-Mango-Robin-Cedar-Lemon", "tulip-frost-mango-robin",
                  "k7R#mQ2x=pLw", "amber-falcon-river", "paper-tulip-moon", "coral-badge-steam-olive",
                  "correct horse battery staple", "Tr0ub4dor&3"] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        assert!(level("acid-acid-acid-acid-acid-acid") <= 1, "{}", explain("acid-acid-acid-acid-acid-acid"));
        assert!(generated_words_bits(&"acid-acid-zebra-yoga".chars().collect::<Vec<_>>()).is_none());
        // Six different generator words keep the generator's exact score.
        let per_word = data::data().eff_bits;
        assert!((bits("acid-zebra-yoga-tulip-frost-mango") - 6.0 * per_word).abs() < 1e-9);
    }

    /// Past the 128th character the price follows the analysed part: a held
    /// key or a repeated word stays cheap, however long.
    #[test]
    fn long_repetitive_input_stays_weak() {
        for p in ["a".repeat(200), "password".repeat(25), "ab".repeat(300), "abc".repeat(1000), "ab".repeat(2100)] {
            assert_eq!(level(&p), 0, "{} chars: {:.1} bits", p.chars().count(), bits(&p));
        }
        // A repeated random string past 128 adds only the repeat count.
        let unit = "x4G=tK9!bQ2w";
        assert!(bits(&unit.repeat(40)) < bits(&unit.repeat(11)) + 2.0);
        // Random characters past 128 still count, at the analysed part's average.
        let mut x = 12345u32;
        let random: String = (0..300)
            .map(|_| {
                x = x.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                b"abcdefghijkmnopqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"[(x >> 16) as usize % 57] as char
            })
            .collect();
        let head = bits(&random[..128]);
        assert!(bits(&random) > head * 2.0, "{:.1} vs {:.1}", bits(&random), head);
    }

    #[test]
    fn emoji_joiners_and_combining_marks() {
        // Two emoji clusters (15 code points) are two picks, not 15 characters.
        let family = "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}\u{1F469}\u{200D}\u{2764}\u{FE0F}\u{200D}\u{1F48B}\u{200D}\u{1F468}";
        assert!(bits(family) < 32.0, "{:.1} bits = {}", bits(family), explain(family));
        assert!(bits("\u{1F44D}\u{1F3FD}") < 17.0, "{}", explain("\u{1F44D}\u{1F3FD}"));
        // A decomposed München (u + U+0308) reads like the composed one.
        let nfd = "Mu\u{0308}nchen";
        assert!((bits(nfd) - bits("München")).abs() < 1e-9, "{} | {}", explain(nfd), explain("München"));
        assert!(explain(nfd).contains(" word "), "{}", explain(nfd));
    }

    #[test]
    fn separators_apostrophes_marks_and_persian() {
        // Two-letter words between any word separators are words.
        for p in ["eu te amo", "eu-te-amo", "eu_te_amo"] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        // ... but not alone, nor glued to other letters.
        assert!(!explain("xte amo").contains("\"te\" word"), "{}", explain("xte amo"));
        assert!(!explain("te").contains(" word "), "{}", explain("te"));
        // An apostrophe inside a word joins it, for the dictionary too.
        for p in ["пам'ять", "пам\u{2019}ять", "пам\u{02BC}ять", "aujourd'hui"] {
            assert!(explain(p).contains(" word "), "{p}: {}", explain(p));
        }
        // Vocalised Arabic matches like plain Arabic.
        let plain = "مدرسة";
        let vocalised = "مَدْرَسَة";
        assert!((bits(vocalised) - bits(plain)).abs() < 1e-9, "{} | {}", explain(vocalised), explain(plain));
        // Persian letters get the Arabic letter model, not the 15-bit fallback per run.
        assert!(explain("کتابخانه").contains("word"), "{}", explain("کتابخانه"));
    }

    /// Nasty input never panics (the mobile builds abort on a panic).
    #[test]
    fn adversarial_input_does_not_panic() {
        let mut cases: Vec<String> = [
            "\0", "\0\0abc\0", "\u{200D}", "\u{200D}\u{200D}\u{FE0F}", "\u{0308}", "\u{0308}a", "a\u{0308}\u{0308}",
            "\u{064E}", "\u{064E}مدرسة\u{064E}", "'", "'abc'", "a'", "''''", "\u{02BC}", "-", "- - -", "\u{1F1E9}",
            "\u{1F1E9}\u{1F1EA}\u{1F1EB}", "\u{1F3FD}", "\u{E0067}\u{E007F}", "1qaz!QAZ", "\u{10FFFF}\u{1F600}",
            "ـــ", "\u{0640}a\u{0640}", "ab\u{200D}cd", "日本語のテキスト", "한국어 텍스트",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        // Multi-byte characters across the 128 and 4096 boundaries.
        cases.push("a".repeat(127) + "\u{1F600}\u{200D}\u{1F600}");
        cases.push("\u{1F600}".repeat(130));
        cases.push("я".repeat(4095) + "\u{0308}\u{0308}");
        cases.push("\u{10348}".repeat(5000));
        for p in &cases {
            let s = passphrase_strength(p);
            assert!(s.bits.is_finite() && s.bits >= 0.0, "{p:?}: {}", s.bits);
        }
    }

    /// Worst cases within the 128-character cap stay cheap enough for a
    /// keystroke (generous bound for debug builds; release is ~10× faster).
    #[test]
    fn adversarial_input_is_fast() {
        let _ = passphrase_strength("warm");
        let mut worst = (0.0, String::new());
        for p in ["an".repeat(64), "a".repeat(128), "ab".repeat(64), "abc".repeat(42), "1!|7".repeat(32),
                  "woaini".repeat(21), "ghbdtn".repeat(21), "аб".repeat(64), "我爱".repeat(64), "a".repeat(4096)] {
            let t = std::time::Instant::now();
            let _ = passphrase_strength(&p);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            assert!(ms < 400.0, "{p:.12}…: {ms:.0} ms");
            if ms > worst.0 {
                worst = (ms, p.chars().take(12).collect());
            }
        }
        println!("slowest adversarial input: {:.2} ms ({}…)", worst.0, worst.1);
    }

    #[test]
    fn human_phrases_are_not_rated_very_strong() {
        for p in ["MyDogRex2019!", "correct horse battery staple", "ILoveMyCat2020", "Summer2024!Summer2024!"] {
            assert!(level(p) <= 1, "{p}: {:.1} bits", bits(p));
        }
    }

    #[test]
    fn l33t_and_reversal_are_seen_through() {
        assert!(bits("p4ssw0rd") < 10.0, "{}", bits("p4ssw0rd"));
        assert!(bits("drowssap") < 10.0, "{}", bits("drowssap"));
    }

    #[test]
    fn dates_and_years() {
        assert!(bits("1990") < 8.0);
        for p in ["01.01.1990", "1990-01-01", "12/31/99", "010190", "19900101"] {
            assert!(bits(p) < 20.0, "{p}: {:.1}", bits(p));
        }
    }

    #[test]
    fn keyboard_layouts_are_consistent() {
        for rows in [QWERTY, QWERTZ, AZERTY, KEYPAD] {
            for &(a, b, _) in rows {
                assert_eq!(a.chars().count(), b.chars().count(), "{a}");
            }
        }
        let l = layouts();
        assert!(l[0].degree > 3.0 && l[0].degree < 6.0, "{}", l[0].degree);
        assert!(bits("qwertyuiop") < 15.0, "{}", bits("qwertyuiop"));
        assert!(bits("yxcvbnm") < 15.0, "{}", bits("yxcvbnm"));
        assert!(bits("azertyuiop") < 15.0, "{}", bits("azertyuiop"));
    }

    #[test]
    fn words_of_other_languages() {
        // Phrases in other languages are not rated like random characters.
        for p in ["Grüße aus München 2024", "mein-geheimes-passwort", "mi perro se llama max", "Привет мир 2024",
                  "je t'aime mon amour", "Καλημέρα κόσμε", "don't panic 2024"] {
            assert!(level(p) <= 2, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        assert_eq!(level("пароль123"), 0, "{}", explain("пароль123"));
        assert_eq!(level("Schatzi2024"), 0);
        // Accents fold for dictionary lookups: café is the word cafe, plus a bit.
        assert!((bits("café") - bits("cafe") - ACCENT_BITS).abs() < 1e-9, "{} {}", explain("café"), explain("cafe"));
        // Random letters stay random.
        assert!(bits("kxqvbmzwtrlp") > 50.0, "{}", explain("kxqvbmzwtrlp"));
    }

    #[test]
    fn dictionaries_of_eight_languages() {
        // "password" and its like in the dictionary languages: Weak.
        for p in ["contraseña2024", "Passwort123", "motdepasse", "parola123", "senha123", "пароль123",
                  "кохання2020", "مرحبا123", "ich liebe dich", "muenchen1990", "Привет мир 2024"] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        // Two-letter words between spaces are dictionary words.
        for p in ["eu te amo", "ti amo amore mio"] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        // An elided word (t'aime) is priced as an unknown word.
        assert!(level("je t'aime mon amour") <= 1, "{}", explain("je t'aime mon amour"));
        // Grüße is rare in Wikipedia (no dictionary word), the rest is.
        assert!(level("Grüße aus München 2024") <= 1, "{}", explain("Grüße aus München 2024"));
        // Common words are dictionary words, not word-like guesses.
        for p in ["corazón", "wohnung", "giornata", "obrigado", "maison", "человек", "любовь", "مدرسة",
                  "hallo", "привет", "люблю", "contraseña"] {
            assert!(explain(p).contains(" word "), "{p}: {}", explain(p));
        }
    }

    #[test]
    fn keyboard_layout_words() {
        // человек (person) and москва typed with the keyboard on a Latin
        // layout (ghbdtn = привет and cjkywt = солнце are common passwords).
        for p in ["xtkjdtr", "vjcrdf"] {
            assert!(explain(p).contains("layout"), "{p}: {}", explain(p));
            assert_eq!(level(p), 0, "{p}: {:.1} bits", bits(p));
        }
    }

    #[test]
    fn chinese_in_characters_and_pinyin() {
        // Everyday sentences (Tatoeba) price wo, ni, ai and 我爱你 as common.
        for p in ["zhangwei88", "woshizhongguoren", "woaini1314", "我爱你中国"] {
            assert_eq!(level(p), 0, "{p}: {:.1} bits = {}", bits(p), explain(p));
        }
        assert!(explain("zhangwei").contains("pinyin"), "{}", explain("zhangwei"));
        assert!(explain("woaini").contains("pinyin"), "{}", explain("woaini"));
        // Rare characters in a row are not text.
        assert!(bits("鼹鼯鼷鼸鼶鼵") > 60.0, "{}", explain("鼹鼯鼷鼸鼶鼵"));
    }

    #[test]
    fn random_letters_of_other_scripts_stay_random() {
        assert!(bits("жщфъыэцхюзд") > 45.0, "{}", explain("жщфъыэцхюзд"));
        assert!(bits("ظغضذثصقطخحج") > 45.0, "{}", explain("ظغضذثصقطخحج"));
    }

    #[test]
    fn latin_fold_table() {
        for (c, b) in [('ü', 'u'), ('ß', 's'), ('Ł', 'L'), ('é', 'e'), ('ế', 'e'), ('Ø', 'O'), ('ñ', 'n'), ('ı', 'i')] {
            assert_eq!(fold_letter(c), Some(b), "{c}");
        }
        assert_eq!(fold_letter('×'), None);
        assert_eq!(fold_letter('ж'), None);
    }

    #[test]
    fn deterministic_and_bounded() {
        let long: String = "x4G=tK9!bQ2w".repeat(400);
        let a = passphrase_strength(&long);
        assert_eq!(a, passphrase_strength(&long));
        assert!(a.bits.is_finite() && a.level == 3);
        // More than MAX_COUNTED_CHARS adds nothing.
        let longer: String = "x4G=tK9!bQ2w".repeat(800);
        assert_eq!(passphrase_strength(&longer), passphrase_strength(&longer[..MAX_COUNTED_CHARS]));
    }

    #[test]
    fn fast_enough_for_every_keystroke() {
        let p = "Tr0ub4dor&3-correct-horse-battery-staple-1qaz2wsx-19900101-aaaa-abcabc-P@ssw0rd!-xyz";
        let _ = passphrase_strength(p); // build the tables
        // The fastest of several rounds: other load on the machine only slows
        // some rounds down.
        let per = (0..5)
            .map(|_| {
                let t = std::time::Instant::now();
                for _ in 0..4 {
                    let _ = passphrase_strength(p);
                }
                t.elapsed().as_secs_f64() / 4.0
            })
            .fold(f64::INFINITY, f64::min);
        // Generous for debug builds; release is far below a millisecond.
        assert!(per < 0.02, "{:.2} ms", per * 1e3);
    }
}

#[cfg(test)]
mod calibration {
    use super::*;

    /// `cargo test -p phasm-core --lib passphrase::calibration -- --ignored --nocapture`:
    /// the estimate for a spread of examples, to eyeball after a change.
    #[test]
    #[ignore]
    fn print_examples() {
        for p in [
            "password", "P@ssw0rd!", "Sunshine2019!", "MyDogRex2019!", "ILoveMyCat2020",
            "correct horse battery staple", "Tr0ub4dor&3", "qwertz123456", "Phasm2026!",
            "Hamburg1987", "Schatzi2024", "mein-geheimes-passwort", "JustinBieber4ever",
            "coral-badge-steam-olive", "tulip-frost-mango-robin-cedar-lemon",
            "Tulip-Frost-Mango-Robin-Cedar-Lemon", "k7R#mQ2x=pLw", "k7R#mQ2x=pLwT4!s",
            "kxqvbmzwtrlp", "Kx7qvB2mzw", "the quick brown fox jumps over the lazy dog",
            "ThisIsMySecretPassphraseForPhasm", "Grüße aus München 2024", "mi perro se llama max",
            "je t'aime mon amour", "don't panic 2024", "szczęście2020!", "Привет мир 2024", "пароль123", "Καλημέρα κόσμε",
            "contraseña2024", "Passwort123", "ich liebe dich", "ti amo amore mio", "eu te amo", "ghbdtn", "gfhjkm2020",
            "woaini1314", "zhangwei88", "zhangwei", "xtkjdtr", "vjcrdf", "我爱你中国", "مرحبا123", "كلمة السر", "кохання2020", "muenchen1990",
            "acid-zebra-yoga-wolf-lemon-cedar", "x4G=tK9!bQ2w", "x4G=tK9!bQ2wT4!s", "PaSsWoRd4!?k", "Mia+Leo=2Max",
            "acid-acid-acid-acid-acid-acid", "Mu\u{0308}nchen", "\u{1F436}\u{1F431}\u{1F42D}\u{1F439}", "کتابخانه من",
            "пам\u{02BC}ять 2024", "eu-te-amo",
        ] {
            let s = passphrase_strength(p);
            println!("{:>9.4} bits  level {}  {p}", s.bits, s.level);
            println!("              {}", explain(p));
        }
        let p = "Tr0ub4dor&3-correct-horse-battery-staple-1qaz2wsx-19900101-aaaa-abcabc-P@ssw0rd!-xyz";
        let t = std::time::Instant::now();
        for _ in 0..100 {
            let _ = passphrase_strength(p);
        }
        println!("{:.3} ms per call ({} chars)", t.elapsed().as_secs_f64() * 10.0, p.chars().count());
    }
}
