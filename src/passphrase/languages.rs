// Copyright (c) 2026 Christoph Gaffga
// SPDX-License-Identifier: GPL-3.0-only
// https://github.com/cgaffga/phasmcore

//! Languages beyond English, from Wikipedia word counts and Unicode data
//! (`core/scripts/build-passphrase-languages.py`; only counts and letter
//! statistics are kept, never text):
//!
//! - dictionaries of the 10,000 most frequent words of Spanish, German,
//!   Italian, Portuguese, French, Russian, Ukrainian and Arabic, merged into
//!   the meter's ranked lists;
//! - letter-pair models for Latin, Cyrillic and Arabic letters: whether an
//!   unknown run of letters looks like a word;
//! - a Chinese character model (frequent characters and character pairs) and
//!   a pinyin model (Mandarin syllables and syllable pairs, from the
//!   characters' Unihan readings): Chinese passphrases are mostly typed in
//!   pinyin (`woaini1314`);
//! - the Russian, Ukrainian and Arabic keyboard layouts: a word of those
//!   languages typed with the layout switched to Latin (`ghbdtn` = привет).

use std::collections::HashMap;
use std::sync::OnceLock;

use super::data::{data, syllable_key};
use super::{caps_bits, fold_letter, is_combining, is_zero_width, narrow, Push, MAX_PIECE_CHARS, MAX_TOKEN_LEN};

/// Which language model or layout an attacker picked: one bit.
const LANGUAGE_BITS: f64 = 1.0;
/// A character pair the Chinese model does not list: the second character's
/// own price plus this.
const HAN_BACKOFF_BITS: f64 = 1.0;
/// The longest Mandarin syllable (`zhuang`).
const SYLLABLE_MAX: usize = 6;

// ─── Normalisation (the build script does the same) ──────────────────

const CYRILLIC: &str = "абвгдежзийклмнопрстуфхцчшщъыьэюяіїєґ";
const ARABIC: &str = "ءابتثجحخدذرزسشصضطظعغفقكلمنهوي";

/// A Cyrillic letter in lower case, ё as е.
fn cyrillic(c: char) -> Option<char> {
    let mut lower = c.to_lowercase();
    let l = lower.next()?;
    if lower.next().is_some() {
        return None;
    }
    let l = if l == 'ё' { 'е' } else { l };
    CYRILLIC.contains(l).then_some(l)
}

/// Arabic marks spelling may leave out: honorific signs, harakat, the
/// superscript alef, Quranic annotation marks, the tatweel.
pub(super) fn arabic_mark(c: char) -> bool {
    matches!(c as u32, 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06ED | 0x0640)
}

/// An Arabic letter normalised: one alef, ى/ي, ة/ه, ؤ/و, ئ/ي; Persian and
/// Urdu letters to their Arabic base (ی ے → ي, ک گ → ك, پ → ب, چ → ج,
/// ژ → ز, ہ ھ ۃ ۀ ە → ه, ٹ → ت, ڈ → د, ڑ → ر, ں → ن), so Persian and Urdu
/// words get the Arabic letter model.
fn arabic(c: char) -> Option<char> {
    let l = match c {
        'أ' | 'إ' | 'آ' | 'ٱ' => 'ا',
        'ى' | 'ی' | 'ے' | 'ۓ' | 'ئ' => 'ي',
        'ة' | 'ہ' | 'ھ' | 'ۃ' | 'ۀ' | 'ە' => 'ه',
        'ؤ' => 'و',
        'ک' | 'گ' => 'ك',
        'پ' => 'ب',
        'چ' => 'ج',
        'ژ' => 'ز',
        'ٹ' => 'ت',
        'ڈ' => 'د',
        'ڑ' => 'ر',
        'ں' => 'ن',
        _ => c,
    };
    ARABIC.contains(l).then_some(l)
}

/// An apostrophe that may sit inside a word (`don't`, `aujourd'hui`,
/// `пам'ять`, Ukrainian ʼ).
pub(super) fn is_apostrophe(c: char) -> bool {
    matches!(c, '\'' | '\u{2019}' | '\u{02BC}')
}

/// The bytes a dictionary lookup uses for `c`: a-z for Latin letters
/// (accents folded), other ASCII lower-cased, Cyrillic and Arabic
/// normalised. Arabic marks, combining marks (a decomposed `ü`) and joiners
/// (ZWJ, variation selectors) add no bytes; `false` = no dictionary form.
pub(super) fn dict_form(c: char, out: &mut Vec<u8>) -> bool {
    let mut push = |l: char| {
        let mut buf = [0u8; 4];
        out.extend_from_slice(l.encode_utf8(&mut buf).as_bytes());
    };
    if let Some(b) = fold_letter(c) {
        push(b.to_ascii_lowercase());
    } else if c.is_ascii() {
        push(c.to_ascii_lowercase());
    } else if let Some(l) = cyrillic(c).or_else(|| arabic(c)) {
        push(l);
    } else if !(arabic_mark(c) || is_combining(c) || is_zero_width(c)) {
        return false;
    }
    true
}

// ─── Letter-pair models ──────────────────────────────────────────────

pub(super) struct LetterModel {
    index: HashMap<char, usize>,
    /// Alphabet size; index `n` is the word boundary.
    n: usize,
    table: &'static [u8],
    /// Word-like when the model's bits ≤ `per_letter` × letters + `slack`.
    per_letter: f64,
    slack: f64,
}

impl LetterModel {
    /// -log2 P(next | previous) (eighths of a bit in the table).
    pub(super) fn pair(&self, previous: usize, next: usize) -> f64 {
        self.table[previous * (self.n + 1) + next] as f64 / 8.0
    }

    pub(super) fn boundary(&self) -> usize {
        self.n
    }

    pub(super) fn word_like(&self, bits: f64, letters: usize, extra_slack: f64) -> bool {
        bits <= self.per_letter * letters as f64 + self.slack + extra_slack
    }
}

pub(super) fn models() -> &'static [LetterModel; 3] {
    static M: OnceLock<[LetterModel; 3]> = OnceLock::new();
    M.get_or_init(|| {
        let d = data();
        [0, 1, 2].map(|k| {
            let t = &d.letters[k];
            LetterModel {
                index: t.alphabet.iter().enumerate().map(|(i, &c)| (c, i)).collect(),
                n: t.alphabet.len(),
                table: &t.table,
                per_letter: t.per_letter,
                slack: t.slack,
            }
        })
    })
}

/// A character's place in a letter run: a letter of model `m`, or a joiner
/// inside a word (an apostrophe between letters, an Arabic or combining
/// mark, a zero-width joiner).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Sym {
    Letter(usize, usize),
    Joiner,
}

/// The model letter `c` is: Latin (accents folded), Cyrillic, Arabic.
pub(super) fn model_letter(c: char) -> Option<(usize, usize)> {
    let m = models();
    if let Some(b) = fold_letter(c) {
        return Some((0, (b.to_ascii_lowercase() as u8 - b'a') as usize));
    }
    if let Some(l) = cyrillic(c) {
        return m[1].index.get(&l).map(|&k| (1, k));
    }
    arabic(c).and_then(|l| m[2].index.get(&l).map(|&k| (2, k)))
}

/// Each character as a letter of one of the models, a joiner between two
/// letters of the same model, or nothing.
pub(super) fn model_syms(chars: &[char]) -> Vec<Option<Sym>> {
    let n = chars.len();
    let letters: Vec<Option<(usize, usize)>> = chars.iter().map(|&c| model_letter(c)).collect();
    (0..n)
        .map(|k| {
            if let Some((m, l)) = letters[k] {
                return Some(Sym::Letter(m, l));
            }
            let model_at = |p: usize| letters[p].map(|(m, _)| m);
            let mark = |c: char| arabic_mark(c) || is_combining(c) || is_zero_width(c);
            let left = (0..k).rev().find(|&p| letters[p].is_some() || !mark(chars[p]));
            let right = (k + 1..n).find(|&p| letters[p].is_some() || !mark(chars[p]));
            let joins = match (left.and_then(model_at), right.and_then(model_at)) {
                (Some(a), Some(b)) => a == b,
                _ => false,
            };
            (joins && (is_apostrophe(chars[k]) || mark(chars[k]))).then_some(Sym::Joiner)
        })
        .collect()
}

// ─── Chinese ─────────────────────────────────────────────────────────

/// Chinese character → its index in the character model.
fn han_index() -> &'static HashMap<char, u16> {
    static H: OnceLock<HashMap<char, u16>> = OnceLock::new();
    H.get_or_init(|| data().han.symbols.iter().enumerate().map(|(k, &c)| (c, k as u16)).collect())
}

pub(super) fn is_han(c: char) -> bool {
    matches!(c as u32, 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F)
}

/// Runs of Chinese characters at the character model's price: the first
/// character's frequency, then each next one given the one before.
pub(super) fn han_matches(chars: &[char], push: &mut impl Push) {
    let h = &data().han;
    let index = han_index();
    let n = chars.len();
    let mut a = 0;
    while a < n {
        if !is_han(chars[a]) {
            a += 1;
            continue;
        }
        let b = (a..n).find(|&k| !is_han(chars[k])).unwrap_or(n);
        for i in a..b {
            let mut bits = 0.0;
            let mut previous: Option<u16> = None;
            for j in i + 1..=b.min(i + MAX_PIECE_CHARS) {
                let k = index.get(&chars[j - 1]).copied();
                bits += match (previous, k) {
                    (_, None) => h.unknown,
                    (None, Some(k)) => h.own(k),
                    (Some(p), Some(k)) => h.pair(p, k).unwrap_or(h.own(k) + HAN_BACKOFF_BITS),
                };
                previous = k;
                push(i, j, bits, "chinese");
            }
        }
        a = b;
    }
}

// ─── Pinyin ──────────────────────────────────────────────────────────

/// Runs of ≥ 2 Mandarin syllables in Latin letters (`woaini`, `zhangwei`),
/// at the pinyin model's price for the cheapest split into syllables.
pub(super) fn pinyin_matches(chars: &[char], push: &mut impl Push) {
    let d = data();
    let py = &d.pinyin;
    let n = chars.len();
    let lower: Vec<u8> = chars.iter().map(|&c| fold_letter(c).map_or(0, |b| b.to_ascii_lowercase() as u8)).collect();
    let mut a = 0;
    while a < n {
        if lower[a] == 0 {
            a += 1;
            continue;
        }
        let b = (a..n).find(|&k| lower[k] == 0).unwrap_or(n);
        for i in a..b {
            let end = b.min(i + MAX_PIECE_CHARS);
            // best[p]: (bits, last syllable, syllables) to reach i + p.
            let mut best: Vec<Option<(f64, u16, usize)>> = vec![None; end - i + 1];
            best[0] = Some((0.0, 0, 0));
            for p in 0..end - i {
                let Some((bits, last, count)) = best[p] else { continue };
                for len in 1..=SYLLABLE_MAX.min(end - i - p) {
                    let Some(key) = syllable_key(&lower[i + p..i + p + len]) else { break };
                    let Ok(found) = d.syllable_keys.binary_search_by_key(&key, |&(x, _)| x) else { continue };
                    let k = d.syllable_keys[found].1;
                    let own = py.own(k);
                    let step = if count == 0 { own } else { py.pair(last, k).unwrap_or(own + HAN_BACKOFF_BITS) };
                    let candidate = (bits + step, k, count + 1);
                    let slot = &mut best[p + len];
                    if slot.is_none_or(|s| candidate.0 < s.0) {
                        *slot = Some(candidate);
                    }
                }
            }
            for (q, entry) in best.iter().enumerate().skip(1) {
                if let Some((bits, _, _)) = entry.filter(|e| e.2 >= 2) {
                    push(i, i + q, bits + LANGUAGE_BITS + caps_bits(&chars[i..i + q]), "pinyin");
                }
            }
        }
        a = b;
    }
}

// ─── Keyboard layouts ────────────────────────────────────────────────

/// The keys of a Latin keyboard (lower and shifted) and what they type on
/// the Russian (ЙЦУКЕН), Ukrainian and Arabic (101) layouts.
const LAYOUT_KEYS: [char; 33] = [
    'q', 'w', 'e', 'r', 't', 'y', 'u', 'i', 'o', 'p', '[', ']', 'a', 's', 'd', 'f', 'g', 'h', 'j', 'k', 'l', ';',
    '\'', 'z', 'x', 'c', 'v', 'b', 'n', 'm', ',', '.', '`',
];
const SHIFTED_KEYS: [char; 33] = [
    'Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P', '{', '}', 'A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L', ':',
    '"', 'Z', 'X', 'C', 'V', 'B', 'N', 'M', '<', '>', '~',
];
const LAYOUTS: [[&str; 33]; 3] = [
    [
        "й", "ц", "у", "к", "е", "н", "г", "ш", "щ", "з", "х", "ъ", "ф", "ы", "в", "а", "п", "р", "о", "л", "д", "ж",
        "э", "я", "ч", "с", "м", "и", "т", "ь", "б", "ю", "ё",
    ],
    [
        "й", "ц", "у", "к", "е", "н", "г", "ш", "щ", "з", "х", "ї", "ф", "і", "в", "а", "п", "р", "о", "л", "д", "ж",
        "є", "я", "ч", "с", "м", "и", "т", "ь", "б", "ю", "ґ",
    ],
    [
        "ض", "ص", "ث", "ق", "ف", "غ", "ع", "ه", "خ", "ح", "ج", "د", "ش", "س", "ي", "ب", "ل", "ا", "ت", "ن", "م", "ك",
        "ط", "ئ", "ء", "ؤ", "ر", "لا", "ى", "ة", "و", "ز", "ذ",
    ],
];

/// Words of the other languages typed with the keyboard still on a Latin
/// layout: the dictionary rank plus a bit for the layout and the case.
pub(super) fn layout_matches(chars: &[char], push: &mut impl Push) {
    let dict = &data().dictionary;
    let n = chars.len();
    for layout in &LAYOUTS {
        let typed: Vec<Option<&str>> = chars
            .iter()
            .map(|c| LAYOUT_KEYS.iter().chain(&SHIFTED_KEYS).position(|k| k == c).map(|p| layout[p % 33]))
            .collect();
        let mut bytes = Vec::new();
        for i in 0..n {
            let mut range = (0, dict.len());
            let mut depth = 0;
            for j in i + 1..=n.min(i + MAX_TOKEN_LEN) {
                let Some(out) = typed[j - 1] else { break };
                bytes.clear();
                for l in out.chars() {
                    dict_form(l, &mut bytes);
                }
                for &byte in &bytes {
                    range = narrow(dict, range, depth, byte);
                    depth += 1;
                }
                if range.0 == range.1 {
                    break;
                }
                if j - i >= 3 && dict.word(range.0).len() == depth {
                    let bits = dict.bits(range.0) + LANGUAGE_BITS + caps_bits(&chars[i..j]);
                    push(i, j, bits, "layout");
                }
            }
        }
    }
}
