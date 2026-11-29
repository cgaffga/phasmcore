// Copyright (c) 2026 Christoph Gaffga
// SPDX-License-Identifier: GPL-3.0-only
// https://github.com/cgaffga/phasmcore

//! The meter's data: one brotli blob (`data/meter.bin.br`, about 0.4 MB,
//! built by `core/scripts/build-passphrase-languages.py`; sources and
//! licences in `data/README.md`), decompressed once on first use.
//!
//! Layout of the decompressed blob (`varint` = LEB128, `lp` = varint length
//! then that many bytes):
//!
//! ```text
//! "PHM2"
//! varint total word bytes, varint n, then n words in byte order, front-coded:
//!     u8 shared prefix with the previous word, u8 suffix length, suffix,
//!     u8 log2(best rank) in eighths of a bit
//! lp  the generator's word list, '\n'-separated
//! lp  the published example passphrases (lower case), '\n'-separated
//! lp  the accent table: lines "<first code point hex> <base per code point>"
//! 3 × letter model (latin, cyrillic, arabic):
//!     lp alphabet (UTF-8), f64 bits per letter, f64 slack (little endian),
//!     (n+1)² bytes: -log2 P(next | previous) in eighths, index n = boundary
//! Chinese characters: lp characters (UTF-8), one byte of -log2 P per
//!     character, pairs
//! pinyin: lp syllables ('\n'-separated), one byte per syllable, pairs
//! pairs = varint count, then rows sorted by (a, b): varint(a − previous a),
//!     varint(b − previous b if a repeats, else b), u8 -log2 P(b | a) in eighths
//! ```
//!
//! The blob is compiled in, so a bad one is a build bug the tests catch
//! (`meter_data_is_consistent`). Reading is checked anyway: a blob that does
//! not parse leaves the meter without its lists rather than aborting the app
//! on the first keystroke (the mobile builds abort on panic).

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::sync::OnceLock;

use super::lg;

const BLOB: &[u8] = include_bytes!("data/meter.bin.br");

/// The merged word list, sorted by bytes.
pub(super) struct Dictionary {
    bytes: Vec<u8>,
    /// End of word `i` in `bytes` (its start is the previous end).
    ends: Vec<u32>,
    /// log2 of the best rank, eighths of a bit.
    bits: Vec<u8>,
}

impl Dictionary {
    pub(super) fn len(&self) -> usize {
        self.ends.len()
    }

    pub(super) fn word(&self, i: usize) -> &[u8] {
        let start = if i == 0 { 0 } else { self.ends[i - 1] as usize };
        &self.bytes[start..self.ends[i] as usize]
    }

    /// log2 of the word's best rank over all lists.
    pub(super) fn bits(&self, i: usize) -> f64 {
        self.bits[i] as f64 / 8.0
    }
}

pub(super) struct LetterTable {
    pub(super) alphabet: Vec<char>,
    pub(super) per_letter: f64,
    pub(super) slack: f64,
    pub(super) table: Vec<u8>,
}

/// A symbol model: symbols, their own price, and (a, b, price of b after a).
pub(super) struct PairTable<S> {
    pub(super) symbols: Vec<S>,
    pub(super) bits: Vec<u8>,
    pub(super) pairs: Vec<(u16, u16, u8)>,
    /// The price of a symbol the model does not know: the dearest known one
    /// plus 2 bits.
    pub(super) unknown: f64,
}

impl<S> PairTable<S> {
    fn new(symbols: Vec<S>, bits: Vec<u8>, pairs: Vec<(u16, u16, u8)>) -> Self {
        let unknown = bits.iter().copied().max().unwrap_or(0) as f64 / 8.0 + 2.0;
        PairTable { symbols, bits, pairs, unknown }
    }

    /// -log2 P(b | a), if the pair is listed.
    pub(super) fn pair(&self, a: u16, b: u16) -> Option<f64> {
        self.pairs.binary_search_by_key(&(a, b), |&(x, y, _)| (x, y)).ok().map(|k| self.pairs[k].2 as f64 / 8.0)
    }

    pub(super) fn own(&self, k: u16) -> f64 {
        self.bits[k as usize] as f64 / 8.0
    }
}

pub(super) struct Data {
    pub(super) dictionary: Dictionary,
    /// The word generator's list and log2 of its size.
    pub(super) eff: HashSet<String>,
    pub(super) eff_bits: f64,
    /// Example passphrases people have seen (lower case): never scored by
    /// the generator rules.
    pub(super) examples: Vec<String>,
    /// Accented Latin letter → base letter, same case.
    pub(super) fold: HashMap<char, char>,
    pub(super) letters: [LetterTable; 3],
    pub(super) han: PairTable<char>,
    pub(super) pinyin: PairTable<String>,
    /// Pinyin syllables as base-27 keys (a = 1 … z = 26), sorted, with their
    /// index: a binary search instead of hashing every candidate.
    pub(super) syllable_keys: Vec<(u32, u16)>,
}

pub(super) fn data() -> &'static Data {
    static D: OnceLock<Data> = OnceLock::new();
    D.get_or_init(|| {
        let mut raw = Vec::with_capacity(1 << 20);
        let parsed = brotli::Decompressor::new(BLOB, 4096).read_to_end(&mut raw).ok().and_then(|_| parse(&raw));
        debug_assert!(parsed.is_some(), "meter data does not parse");
        parsed.unwrap_or_else(Data::empty)
    })
}

/// Base-27 key of a syllable of 1-6 ASCII lower-case letters.
pub(super) fn syllable_key(s: &[u8]) -> Option<u32> {
    if s.is_empty() || s.len() > 6 {
        return None;
    }
    s.iter().try_fold(0u32, |k, &c| c.is_ascii_lowercase().then(|| k * 27 + (c - b'a' + 1) as u32))
}

impl Data {
    /// No lists at all: the fallback if the blob does not parse.
    fn empty() -> Data {
        let letters = [(); 3].map(|_| LetterTable { alphabet: Vec::new(), per_letter: 0.0, slack: 0.0, table: vec![255] });
        Data {
            dictionary: Dictionary { bytes: Vec::new(), ends: Vec::new(), bits: Vec::new() },
            eff: HashSet::new(),
            eff_bits: 0.0,
            examples: Vec::new(),
            fold: HashMap::new(),
            letters,
            han: PairTable::new(Vec::new(), Vec::new(), Vec::new()),
            pinyin: PairTable::new(Vec::new(), Vec::new(), Vec::new()),
            syllable_keys: Vec::new(),
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.p..self.p.checked_add(n)?)?;
        self.p += n;
        Some(s)
    }

    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    fn varint(&mut self) -> Option<usize> {
        let (mut v, mut shift) = (0usize, 0u32);
        loop {
            let b = self.u8()?;
            if shift >= usize::BITS {
                return None;
            }
            v |= ((b & 0x7F) as usize) << shift;
            if b & 0x80 == 0 {
                return Some(v);
            }
            shift += 7;
        }
    }

    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }

    fn text(&mut self) -> Option<&'a str> {
        let n = self.varint()?;
        std::str::from_utf8(self.take(n)?).ok()
    }

    /// Pair rows; `symbols` bounds the indices.
    fn pairs(&mut self, symbols: usize) -> Option<Vec<(u16, u16, u8)>> {
        let n = self.varint()?;
        let (mut a, mut b) = (0usize, 0usize);
        let mut rows = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            let da = self.varint()?;
            let db = self.varint()?;
            b = if da == 0 { b.checked_add(db)? } else { db };
            a = a.checked_add(da)?;
            if a >= symbols || b >= symbols {
                return None;
            }
            rows.push((a as u16, b as u16, self.u8()?));
        }
        Some(rows)
    }
}

fn parse(raw: &[u8]) -> Option<Data> {
    let mut r = Reader { b: raw, p: 0 };
    if r.take(4)? != b"PHM2" {
        return None;
    }

    let total = r.varint()?;
    let n = r.varint()?;
    let mut dictionary = Dictionary {
        bytes: Vec::with_capacity(total.min(raw.len() * 4)),
        ends: Vec::with_capacity(n.min(raw.len())),
        bits: Vec::with_capacity(n.min(raw.len())),
    };
    let mut previous: Vec<u8> = Vec::new();
    for _ in 0..n {
        let shared = r.u8()? as usize;
        let suffix_len = r.u8()? as usize;
        if shared > previous.len() {
            return None;
        }
        previous.truncate(shared);
        previous.extend_from_slice(r.take(suffix_len)?);
        dictionary.bytes.extend_from_slice(&previous);
        dictionary.ends.push(u32::try_from(dictionary.bytes.len()).ok()?);
        dictionary.bits.push(r.u8()?);
    }
    if dictionary.bytes.len() != total {
        return None;
    }

    let eff: HashSet<String> = r.text()?.split('\n').filter(|w| !w.is_empty()).map(str::to_owned).collect();
    let eff_bits = lg(eff.len().max(1) as f64);
    let examples: Vec<String> = r.text()?.split('\n').filter(|w| !w.is_empty()).map(str::to_owned).collect();

    let mut fold = HashMap::new();
    for line in r.text()?.lines() {
        let Some((start, bases)) = line.split_once(' ') else { continue };
        let start = u32::from_str_radix(start, 16).ok()?;
        for (k, base) in bases.chars().enumerate() {
            if let (Some(c), true) = (char::from_u32(start + k as u32), base != '.') {
                fold.insert(c, base);
            }
        }
    }

    let mut letter = || -> Option<LetterTable> {
        let alphabet: Vec<char> = r.text()?.chars().collect();
        let per_letter = r.f64()?;
        let slack = r.f64()?;
        let size = (alphabet.len() + 1) * (alphabet.len() + 1);
        Some(LetterTable { alphabet, per_letter, slack, table: r.take(size)?.to_vec() })
    };
    let letters = [letter()?, letter()?, letter()?];

    let chars: Vec<char> = r.text()?.chars().collect();
    let bits = r.take(chars.len())?.to_vec();
    let pairs = r.pairs(chars.len())?;
    let han = PairTable::new(chars, bits, pairs);

    let syllables: Vec<String> = r.text()?.split('\n').map(str::to_owned).collect();
    let bits = r.take(syllables.len())?.to_vec();
    let pairs = r.pairs(syllables.len())?;
    let mut syllable_keys = Vec::with_capacity(syllables.len());
    for (k, s) in syllables.iter().enumerate() {
        syllable_keys.push((syllable_key(s.as_bytes())?, u16::try_from(k).ok()?));
    }
    syllable_keys.sort_unstable();
    let pinyin = PairTable::new(syllables, bits, pairs);
    if r.p != raw.len() {
        return None;
    }

    Some(Data { dictionary, eff, eff_bits, examples, fold, letters, han, pinyin, syllable_keys })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The blob's invariants: what the prefix walk and the lookups rely on.
    /// An unsorted list would make the walk miss words (passphrases rated
    /// stronger than they are) without any error.
    #[test]
    fn meter_data_is_consistent() {
        let mut raw = Vec::new();
        brotli::Decompressor::new(BLOB, 4096).read_to_end(&mut raw).expect("decompresses");
        let d = parse(&raw).expect("parses");
        let dict = &d.dictionary;
        assert!(dict.len() > 100_000, "{} words", dict.len());
        for i in 1..dict.len() {
            assert!(dict.word(i - 1) < dict.word(i), "not strictly sorted at {i}");
        }
        assert!((0..dict.len()).all(|i| !dict.word(i).is_empty()));
        assert!(dict.bytes.capacity() <= dict.bytes.len() + 64, "exact allocation");
        assert_eq!(d.eff.len(), 1294);
        assert!(d.examples.iter().any(|e| e == "tulip-frost-mango-robin-cedar-lemon"));
        for t in &d.letters {
            assert_eq!(t.table.len(), (t.alphabet.len() + 1).pow(2));
            assert!(t.per_letter > 3.0 && t.per_letter < 6.0 && t.slack >= 0.0);
        }
        for (table, n) in [(&d.han.pairs, d.han.symbols.len()), (&d.pinyin.pairs, d.pinyin.symbols.len())] {
            assert!(table.windows(2).all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1)), "pairs sorted and unique");
            assert!(table.iter().all(|&(a, b, _)| (a as usize) < n && (b as usize) < n));
        }
        assert_eq!(d.han.symbols.len(), d.han.bits.len());
        assert_eq!(d.pinyin.symbols.len(), d.pinyin.bits.len());
        assert_eq!(d.syllable_keys.len(), d.pinyin.symbols.len());
        assert!(d.syllable_keys.windows(2).all(|w| w[0].0 < w[1].0), "syllable keys unique");
        // A truncated or altered blob is refused, not a panic.
        assert!(parse(&raw[..raw.len() - 1]).is_none());
        assert!(parse(&raw[..raw.len() / 2]).is_none());
        let mut bad = raw.clone();
        bad[3] = b'9';
        assert!(parse(&bad).is_none());
    }

    /// The readable lists in `data/` and the blob agree: the best rank of
    /// every word to 1/16 bit (catches a list rebuilt without repacking).
    #[test]
    fn blob_matches_the_word_lists() {
        const LISTS: [&str; 21] = [
            include_str!("data/passwords.txt"),
            include_str!("data/english_wikipedia.txt"),
            include_str!("data/female_names.txt"),
            include_str!("data/male_names.txt"),
            include_str!("data/surnames.txt"),
            include_str!("data/words_es.txt"),
            include_str!("data/everyday_es.txt"),
            include_str!("data/words_de.txt"),
            include_str!("data/everyday_de.txt"),
            include_str!("data/words_it.txt"),
            include_str!("data/everyday_it.txt"),
            include_str!("data/words_pt.txt"),
            include_str!("data/everyday_pt.txt"),
            include_str!("data/words_fr.txt"),
            include_str!("data/everyday_fr.txt"),
            include_str!("data/words_ru.txt"),
            include_str!("data/everyday_ru.txt"),
            include_str!("data/words_uk.txt"),
            include_str!("data/everyday_uk.txt"),
            include_str!("data/words_ar.txt"),
            include_str!("data/everyday_ar.txt"),
        ];
        let mut best: HashMap<&[u8], usize> = HashMap::new();
        let mut add = |w: &'static str, r: usize| {
            let e = best.entry(w.as_bytes()).or_insert(r);
            *e = (*e).min(r);
        };
        for list in LISTS {
            for (k, w) in list.split_whitespace().enumerate() {
                add(w, k + 1);
            }
        }
        let eff: Vec<&str> = include_str!("data/eff_short.txt").split_whitespace().collect();
        for &w in &eff {
            add(w, eff.len());
        }
        let d = data();
        for (k, w) in ["phasm", "phasmid", "phasmapp", "stego", "steganography", "passphrase"].iter().enumerate() {
            add(w, k + 1);
        }
        for w in &d.examples {
            best.insert(w.as_bytes(), 1);
        }
        let dict = &d.dictionary;
        assert_eq!(dict.len(), best.len(), "word count");
        for i in 0..dict.len() {
            let rank = *best.get(dict.word(i)).unwrap_or_else(|| panic!("{:?} not in the lists", String::from_utf8_lossy(dict.word(i))));
            let exact = lg(rank as f64);
            assert!((dict.bits(i) - exact.min(31.875)).abs() <= 1.0 / 16.0 + 1e-9, "{:?}", String::from_utf8_lossy(dict.word(i)));
        }
        // The generator list in the blob is core's copy.
        let blob_eff: HashSet<&str> = d.eff.iter().map(String::as_str).collect();
        assert_eq!(blob_eff, eff.into_iter().collect::<HashSet<_>>());
    }

    /// The apps' generator lists (iOS and Android) equal core's copy. Runs
    /// in the monorepo; the public mirror has no app sources and skips it.
    #[test]
    fn app_generator_lists_match() {
        let core: Vec<&str> = include_str!("data/eff_short.txt").split_whitespace().collect();
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
        for (path, open) in [("ios/Phasm/Services/EFFWordList.swift", "= ["), ("android/app/src/main/java/com/phasm/app/services/EFFWordList.kt", "listOf(")] {
            let Ok(src) = std::fs::read_to_string(format!("{root}/{path}")) else { continue };
            let start = src.find("effShortWordList").and_then(|k| src[k..].find(open).map(|o| k + o)).expect("list start");
            let body = &src[start..];
            let end = body.find("\n]").or_else(|| body.find("\n)")).expect("list end");
            let words: Vec<&str> = body[..end].split('"').skip(1).step_by(2).collect();
            assert_eq!(words, core, "{path}");
        }
    }
}
