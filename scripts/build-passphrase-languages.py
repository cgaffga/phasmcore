#!/usr/bin/env python3
# Copyright (c) 2026 Christoph Gaffga
# SPDX-License-Identifier: GPL-3.0-only
"""Build the passphrase meter's data in src/passphrase/data/.

From Wikipedia text and Tatoeba sentences (word frequencies counted here;
only counts and letter statistics are kept, never text), the meter's English
lists, the app's own translations and Unicode's Unihan readings, it writes:

- meter.bin.br: everything the meter loads, as one brotli blob (quality 11,
  the `brotli` command-line tool), decompressed once by core
  (src/passphrase/data.rs, the format is documented there):
  - one sorted, front-coded word list merging all ranked lists (English
    passwords, words and names, the generator's list, a few phasm words, and
    per language the Wikipedia and everyday lists below), each word with
    log2 of its best rank in eighths of a bit;
  - the generator's exact word list (the generated-words rule);
  - the accent table (base letter of every accented Latin letter in
    U+00C0-U+024F and U+1E00-U+1EFF);
  - letter-pair models for latin, cyrillic, arabic (alphabet, word-like
    cut-off, (n+1)² bytes of -log2 P(next | previous) in eighths of a bit,
    index n = word boundary, add-½ smoothing);
  - the Chinese character model (most frequent characters with -log2 P, the
    most frequent pairs with -log2 P(second | first)) and the pinyin model
    (Mandarin syllables, toneless, ü as v, from the characters' Unihan
    kMandarin readings; pairs likewise), pairs delta-coded.
- words_<lang>.txt: the 10,000 most frequent Wikipedia words of es, de, it,
  pt, fr (lower case, accents folded to a-z; German also as ae/oe/ue/ss),
  ru, uk (lower case, ё as е) and ar (normalised: no diacritics or tatweel,
  one alef, ى as ي, ة as ه, ؤ as و, ئ as ي), most frequent first.
- everyday_<lang>.txt: the 5,000 most frequent words of the Tatoeba
  sentences of each language (everyday and first-person words that
  Wikipedia ranks low: hallo, привет, люблю), same normalisation.
- language-eval.json: held-out results (every 10th article and sentence is
  kept out of all counts and measured against them), and the pair-pruning
  sweeps that fixed the pair counts.

The Chinese models mix the two sources: half of the probability from
Wikipedia, half from the Tatoeba sentences (HAN_MIX).

Sources (downloaded into a scratch folder, never into the repository):

    https://dumps.wikimedia.org/<lang>wiki/latest/<lang>wiki-latest-pages-articles1.xml-p1p<N>.bz2
        for es ru zh de it pt fr ar uk (the first articles file of each), into <download folder>
    https://downloads.tatoeba.org/exports/per_language/<l>/<l>_sentences.tsv.bz2
        for spa deu ita por fra rus ukr ara cmn, into <download folder>/../tatoeba
    https://www.unicode.org/Public/UCD/latest/ucd/Unihan.zip, into <download folder>

    python3 -I core/scripts/build-passphrase-languages.py <download folder> [--count-only es,ru]

The counts of each source and language are cached next to the downloads
(counts-<lang>-<articles>-v<N>.pkl, tatoeba/counts-<lang>-v<N>.pkl, N = COUNT_VERSION), so a second run
only rebuilds the data. Run from the monorepo root. Standard library only,
plus the brotli command-line tool.
"""
import bz2
import collections
import glob
import html
import json
import math
import os
import pickle
import random
import re
import struct
import subprocess
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ProcessPoolExecutor

DATA = "core/src/passphrase/data"
LATIN_LANGS = ["es", "de", "it", "pt", "fr"]
SCRIPT = {"es": "latin", "de": "latin", "it": "latin", "pt": "latin", "fr": "latin",
          "ru": "cyrillic", "uk": "cyrillic", "ar": "arabic", "zh": "han"}
TOP_WORDS = 10_000
MIN_COUNT = 5
TEST_EVERY = 10
MAX_ARTICLES = 40_000  # per language (the oldest, mostly long articles)
HAN_CHARS = 6_000
TATOEBA = {"es": "spa", "de": "deu", "it": "ita", "pt": "por", "fr": "fra", "ru": "rus", "uk": "ukr", "ar": "ara", "zh": "cmn"}
EVERYDAY_WORDS = 5_000
EVERYDAY_MIN_COUNT = 3
HAN_MIX = 0.5  # share of the Chinese models' probability from the Tatoeba sentences
HAN_PAIR_OPTIONS = [30_000, 20_000, 15_000, 10_000, 5_000]
PINYIN_PAIR_OPTIONS = [20_000, 10_000, 5_000, 3_000]
PAIR_LOSS_LIMIT = 0.05  # bits per character (syllable) a smaller pair table may cost held out
PHASM_WORDS = ["phasm", "phasmid", "phasmapp", "stego", "steganography", "passphrase"]
# Example passphrases people have seen (the apps' guide in every language, the
# store video and screenshots, old docs, xkcd): rank 1, so a copied example
# reads Weak however it was generated. Lower case; the meter compares
# case-insensitively.
PUBLISHED_EXAMPLES = [
    "tulip-frost-mango-robin-cedar-lemon",  # guide, since 2026-11-28
    "tulip-frost-mango-robin",              # guide, before
    "k7r#mq2x=plw",                         # guide (12-character generator)
    "coral-badge-steam-olive",              # docs and code comments
    "amber-falcon-river",                   # App Store preview video
    "paper-tulip-moon",                     # store screenshots (shadow passphrase)
    "correct horse battery staple",         # xkcd 936
    "correcthorsebatterystaple",
    "tr0ub4dor&3",
]
# Bumped whenever the tokenisation changes, so cached counts are not reused.
COUNT_VERSION = 2
ENGLISH_LISTS = ["passwords", "english_wikipedia", "female_names", "male_names", "surnames"]

# ─── Normalisation (the runtime in core/src/passphrase/mod.rs does the same) ───

FOLD_RANGES = [(0x00C0, 0x024F), (0x1E00, 0x1EFF)]
FOLD_SPECIAL = {"ß": "s", "ẞ": "S", "æ": "a", "Æ": "A", "œ": "o", "Œ": "O", "ø": "o", "Ø": "O",
                "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ħ": "h", "Ħ": "H", "ı": "i", "ð": "d",
                "Ð": "D", "þ": "t", "Þ": "T", "ŋ": "n", "Ŋ": "N", "ĸ": "k", "ſ": "s"}


def fold_base(ch):
    if ch in FOLD_SPECIAL:
        return FOLD_SPECIAL[ch]
    if not ch.isalpha():
        return None
    first = unicodedata.normalize("NFD", ch)[0]
    return first if first.isascii() and first.isalpha() else None


FOLD = {}
for lo, hi in FOLD_RANGES:
    for cp in range(lo, hi + 1):
        b = fold_base(chr(cp))
        if b:
            FOLD[chr(cp)] = b

CYRILLIC = set("абвгдежзийклмнопрстуфхцчшщъыьэюяіїєґ")
# Arabic marks spelling may leave out: honorific signs, harakat, the
# superscript alef, Quranic annotation marks, the tatweel.
ARABIC_DROP = set(chr(c) for c in list(range(0x0610, 0x061B)) + list(range(0x064B, 0x0660))
                  + [0x0670] + list(range(0x06D6, 0x06EE)) + [0x0640])
ARABIC_DROP_TABLE = {ord(c): None for c in ARABIC_DROP}
# One alef, ى/ي, ة/ه, ؤ/و, ئ/ي; Persian and Urdu letters to their Arabic
# base (ی ے → ي, ک گ → ك, پ → ب, چ → ج, ژ → ز, ہ ھ ۃ ۀ ە → ه, ٹ → ت, ڈ → د,
# ڑ → ر, ں → ن), so Persian and Urdu words get the Arabic letter model.
ARABIC_MAP = {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي",
              "ی": "ي", "ے": "ي", "ۓ": "ي", "ک": "ك", "گ": "ك", "پ": "ب", "چ": "ج", "ژ": "ز",
              "ہ": "ه", "ھ": "ه", "ۃ": "ه", "ۀ": "ه", "ە": "ه", "ٹ": "ت", "ڈ": "د", "ڑ": "ر", "ں": "ن"}
# An apostrophe between letters is part of the word (aujourd'hui, пам'ять,
# don't): dropped, as the runtime's dictionary lookup skips it.
JOINED_APOSTROPHE = re.compile(r"(?<=[^\W\d_])['\u2019\u02bc](?=[^\W\d_])")
ARABIC = set("ءابتثجحخدذرزسشصضطظعغفقكلمنهوي")


def is_han(ch):
    c = ord(ch)
    return 0x3400 <= c <= 0x4DBF or 0x4E00 <= c <= 0x9FFF or 0xF900 <= c <= 0xFAFF or 0x20000 <= c <= 0x2FA1F


def norm_latin(word):
    out = []
    for ch in word:
        if ch.isascii() and ch.isalpha():
            out.append(ch.lower())
        elif ch in FOLD:
            out.append(FOLD[ch].lower())
        else:
            return None
    return "".join(out)


def german_variants(word):
    """Spellings without umlauts and ß: ä→ae, ö→oe, ü→ue, ß→ss."""
    w = word.lower()
    if not any(c in w for c in "äöüß"):
        return []
    alt = w.replace("ä", "ae").replace("ö", "oe").replace("ü", "ue").replace("ß", "ss")
    return [norm_latin(alt)] if norm_latin(alt) else []


def norm_cyrillic(word):
    w = word.lower().replace("ё", "е")
    return w if all(c in CYRILLIC for c in w) else None


def norm_arabic(word):
    w = "".join(ARABIC_MAP.get(c, c) for c in word if c not in ARABIC_DROP)
    return w if w and all(c in ARABIC for c in w) else None


NORM = {"latin": norm_latin, "cyrillic": norm_cyrillic, "arabic": norm_arabic}


def prepare(text, script):
    """Text before splitting into words: composed (NFC), Arabic marks
    dropped (they would split a word), apostrophes inside words removed."""
    text = unicodedata.normalize("NFC", text)
    if script == "arabic":
        text = text.translate(ARABIC_DROP_TABLE)
    return JOINED_APOSTROPHE.sub("", text)

# ─── Wikipedia text ───

TAG = re.compile(r"<[^>]+>")
REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S)
COMMENT = re.compile(r"<!--.*?-->", re.S)
TEMPLATE = re.compile(r"\{\{[^{}]*\}\}")
TABLE = re.compile(r"\{\|[^{}]*?\|\}", re.S)
GALLERY = re.compile(r"<gallery.*?</gallery>", re.S | re.I)
INNER_LINK = re.compile(r"\[\[([^\[\]]*)\]\]")
EXT = re.compile(r"\[https?://\S+\s*([^\]]*)\]")
URL = re.compile(r"https?://\S+")
WORD = re.compile(r"[^\W\d_]+")


def link_text(m):
    """A link's shown text; files, categories and other namespaces vanish."""
    body = m.group(1)
    prefix = body.split("|", 1)[0].split(":", 1)
    if len(prefix) == 2 and " " not in prefix[0].strip() and 0 < len(prefix[0]) <= 20:
        return " "
    return body.rsplit("|", 1)[-1]


def strip_wiki(text):
    text = COMMENT.sub(" ", text)
    text = REF.sub(" ", text)
    for _ in range(6):
        new = TEMPLATE.sub(" ", text)
        if new == text:
            break
        text = new
    text = TABLE.sub(" ", text)
    text = GALLERY.sub(" ", text)
    for _ in range(6):  # innermost links first: captions hold links
        new = INNER_LINK.sub(link_text, text)
        if new == text:
            break
        text = new
    text = EXT.sub(r"\1", text)
    text = URL.sub(" ", text)
    text = TAG.sub(" ", text)
    return html.unescape(text).replace("'''", " ").replace("''", " ")


def articles(path):
    """(index, wikitext) of the main-namespace articles of a dump file."""
    n = 0
    with bz2.open(path, "rb") as f:
        ns = text = None
        redirect = False
        for event, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "ns":
                ns = el.text
            elif tag == "redirect":
                redirect = True
            elif tag == "text":
                text = el.text or ""
            elif tag == "page":
                if ns == "0" and not redirect and text:
                    yield n, text
                    n += 1
                    if n == MAX_ARTICLES:
                        return
                ns = text = None
                redirect = False
                el.clear()


def count_language(args):
    lang, path = args
    script = SCRIPT[lang]
    train, test = collections.Counter(), collections.Counter()
    pairs, test_text = collections.Counter(), []
    for n, wikitext in articles(path):
        is_test = n % TEST_EVERY == 0
        text = strip_wiki(wikitext)
        if script == "han":
            target = test if is_test else train
            for run in re.findall(r"[㐀-䶿一-鿿豈-﫿]+", text):
                target.update(run)
                if is_test:
                    if len(test_text) < 200_000:
                        test_text.append(run)
                else:
                    pairs.update(run[k:k + 2] for k in range(len(run) - 1))
            continue
        target = test if is_test else train
        norm = NORM[script]
        for token in WORD.findall(prepare(text, script)):
            w = norm(token)
            if w and len(w) >= 2:
                target[w] += 1
                if lang == "de":
                    for v in german_variants(token):
                        target[v] += 1
    return lang, train, test, pairs, test_text


# ─── Models ───

def letter_model(words, alphabet):
    index = {c: k for k, c in enumerate(alphabet)}
    n = len(alphabet)
    counts = [[0] * (n + 1) for _ in range(n + 1)]
    for w in words:
        idx = [n] + [index[c] for c in w] + [n]
        for a, b in zip(idx, idx[1:]):
            counts[a][b] += 1
    table = bytearray()
    for a in range(n + 1):
        total = sum(counts[a])
        for b in range(n + 1):
            p = (counts[a][b] + 0.5) / (total + 0.5 * (n + 1))
            table.append(min(255, round(-math.log2(p) * 8)))
    return bytes(table)


def model_bits(table, alphabet, word):
    index = {c: k for k, c in enumerate(alphabet)}
    n = len(alphabet)
    idx = [n] + [index[c] for c in word] + [n]
    return sum(table[a * (n + 1) + b] for a, b in zip(idx, idx[1:])) / 8


def pick_cutoff(table, alphabet, held_out_words, seed):
    """Bits per letter + slack at which 1 % of random 6-letter strings pass."""
    rng = random.Random(seed)
    rand6 = ["".join(rng.choice(alphabet) for _ in range(6)) for _ in range(20_000)]
    costs = sorted(model_bits(table, alphabet, w) for w in rand6)
    slack = 2.0
    per_letter = round((costs[len(costs) // 100] - slack) / 6, 2)
    report = {}
    for length in [4, 6, 8, 10]:
        words = [w for w in held_out_words if len(w) == length]
        rand = ["".join(rng.choice(alphabet) for _ in range(length)) for _ in range(20_000)]
        cut = per_letter * length + slack
        report[length] = {
            "held_out_words_pass": round(sum(model_bits(table, alphabet, w) <= cut for w in words) / max(1, len(words)), 3),
            "random_pass": round(sum(model_bits(table, alphabet, w) <= cut for w in rand) / len(rand), 4),
        }
    return per_letter, slack, report


def app_latin_words():
    sets = []
    for path in sorted(glob.glob("android/app/src/main/res/values*/strings.xml")):
        text = " ".join(html.unescape(m) for m in re.findall(r"<string[^>]*>(.*?)</string>",
                                                             open(path, encoding="utf-8").read(), re.S))
        text = re.sub(r"%\d*\$?[sd]|\\n|\\'|<[^>]+>", " ", text)
        letters = [c for c in text if c.isalpha()]
        if sum(1 for c in letters if c.isascii() or c in FOLD) < 0.8 * max(1, len(letters)):
            continue
        sets.append({w for w in (norm_latin(t) for t in WORD.findall(prepare(text, "latin"))) if w and len(w) >= 2})
    return sets


def toneless(reading):
    s = unicodedata.normalize("NFD", reading)
    s = s.replace("ü", "v").replace("ü", "v")
    return "".join(c for c in s if c.isascii() and c.isalpha()).lower()


def count_tatoeba(args):
    """Like count_language, over the sentences of a Tatoeba export."""
    lang, path = args
    script = SCRIPT[lang]
    train, test = collections.Counter(), collections.Counter()
    pairs, test_text = collections.Counter(), []
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for n, line in enumerate(f):
            parts = line.rstrip("\n").split("\t", 2)
            if len(parts) < 3:
                continue
            text = parts[2]
            is_test = n % TEST_EVERY == 0
            target = test if is_test else train
            if script == "han":
                for run in re.findall(r"[㐀-䶿一-鿿豈-﫿]+", text):
                    target.update(run)
                    if is_test:
                        test_text.append(run)
                    else:
                        pairs.update(run[k:k + 2] for k in range(len(run) - 1))
                continue
            norm = NORM[script]
            for token in WORD.findall(prepare(text, script)):
                w = norm(token)
                if w and len(w) >= 2:
                    target[w] += 1
                    if lang == "de":
                        for v in german_variants(token):
                            target[v] += 1
    return lang, train, test, pairs, test_text


def counts(dl, langs):
    """Wikipedia counts per language, from the cache or counted now (4 processes)."""
    cache = {lang: f"{dl}/counts-{lang}-{MAX_ARTICLES}-v{COUNT_VERSION}.pkl" for lang in langs}
    todo = [lang for lang in langs if not os.path.exists(cache[lang])]
    files = {lang: glob.glob(f"{dl}/{lang}wiki-latest-pages-articles1.xml-*.bz2")[0] for lang in todo}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(count_language, files.items()):
            with open(cache[r[0]], "wb") as f:
                pickle.dump(r, f)
            print(f"counted {r[0]}", flush=True)
    out = {}
    for lang in langs:
        with open(cache[lang], "rb") as f:
            out[lang] = pickle.load(f)
    return out


def tatoeba_counts(tdir, langs):
    """Tatoeba counts per language, cached like the Wikipedia counts."""
    cache = {lang: f"{tdir}/counts-{lang}-v{COUNT_VERSION}.pkl" for lang in langs}
    todo = [lang for lang in langs if not os.path.exists(cache[lang])]
    files = {lang: f"{tdir}/{TATOEBA[lang]}_sentences.tsv.bz2" for lang in todo}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(count_tatoeba, files.items()):
            with open(cache[r[0]], "wb") as f:
                pickle.dump(r, f)
            print(f"counted tatoeba {r[0]}", flush=True)
    out = {}
    for lang in langs:
        with open(cache[lang], "rb") as f:
            out[lang] = pickle.load(f)
    return out


def ranked_top(counter, limit, min_count, cardinality):
    """Most frequent words, dropping those a dictionary would price above
    their random letters (rank >= cardinality ** length)."""
    ranked = [w for w, c in counter.most_common() if c >= min_count]
    return [w for r, w in enumerate(ranked[:limit * 2], 1) if r < cardinality ** len(w)][:limit]


def mixed(dist_a, dist_b, share_b):
    """Probability mixture of two count tables."""
    ta, tb = sum(dist_a.values()), sum(dist_b.values())
    keys = sorted(set(dist_a) | set(dist_b))  # a fixed order: no hash-seed dependence
    return {k: (1 - share_b) * dist_a.get(k, 0) / ta + share_b * dist_b.get(k, 0) / tb for k in keys}


def source_model(uni_counts, pair_counts):
    """One source's P(a) (over all symbols) and P(b | a) (over the pairs that
    start with a, so each row sums to 1)."""
    total = sum(uni_counts.values())
    p = {k: n / total for k, n in uni_counts.items()}
    starts = collections.Counter()
    for (a, _), n in pair_counts.items():
        starts[a] += n
    cond = {(a, b): n / starts[a] for (a, b), n in pair_counts.items()}
    return p, cond


def mixed_pairs(sources, weights):
    """The mixture's P(b | a) = Σ w·P_s(a)·P_s(b | a) / Σ w·P_s(a), and the
    joint Σ w·P_s(a)·P_s(b | a) the most frequent pairs are picked by."""
    joint = collections.defaultdict(float)
    weight_a = collections.defaultdict(float)
    for (p, cond), w in zip(sources, weights):
        for (a, b), c in cond.items():
            joint[(a, b)] += w * p.get(a, 0.0) * c
        for a, pa in p.items():
            weight_a[a] += w * pa
    cond = {k: v / weight_a[k[0]] for k, v in joint.items() if weight_a[k[0]] > 0}
    return cond, dict(joint)


def pair_model(unigram, cond, joint, symbols, pairs_kept):
    """(bits per symbol, sorted pair rows (a, b, eighths)) for the symbols:
    the most frequent pairs by joint probability, priced by P(b | a)."""
    index = {s: k for k, s in enumerate(symbols)}
    bits = bytes(min(255, round(-math.log2(unigram[s]) * 8)) for s in symbols)
    rows = []
    for (a, b), _ in sorted(joint.items(), key=lambda kv: (-kv[1], kv[0])):
        if a in index and b in index:
            c = min(1.0, cond[(a, b)])
            rows.append((index[a], index[b], min(255, max(0, round(-math.log2(c) * 8)))))
            if len(rows) == pairs_kept:
                break
    rows.sort()
    return bits, rows


def held_out_bits(sequences, symbols, bits, rows):
    """Average bits per symbol of held-out symbol sequences under the model
    (the runtime's rule: first symbol alone, then pair or own price + 1)."""
    index = {s: k for k, s in enumerate(symbols)}
    pair = {(a, b): c / 8 for a, b, c in rows}
    unknown = max(bits) / 8 + 2
    total = count = 0
    for seq in sequences:
        prev = None
        for s in seq:
            k = index.get(s)
            if k is None:
                b = unknown
            elif prev is None:
                b = bits[k] / 8
            else:
                b = pair.get((prev, k), bits[k] / 8 + 1)
            total += b
            count += 1
            prev = k
    return round(total / max(1, count), 3)


def varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def length_prefixed(data):
    return varint(len(data)) + data


def delta_pairs(rows):
    """Sorted (a, b, cost) rows as varint(a - previous a), varint(b - previous
    b if a repeats, else b), cost byte."""
    out = bytearray(varint(len(rows)))
    pa = pb = 0
    for a, b, c in rows:
        out += varint(a - pa) + varint(b - pb if a == pa else b) + bytes([c])
        pa, pb = a, b
    return bytes(out)


def main():
    dl = sys.argv[1]
    tdir = os.path.join(os.path.dirname(os.path.abspath(dl)), "tatoeba")
    if len(sys.argv) > 3 and sys.argv[2] == "--count-only":
        counts(dl, sys.argv[3].split(","))
        return

    fold_text = "\n".join(f"{lo:04x} " + "".join(fold_base(chr(cp)) or "." for cp in range(lo, hi + 1))
                          for lo, hi in FOLD_RANGES) + "\n"
    langs = list(SCRIPT)
    results = counts(dl, langs)
    tat = tatoeba_counts(tdir, langs)
    evaluation = {}

    # Dictionaries: Wikipedia and everyday (Tatoeba) per language.
    card = {"latin": 26, "cyrillic": 33, "arabic": 28}
    vocab, ranked_lists = {}, {}
    for lang in [l for l in SCRIPT if SCRIPT[l] != "han"]:
        _, train, test, _, _ = results[lang]
        _, ttrain, ttest, _, _ = tat[lang]
        top = ranked_top(train, TOP_WORDS, MIN_COUNT, card[SCRIPT[lang]])
        everyday = ranked_top(ttrain, EVERYDAY_WORDS, EVERYDAY_MIN_COUNT, card[SCRIPT[lang]])
        open(f"{DATA}/words_{lang}.txt", "w", encoding="utf-8").write("\n".join(top) + "\n")
        open(f"{DATA}/everyday_{lang}.txt", "w", encoding="utf-8").write("\n".join(everyday) + "\n")
        ranked_lists[f"words_{lang}"] = top
        ranked_lists[f"everyday_{lang}"] = everyday
        vocab[lang] = [w for w, c in train.most_common(60_000)] + [w for w, c in ttrain.most_common(20_000) if c >= 2]
        both = set(top) | set(everyday)

        def coverage(counter, words):
            tokens = sum(counter.values())
            return round(sum(c for w, c in counter.items() if w in words) / max(1, tokens), 3)

        app_tokens = collections.Counter()
        values_dir = {"es": "values-es", "de": "values-de", "it": "values-it", "pt": "values-pt", "fr": "values-fr",
                      "ru": "values-ru", "uk": "values-uk", "ar": "values-ar"}[lang]
        app_text = " ".join(html.unescape(m) for m in re.findall(
            r"<string[^>]*>(.*?)</string>", open(f"android/app/src/main/res/{values_dir}/strings.xml", encoding="utf-8").read(), re.S))
        app_text = re.sub(r"%\d*\$?[sd]|\\n|\\'|<[^>]+>", " ", app_text)
        for token in WORD.findall(prepare(app_text, SCRIPT[lang])):
            w = NORM[SCRIPT[lang]](token)
            if w and len(w) >= 2:
                app_tokens[w] += 1
        evaluation[f"words_{lang}"] = {
            "app_translations_coverage": {"wikipedia_10k": coverage(app_tokens, set(top)), "with_everyday": coverage(app_tokens, both)},
            "wikipedia_tokens": sum(train.values()),
            "tatoeba_tokens": sum(ttrain.values()),
            "held_out_wikipedia_coverage": {"wikipedia_10k": coverage(test, set(top)), "with_everyday": coverage(test, both)},
            "held_out_tatoeba_coverage": {"wikipedia_10k": coverage(ttest, set(top)), "with_everyday": coverage(ttest, both)},
        }

    # Letter models.
    en = set()
    for name in ENGLISH_LISTS[1:] + ["eff_short"]:
        en.update(t for t in open(f"{DATA}/{name}.txt", encoding="ascii").read().split() if t.isalpha())
    alphabets = {
        "latin": "abcdefghijklmnopqrstuvwxyz",
        "cyrillic": "абвгдежзийклмнопрстуфхцчшщъыьэюяіїєґ",
        "arabic": "ءابتثجحخدذرزسشصضطظعغفقكلمنهوي",
    }
    members = {"latin": LATIN_LANGS, "cyrillic": ["ru", "uk"], "arabic": ["ar"]}
    models = []
    for script, alphabet in alphabets.items():
        train_sets = [set(vocab[lang]) for lang in members[script]]
        if script == "latin":
            train_sets += [en] + app_latin_words()
        words = [w for s in train_sets for w in s]
        # Held-out words that are in no training set of the script (not just
        # their own language's), so the pass rates are not flattered.
        all_train = set(words)
        held = []
        for lang in members[script]:
            for _, _, test, _, _ in (results[lang], tat[lang]):
                held += [w for w, c in test.items() if c >= 2 and w not in all_train][:10_000]
        table = letter_model(words, alphabet)
        per_letter, slack, report = pick_cutoff(table, alphabet, held, seed=len(alphabet))
        models.append((alphabet, per_letter, slack, table))
        evaluation[f"letters_{script}"] = {"training_words": len(words), "cutoff": [per_letter, slack],
                                           "by_length": report}

    # Chinese characters: half Wikipedia, half everyday sentences.
    _, wtrain, _, wpairs, wtest = results["zh"]
    _, ttrain, _, tpairs, ttest = tat["zh"]
    uni = mixed(wtrain, ttrain, HAN_MIX)
    han_cond, joint = mixed_pairs([source_model(wtrain, wpairs), source_model(ttrain, tpairs)], [1 - HAN_MIX, HAN_MIX])
    chars = sorted(uni, key=lambda c: (-uni[c], c))[:HAN_CHARS]
    sweep = {}
    for kept in HAN_PAIR_OPTIONS:
        bits, rows = pair_model(uni, han_cond, joint, chars, kept)
        sweep[kept] = {"held_out_wikipedia": held_out_bits(wtest, chars, bits, rows),
                       "held_out_tatoeba": held_out_bits(ttest, chars, bits, rows)}
    full = sweep[HAN_PAIR_OPTIONS[0]]
    han_pairs = min(k for k in HAN_PAIR_OPTIONS
                    if all(sweep[k][t] - full[t] <= PAIR_LOSS_LIMIT for t in full))
    han_bits, han_rows = pair_model(uni, han_cond, joint, chars, han_pairs)
    wiki_only_chars = [c for c, _ in wtrain.most_common(HAN_CHARS)]
    w_uni, w_cond = source_model(wtrain, wpairs)
    w_joint = {k: w_uni[k[0]] * c for k, c in w_cond.items()}
    wb, wr = pair_model(w_uni, w_cond, w_joint, wiki_only_chars, 30_000)
    evaluation["han"] = {
        "chars": len(chars), "pairs_kept": han_pairs, "mix_tatoeba_share": HAN_MIX,
        "uniform_bits_per_char": round(math.log2(HAN_CHARS), 2),
        "pairs_sweep_bits_per_char": sweep,
        "wikipedia_only_model": {"held_out_wikipedia": held_out_bits(wtest, wiki_only_chars, wb, wr),
                                 "held_out_tatoeba": held_out_bits(ttest, wiki_only_chars, wb, wr)},
    }

    # Pinyin from the same mixture via the Unihan readings.
    readings = {}
    with zipfile.ZipFile(glob.glob(f"{dl}/Unihan.zip")[0]) as z:
        for line in z.read("Unihan_Readings.txt").decode("utf-8").splitlines():
            if "\tkMandarin\t" in line:
                cp, _, value = line.split("\t")
                readings[chr(int(cp[2:], 16))] = toneless(value.split()[0])
    def syllable_counts(char_counts, pair_counts):
        su, sp = collections.Counter(), collections.Counter()
        for ch, n in char_counts.items():
            if ch in readings:
                su[readings[ch]] += n
        for pair, n in pair_counts.items():
            a, b = readings.get(pair[0]), readings.get(pair[1])
            if a and b:
                sp[(a, b)] += n
        return su, sp

    w_su, w_sp = syllable_counts(wtrain, wpairs)
    t_su, t_sp = syllable_counts(ttrain, tpairs)
    syl = mixed(w_su, t_su, HAN_MIX)
    syl_cond, syl_joint = mixed_pairs([source_model(w_su, w_sp), source_model(t_su, t_sp)], [1 - HAN_MIX, HAN_MIX])
    syllables = sorted(syl, key=lambda s: (-syl[s], s))

    def as_syllables(runs):
        out = []
        for run in runs:
            seq = []
            for ch in run:
                r = readings.get(ch)
                if r is None:
                    if seq:
                        out.append(seq)
                    seq = []
                else:
                    seq.append(r)
            if seq:
                out.append(seq)
        return out

    wsyl, tsyl = as_syllables(wtest), as_syllables(ttest)
    psweep = {}
    for kept in PINYIN_PAIR_OPTIONS:
        bits, rows = pair_model(syl, syl_cond, syl_joint, syllables, kept)
        psweep[kept] = {"held_out_wikipedia": held_out_bits(wsyl, syllables, bits, rows),
                        "held_out_tatoeba": held_out_bits(tsyl, syllables, bits, rows)}
    pfull = psweep[PINYIN_PAIR_OPTIONS[0]]
    pinyin_pairs = min(k for k in PINYIN_PAIR_OPTIONS
                       if all(psweep[k][t] - pfull[t] <= PAIR_LOSS_LIMIT for t in pfull))
    syl_bits, syl_rows = pair_model(syl, syl_cond, syl_joint, syllables, pinyin_pairs)
    evaluation["pinyin"] = {"syllables": len(syllables), "pairs_kept": pinyin_pairs,
                            "uniform_bits_per_syllable": round(math.log2(len(syllables)), 2),
                            "pairs_sweep_bits_per_syllable": psweep}

    # The merged, front-coded dictionary.
    best = {}

    def add(word, rank):
        b = word.encode("utf-8")
        if rank < best.get(b, 1 << 30):
            best[b] = rank

    for name in ENGLISH_LISTS:
        for r, w in enumerate(open(f"{DATA}/{name}.txt", encoding="utf-8").read().split(), 1):
            add(w, r)
    eff = open(f"{DATA}/eff_short.txt", encoding="ascii").read().split()
    for w in eff:
        add(w, len(eff))
    for r, w in enumerate(PHASM_WORDS, 1):
        add(w, r)
    for w in PUBLISHED_EXAMPLES:
        add(w, 1)
    for words in ranked_lists.values():
        for r, w in enumerate(words, 1):
            add(w, r)
    dictionary = bytearray(varint(sum(len(w) for w in best)) + varint(len(best)))
    prev = b""
    for w in sorted(best):
        k = 0
        while k < min(len(prev), len(w), 255) and prev[k] == w[k]:
            k += 1
        suffix = w[k:]
        assert len(suffix) < 256
        dictionary += bytes([k, len(suffix)]) + suffix + bytes([min(255, round(math.log2(best[w]) * 8))])
        prev = w

    blob = bytearray(b"PHM2")
    blob += dictionary
    blob += length_prefixed("\n".join(eff).encode("ascii"))
    blob += length_prefixed("\n".join(PUBLISHED_EXAMPLES).encode("utf-8"))
    blob += length_prefixed(fold_text.encode("ascii"))
    for alphabet, per_letter, slack, table in models:
        blob += length_prefixed(alphabet.encode("utf-8")) + struct.pack("<dd", per_letter, slack) + table
    blob += length_prefixed("".join(chars).encode("utf-8")) + han_bits + delta_pairs(han_rows)
    blob += length_prefixed("\n".join(syllables).encode("ascii")) + syl_bits + delta_pairs(syl_rows)
    raw_path = f"{os.path.dirname(os.path.abspath(dl))}/meter.bin"
    open(raw_path, "wb").write(bytes(blob))
    subprocess.run(["brotli", "-q", "11", "-w", "24", "-f", "-o", f"{DATA}/meter.bin.br", raw_path], check=True)
    brotli_version = subprocess.run(["brotli", "--version"], capture_output=True, text=True).stdout.strip()
    evaluation["blob"] = {"dictionary_words": len(best), "raw_bytes": len(blob),
                          "brotli_bytes": os.path.getsize(f"{DATA}/meter.bin.br"), "brotli_tool": brotli_version}

    json.dump(evaluation, open(f"{DATA}/language-eval.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(evaluation, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
