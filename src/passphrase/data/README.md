# Passphrase meter data

Data for `core/src/passphrase/` (the strength meter). Only words with their
frequency rank and letter statistics are kept, never source text. Design and
calibration: `docs/design/app/passphrase-strength.md`.

**What core compiles in:** `meter.bin.br` only. It is one brotli blob
(quality 11), about 0.4 MB, decompressed once on first use by
`core/src/passphrase/data.rs`, which documents the layout:

- a front-coded, sorted word list merging every ranked list below, with log2
  of each word's best rank in eighths of a bit;
- the generator's word list, the published example passphrases (rank 1), the
  accent table and three letter-pair models;
- the Chinese character model and the pinyin model.

**The `.txt` lists** are the readable results and the packer's inputs. The
library does not compile them in, but they stay in the crate: the test
`blob_matches_the_word_lists` reads them and checks that the blob holds
exactly these words at these ranks (to 1/16 bit), so the blob cannot drift
from the lists in git. `core/scripts/build-passphrase-languages.py` rebuilds
`meter.bin.br`, `words_*`, `everyday_*` and `language-eval.json` from the
cached counts (the downloads stay outside the repository).

**Tokenising** (both counters): text is NFC-normalised; Arabic text loses its
marks (harakat, Quranic marks, the tatweel) before it is split into words; an
apostrophe (' ’ ʼ) between two letters joins them (`don't` is counted as
`dont`, `пам'ять` as `память`), as core's lookup skips it. Persian and Urdu
letters are mapped to their Arabic base (ی/ي, ک/ك, ہ/ه, …), so Persian and
Urdu words meet the Arabic model and lists (there are no Persian or Urdu
lists of their own).

**Versions and dates** of the last build (2026-11-29): the Wikipedia dumps
`*wiki-latest-pages-articles1.xml-*.bz2` as published on dumps.wikimedia.org
on 1-6 November 2026 (it, pt, zh 1 Nov; ar, es, fr, ru, uk 2 Nov; de 6 Nov),
downloaded 2026-11-28; the Tatoeba per-language sentence exports downloaded
2026-11-29; packed with the brotli command-line tool 1.2.0 (`brotli -q 11`;
another version may write other bytes for the same data, the test above still
decides). Two runs on the same downloads give a byte-identical blob: ties
between equal counts keep the order in which the words first appear in the
text (`Counter.most_common` is stable), the pair tables and the character and
syllable lists break ties by the symbols, and nothing depends on Python's
per-run string hashing.

| Files | Source | Licence | Built by |
|---|---|---|---|
| `passwords.txt`, `english_wikipedia.txt`, `female_names.txt`, `male_names.txt`, `surnames.txt` | zxcvbn frequency lists (Dropbox; Xato password corpus, English Wikipedia, US census names) | MIT (`LICENSE-zxcvbn.txt`) | `core/scripts/build-passphrase-lists.py` |
| `eff_short.txt` | EFF Short Wordlist #1, the apps' copy (1,294 words) | CC BY 3.0 US (Electronic Frontier Foundation) | copied from `ios/Phasm/Services/EFFWordList.swift` (test `app_generator_lists_match` checks both apps' copies) |
| `words_{es,de,it,pt,fr,ru,uk,ar}.txt` | Word frequencies counted from the first articles file of each Wikipedia (dumps.wikimedia.org, 40,000 articles per language) | Counts derived from Wikipedia text (CC BY-SA 4.0); credit: Wikipedia contributors | `core/scripts/build-passphrase-languages.py` |
| `everyday_{es,de,it,pt,fr,ru,uk,ar}.txt` | Word frequencies counted from the Tatoeba sentences of each language (downloads.tatoeba.org per-language exports) | Counts derived from Tatoeba sentences (CC BY 2.0 FR); credit: Tatoeba contributors | same |
| In `meter.bin.br`: letter models, Chinese character model | The Wikipedia and Tatoeba counts above (Chinese: half each), the zxcvbn English lists and the app's own translations | as above | same |
| In `meter.bin.br`: pinyin model | Unihan `kMandarin` readings of those Chinese characters | Unicode License v3 (`LICENSE-unicode.txt`), Unihan © Unicode, Inc. | same |
| In `meter.bin.br`: accent table | Unicode decompositions of accented Latin letters | Unicode License v3 | same |
| `language-eval.json` | Held-out evaluation (every 10th article and sentence kept out of the counts; held-out words seen anywhere in the training text are left out of the letter-model test) and the pair-pruning sweeps | — | same |
