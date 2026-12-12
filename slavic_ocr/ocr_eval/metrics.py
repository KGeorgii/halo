"""OCR metrics for printed Slavic text: character error rate, plus what happens to the letters that carry each language.

Every number comes from one character alignment of the reference and the hypothesis after the same normalization,
so the CER and the per-letter counts describe the same edits.

Language codes (an item's `lang`) and the letters each one tracks:
  Cyrillic  ru       modern Russian (no tracked letters; ё is measured both ways, below)
            ru-old   Russian before the 1918 reform: ѣ, і, ѳ, ѵ and the word-final ъ
            uk       Ukrainian: і, ї, є, ґ
            be       Belarusian: і, ў, ё
            bg       Bulgarian (no tracked letters; Russian-only letters count as foreign)
            bg-old   Bulgarian before the 1945 reform: ѣ, ѫ and the word-final ъ
            mk       Macedonian: ѓ, ќ, ѕ, љ, њ, џ, ј
            sr       Serbian in Cyrillic: ђ, ћ, љ, њ, џ, ј
  Latin     pl       Polish: ą ć ę ł ń ó ś ź ż
            cs       Czech: á č ď é ě í ň ó ř š ť ú ů ý ž
            sk       Slovak: á ä č ď é í ĺ ľ ň ó ô ŕ š ť ú ý ž
            sl       Slovene: č š ž
            hr, bs, sr-Latn   Croatian, Bosnian, Serbian in Latin script: č ć đ š ž
A language's foreign letters are the other alphabets' letters it does not have (ы in Ukrainian, ђ in Macedonian,
ř in Polish ...), so one inventory per alphabet below defines everything.

Per-letter metrics (modeled on the Historical Character Preservation Rate and Archaic Insertion Rate of
arXiv:2510.06743, but defined here for these languages):
  kept_rate       tracked letters in the reference reproduced exactly
  swapped_rate    tracked letters replaced by the form a normalizing reading writes: the modern or Russian letter
                  (ѣ->е, і->и, ґ->г, ѓ->г), the bare Latin letter (ł->l, ř->r), or a neighbor's letter (ć->č, ѓ->ђ)
  dropped_rate    tracked letters deleted (a dropped word-final ъ is the modern spelling)
  archaic_per_1k  historical letters the output inserts where the reference has none, per 1,000 output characters
                  (ѣ in modern Russian, long s in modern Latin print)
  foreign_per_1k  letters the language does not use, inserted, per 1,000 output characters

Russian only (ru, ru-old): most Russian print sets е where ё is meant, and a model may put the dots back, which a
faithful transcription must not do.
  yo_kept_rate     printed ё reproduced as ё
  yo_added_per_1k  ё written where the page prints е, per 1,000 output characters

ru-old and bg-old: the paper's over-historicization, the other direction from swapping.
  hypercorrected_per_1k  a letter of the old orthography or a word-final ъ written where the page prints something
                         else, per 1,000 output characters (ѣ for е in the wrong word, ъ after a word that has none)

Every language: letters read in the wrong script.
  script_swapped_per_1k         a Cyrillic letter of the reference read as a Latin one or the reverse (Serbian ј as
                                j, Macedonian ѕ as s, a whole Serbian page transliterated), per 1,000 reference
                                characters
  latin_in_cyrillic_per_1k      Latin letters inside Cyrillic words in the output, per 1,000 output characters
  latin_in_cyrillic_ref_per_1k  the same in the ground truth: should be 0, so anything else means the reference needs
                                cleaning

Across languages: macro_cer and macro_kept_rate average the per-language values, so the languages with the most
items do not decide the headline.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np

_WHITESPACE = re.compile(r"\s+")
_APOSTROPHES = "'’ʼʹ′`"
_CANONICAL_APOSTROPHE = "’"
_CYRILLIC_LETTER = re.compile(r"[Ѐ-ӿԀ-ԯ]")
# A Latin letter with a Cyrillic letter right before or after it, inside one word.
_LATIN_IN_CYRILLIC = re.compile(r"(?<=[Ѐ-ӿԀ-ԯ])[A-Za-z]|[A-Za-z](?=[Ѐ-ӿԀ-ԯ])")
# Typographic ligatures and the single-codepoint Serbo-Croatian digraphs read as the letters they join.
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ǆ": "dž", "ǅ": "Dž",
                            "Ǆ": "DŽ", "ǉ": "lj", "ǈ": "Lj", "Ǉ": "LJ", "ǌ": "nj", "ǋ": "Nj", "Ǌ": "NJ"})

# ---- Letter inventories, lowercase; capitals are added when the specs are built.
# Whole Cyrillic alphabets. The two old orthographies add the letters their reforms removed.
_CYRILLIC_ALPHABETS = {
    "ru": "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "ru-old": "абвгдеёжзийклмнопрстуфхцчшщъыьэюяіѣѳѵ",  # until 1918
    "uk": "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя",
    "be": "абвгдеёжзійклмнопрстуўфхцчшыьэюя",
    "bg": "абвгдежзийклмнопрстуфхцчшщъьюя",
    "bg-old": "абвгдежзийклмнопрстуфхцчшщъьюяѣѫ",  # until 1945
    "mk": "абвгдѓежзѕијклљмнњопрстќуфхцчџш",
    "sr": "абвгдђежзијклљмнњопрстћуфхцчџш",
}
# Only the Latin letters with diacritics or a stroke: the plain a-z are shared by every Latin alphabet here.
_LATIN_ALPHABETS = {
    "pl": "ąćęłńóśźż",
    "cs": "áčďéěíňóřšťúůýž",
    "sk": "áäčďéíĺľňóôŕšťúýž",
    "sl": "čšž",
    "hr": "čćđšž",  # Bosnian and Serbian in Latin script use the same letters
}
# Tracked Cyrillic letters and what a normalizing reading writes instead: the modern or Russian letter, or the
# neighbor's (Macedonian ѓ read as Serbian ђ). Languages without an entry track no letters.
_CYRILLIC_SWAPS = {
    "ru-old": {"ѣ": "её", "і": "и", "ѳ": "ф", "ѵ": "и"},
    "uk": {"і": "и", "ї": "иі", "є": "еэ", "ґ": "г"},
    "be": {"і": "и", "ў": "ув", "ё": "е"},
    "bg-old": {"ѣ": "ея", "ѫ": "ъау"},
    "mk": {"ѓ": "гђ", "ќ": "кћ", "ѕ": "з", "љ": "л", "њ": "н", "џ": "цчђ", "ј": "йи"},
    "sr": {"ђ": "дџѓ", "ћ": "чцќ", "љ": "л", "њ": "н", "џ": "цчђ", "ј": "йи"},
}
_ARCHAIC = {"ru": "ѣіѳѵ", "uk": "ѣѳѵ", "be": "ѣѳѵ", "bg": "ѣѫ"}  # letters an older spelling of the language used
_HISTORICAL = {"ru-old": "ѣіѳѵ", "bg-old": "ѣѫ"}  # old-orthography letters, for hypercorrection
# Latin letters that Slavic alphabets set apart and a careless reading mixes up.
_LATIN_CONFUSIONS = ("ćč", "śš", "źžż", "ńň", "éě", "úů", "ĺľ", "ŕř", "óô", "áä")
_LATIN_BARE = {"ł": "l", "đ": "d"}  # letters Unicode does not decompose
_LONG_S = "ſ"  # archaic in every modern Latin alphabet here; its capital is a plain S, so it is never cased

_CYRILLIC_POOL = frozenset("".join(_CYRILLIC_ALPHABETS.values()))
_LATIN_POOL = frozenset("".join(_LATIN_ALPHABETS.values()))


@dataclass(frozen=True)
class LangSpec:
    tracked: frozenset[str]  # letters whose fate we count
    counterparts: dict[str, frozenset[str]]  # tracked letter -> the substitutions that count as "swapped"
    archaic: frozenset[str]  # historical letters that should not appear unless printed
    foreign: frozenset[str]  # letters the language does not use
    historical: frozenset[str] = frozenset()  # letters of an old orthography (ru-old, bg-old): hypercorrection
    final_yer: bool = False  # old orthographies: the word-final ъ is tracked too
    track_yo: bool = False  # Russian: printed ё kept, and ё added where the page has е


def _cased(letters) -> frozenset[str]:
    """The letters and their capitals (a capital only where it lowercases back to the letter)."""
    found = set(letters)
    found |= {letter.upper() for letter in letters if letter.upper().lower() == letter and letter.upper() != letter}
    return frozenset(found)


def _cased_swaps(swaps: dict[str, str]) -> dict[str, frozenset[str]]:
    out = {letter: frozenset(others) for letter, others in swaps.items()}
    out |= {letter.upper(): frozenset(others.upper()) for letter, others in swaps.items()
            if letter.upper().lower() == letter}
    return out


def _bare(letter: str) -> str:
    return _LATIN_BARE.get(letter) or unicodedata.normalize("NFD", letter)[0]


def _latin_swaps(letters: str) -> dict[str, str]:
    """Each letter -> its bare form and the letters it is confused with."""
    return {letter: _bare(letter) + "".join(group.replace(letter, "") for group in _LATIN_CONFUSIONS
                                            if letter in group)
            for letter in letters}


def _cyrillic_spec(lang: str) -> LangSpec:
    swaps, archaic, historical = _CYRILLIC_SWAPS.get(lang, {}), _ARCHAIC.get(lang, ""), _HISTORICAL.get(lang, "")
    return LangSpec(
        tracked=_cased(swaps),
        counterparts=_cased_swaps(swaps),
        archaic=_cased(archaic),
        foreign=_cased(_CYRILLIC_POOL - set(_CYRILLIC_ALPHABETS[lang]) - set(archaic)),
        historical=_cased(historical),
        final_yer=bool(historical),
        track_yo=lang in ("ru", "ru-old"),
    )


def _latin_spec(lang: str) -> LangSpec:
    letters = _LATIN_ALPHABETS[lang]
    return LangSpec(
        tracked=_cased(letters),
        counterparts=_cased_swaps(_latin_swaps(letters)),
        archaic=frozenset(_LONG_S),
        foreign=_cased(_LATIN_POOL - set(letters)),
    )


LANG_SPECS: dict[str, LangSpec] = {lang: _cyrillic_spec(lang) for lang in _CYRILLIC_ALPHABETS}
LANG_SPECS |= {lang: _latin_spec(lang) for lang in _LATIN_ALPHABETS}
LANG_SPECS["bs"] = LANG_SPECS["sr-Latn"] = LANG_SPECS["hr"]
HISTORICAL_LETTERS = LANG_SPECS["ru-old"].historical  # kept for callers of the Russian-only version
_DEFAULT_SPEC = LangSpec(tracked=frozenset(), counterparts={}, archaic=frozenset(), foreign=frozenset())


def _script(letter: str | None) -> str | None:
    """Cyrl or Latn for a letter, None for anything else."""
    if letter is None or not letter.isalpha():
        return None
    if _CYRILLIC_LETTER.match(letter):
        return "Cyrl"
    return "Latn" if unicodedata.name(letter, "").startswith("LATIN") else None

# Above this many DP cells an item is scored for CER only (two-row DP), without the alignment the letter counts need.
MAX_ALIGNMENT_CELLS = 30_000_000


def normalize(text: str) -> str:
    """NFC, ligatures spelled out, soft hyphens removed, apostrophe variants unified, every whitespace run one space."""
    text = unicodedata.normalize("NFC", text or "").translate(_LIGATURES).replace("­", "")
    text = "".join(_CANONICAL_APOSTROPHE if ch in _APOSTROPHES else ch for ch in text)
    return _WHITESPACE.sub(" ", text).strip()


def _codes(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)


def _dp_matrix(ref: str, hyp: str) -> np.ndarray:
    """Levenshtein DP over code points, one vectorized row at a time. Insertions along a row are a running minimum:
    cur[j] = min over k <= j of (tmp[k] + j - k)."""
    a, b = _codes(ref), _codes(hyp)
    n, m = len(a), len(b)
    matrix = np.empty((n + 1, m + 1), dtype=np.int32)
    columns = np.arange(m + 1, dtype=np.int32)
    matrix[0] = columns
    row = np.empty(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        previous = matrix[i - 1]
        row[0] = i
        np.minimum(previous[1:] + 1, previous[:-1] + (b != a[i - 1]), out=row[1:])
        matrix[i] = np.minimum.accumulate(row - columns) + columns
    return matrix


def edit_distance(ref: str, hyp: str) -> int:
    """Distance only, in two rows of memory."""
    a, b = _codes(ref), _codes(hyp)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return max(n, m)
    columns = np.arange(m + 1, dtype=np.int32)
    previous = columns.copy()
    row = np.empty(m + 1, dtype=np.int32)
    for i in range(1, n + 1):
        row[0] = i
        np.minimum(previous[1:] + 1, previous[:-1] + (b != a[i - 1]), out=row[1:])
        previous = np.minimum.accumulate(row - columns) + columns
    return int(previous[m])


def align(ref: str, hyp: str) -> tuple[list[tuple[int | None, int | None]], int]:
    """Index pairs (ref_i, hyp_j), None for an inserted or deleted character, and the edit distance.
    Ties prefer a match or substitution, then a deletion."""
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return [(i, None) for i in range(n)] + [(None, j) for j in range(m)], max(n, m)
    matrix = _dp_matrix(ref, hyp)
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and matrix[i, j] == matrix[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and matrix[i, j] == matrix[i - 1, j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs, int(matrix[n, m])


def _is_final_yer(text: str, index: int) -> bool:
    if text[index] not in "ъЪ":
        return False
    following = text[index + 1] if index + 1 < len(text) else ""
    return not _CYRILLIC_LETTER.match(following)


def latin_in_cyrillic(text: str) -> int:
    """Latin letters standing next to a Cyrillic letter in the same word."""
    return len(_LATIN_IN_CYRILLIC.findall(text))


def score_item(reference: str, hypothesis: str, lang: str | None = None) -> dict:
    """Counts for one item; :func:`aggregate` turns a list of them into rates."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    counts: Counter = Counter(ref_chars=len(ref), hyp_chars=len(hyp), items=1,
                              latin_hyp=latin_in_cyrillic(hyp), latin_ref=latin_in_cyrillic(ref))
    if len(ref) * len(hyp) > MAX_ALIGNMENT_CELLS:
        counts["edits"] = edit_distance(ref, hyp)
        counts["unaligned_items"] = 1
        return dict(counts)

    pairs, distance = align(ref, hyp)
    counts["edits"] = distance
    spec = LANG_SPECS.get(lang or "", _DEFAULT_SPEC)
    previous: tuple[int | None, int | None] = (None, None)
    for ref_i, hyp_j in pairs:
        ref_char = ref[ref_i] if ref_i is not None else None
        hyp_char = hyp[hyp_j] if hyp_j is not None else None
        if ref_char is None:
            counts["insertions"] += 1
        elif hyp_char is None:
            counts["deletions"] += 1
        elif ref_char != hyp_char:
            counts["substitutions"] += 1
            ref_script, hyp_script = _script(ref_char), _script(hyp_char)
            if ref_script and hyp_script and ref_script != hyp_script:
                counts["script_swapped"] += 1

        if ref_char is not None and (ref_char in spec.tracked or (spec.final_yer and _is_final_yer(ref, ref_i))):
            counts["tracked"] += 1
            swaps = spec.counterparts.get(ref_char, ())
            # A letter written as two (đ as dj) aligns with the second; the first is the inserted one just before.
            spelled_out = (hyp_j is not None and previous[0] is None and previous[1] == hyp_j - 1
                           and hyp[hyp_j - 1] in swaps)
            if hyp_char == ref_char:
                counts["tracked_kept"] += 1
            elif hyp_char is None:
                counts["tracked_dropped"] += 1
            elif hyp_char in swaps or spelled_out:
                counts["tracked_swapped"] += 1
        if hyp_char is not None and hyp_char != ref_char:
            if hyp_char in spec.archaic:
                counts["archaic_inserted"] += 1
            if hyp_char in spec.foreign:
                counts["foreign_inserted"] += 1
            if (spec.historical and ref_char not in spec.historical
                    and (hyp_char in spec.historical or (spec.final_yer and _is_final_yer(hyp, hyp_j)))):
                counts["hypercorrected"] += 1  # one historical letter read as another is a plain substitution
        if spec.track_yo:
            if ref_char in ("ё", "Ё"):
                counts["yo_printed"] += 1
                counts["yo_kept"] += hyp_char == ref_char
            elif ref_char in ("е", "Е") and hyp_char in ("ё", "Ё"):
                counts["yo_added"] += 1
        previous = (ref_i, hyp_j)
    return dict(counts)


def _rate(numerator: int, denominator: int, scale: float = 1.0) -> float | None:
    return round(scale * numerator / denominator, 6) if denominator else None


def summarize(counts: Counter) -> dict:
    return {
        "items": counts["items"],
        "cer": _rate(counts["edits"], counts["ref_chars"]),
        "insertion_rate": _rate(counts["insertions"], counts["ref_chars"]),
        "deletion_rate": _rate(counts["deletions"], counts["ref_chars"]),
        "substitution_rate": _rate(counts["substitutions"], counts["ref_chars"]),
        "tracked_letters": counts["tracked"],
        "kept_rate": _rate(counts["tracked_kept"], counts["tracked"]),
        "swapped_rate": _rate(counts["tracked_swapped"], counts["tracked"]),
        "dropped_rate": _rate(counts["tracked_dropped"], counts["tracked"]),
        "archaic_per_1k": _rate(counts["archaic_inserted"], counts["hyp_chars"], 1000),
        "foreign_per_1k": _rate(counts["foreign_inserted"], counts["hyp_chars"], 1000),
        "yo_kept_rate": _rate(counts["yo_kept"], counts["yo_printed"]),
        "yo_added_per_1k": _rate(counts["yo_added"], counts["hyp_chars"], 1000),
        "hypercorrected_per_1k": _rate(counts["hypercorrected"], counts["hyp_chars"], 1000),
        "script_swapped_per_1k": _rate(counts["script_swapped"], counts["ref_chars"], 1000),
        "latin_in_cyrillic_per_1k": _rate(counts["latin_hyp"], counts["hyp_chars"], 1000),
        "latin_in_cyrillic_ref_per_1k": _rate(counts["latin_ref"], counts["ref_chars"], 1000),
        "unaligned_items": counts["unaligned_items"],
    }


def bootstrap_cer(item_counts: list[dict], resamples: int = 2000, seed: int = 0) -> list[float] | None:
    """95% interval of the micro-averaged CER, from resampling items with replacement. None below two items."""
    pairs = np.asarray([(c["edits"], c["ref_chars"]) for c in item_counts if c.get("ref_chars")], dtype=np.float64)
    if len(pairs) < 2:
        return None
    picks = np.random.default_rng(seed).integers(0, len(pairs), size=(resamples, len(pairs)))
    cer = pairs[picks, 0].sum(axis=1) / pairs[picks, 1].sum(axis=1)
    low, high = np.percentile(cer, [2.5, 97.5])
    return [round(float(low), 6), round(float(high), 6)]


def aggregate(scored: list[tuple[str | None, dict]]) -> dict:
    """Micro-averaged over characters, overall and per language. `scored` holds (lang, score_item(...)) pairs."""
    total: Counter = Counter()
    by_lang: dict[str, Counter] = {}
    item_cers = []
    for lang, item in scored:
        total.update(item)
        by_lang.setdefault(lang or "unknown", Counter()).update(item)
        if item.get("ref_chars"):
            item_cers.append(item["edits"] / item["ref_chars"])
    summary = summarize(total)
    summary["mean_item_cer"] = round(float(np.mean(item_cers)), 6) if item_cers else None
    per_lang = {lang: summarize(counts) for lang, counts in sorted(by_lang.items())}
    for key, name in (("cer", "macro_cer"), ("kept_rate", "macro_kept_rate")):
        values = [stats[key] for stats in per_lang.values() if stats[key] is not None]
        summary[name] = round(float(np.mean(values)), 6) if values else None
    summary["languages"] = len(per_lang)
    summary["by_lang"] = per_lang
    return summary
