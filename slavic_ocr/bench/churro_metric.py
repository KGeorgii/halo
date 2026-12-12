"""CHURRO-DS's page metric, so our outputs are scored the way the CHURRO leaderboard scores everyone's.

Adapted from stanford-oval/Churro at commit 23c3ac65781443b18d87c8cdac5f77445c3319e6 (Apache License 2.0):
src/churro_ocr/prompts/ocr.py (strip_ocr_output_tag, strip_rich_ocr_markup_to_plain_text),
tooling/evaluation/xml_utils.py (extract_actual_text_from_xml) and tooling/evaluation/normalization.py
(normalize_characters, normalize_text_for_evaluation). Changes: the Arabic branch is dropped (no Arabic here), logging
is removed, and the Levenshtein distance is ocr_eval.metrics.edit_distance (unit costs, the same distance as
rapidfuzz's Levenshtein that CHURRO uses).

The score of a page is the normalized Levenshtein similarity, 1 - distance / max(len(prediction), len(gold)), after
both texts go through the same steps: the <output> wrapper and any HistoricalDocument XML are reduced to text,
markdown and HTML are stripped, the text is lowercased, dashes become "-", runs of 3+ hyphens are removed, words
hyphenated across a line break are joined, NFKC is applied (long s becomes s) and whitespace is collapsed. CHURRO
averages it over pages: per language, and over all printed pages.
"""

from __future__ import annotations

import html
import re
import unicodedata
import xml.etree.ElementTree as ET

from ocr_eval.metrics import edit_distance

OUTPUT_TAG = "output"


def strip_ocr_output_tag(text: str, *, output_tag: str = OUTPUT_TAG) -> str:
    outer = re.compile(rf"^\s*<{re.escape(output_tag)}>\s*(.*?)\s*</{re.escape(output_tag)}>\s*$", flags=re.DOTALL)
    match = outer.match(text)
    if match is not None:
        return match.group(1).strip()
    return re.sub(rf"</?{re.escape(output_tag)}\b[^>]*>", "", text, flags=re.IGNORECASE).strip()


def strip_rich_ocr_markup_to_plain_text(text: str) -> str:
    cleaned = text.strip()
    if not cleaned:
        return ""
    cleaned = re.sub(r"!\[[^\]]*]\([^)]+\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)]\([^)]+\)", r"\1", cleaned)
    html_replacements = (
        (r"(?is)<\s*input\b[^>]*\bchecked(?:=(?:\"[^\"]*\"|'[^']*'|[^\s>]+))?[^>]*>", "[x]"),
        (r"(?is)<\s*input\b[^>]*>", "[ ]"),
        (r"(?i)<\s*br\s*/?\s*>", "\n"),
        (r"(?i)<\s*hr\s*/?\s*>", "\n"),
        (r"(?i)</\s*(?:p|div|h[1-6]|ul|ol|table|tr|li|pre|caption)\s*>", "\n"),
        (r"(?i)</\s*(?:td|th)\s*>", " | "),
        (r"(?i)<\s*li\b[^>]*>", ""),
        ((r"(?i)</?\s*(?:table|thead|tbody|tfoot|tr|td|th|p|div|span|h[1-6]|ul|ol|"
          r"strong|em|b|i|u|sup|sub|code|pre|a|math|chem|caption|small|big)\b[^>]*>"), ""),
        (r"(?i)<\s*img\b[^>]*>", ""),
    )
    for pattern, replacement in html_replacements:
        cleaned = re.sub(pattern, replacement, cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"(?is)</?[a-z][^>]*>", "", cleaned)
    cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-+*]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*>\s?", "", cleaned)
    cleaned = cleaned.replace("```", "").replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"[ \t]+\n", "\n", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    lines: list[str] = []
    saw_content = False
    for raw_line in cleaned.splitlines():
        line = re.sub(r"\s*\|\s*$", "", raw_line.strip())
        line = re.sub(r"^\|\s*", "", line)
        line = re.sub(r"\s*\|\s*", " | ", line)
        if line:
            lines.append(line)
            saw_content = True
            continue
        if saw_content and lines and lines[-1] != "":
            lines.append("")
    return "\n".join(lines).strip()


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[1] if "}" in tag else tag


def _remove_tag(xml_content: str, tag_name: str) -> str:
    if f"<{tag_name}" not in xml_content:
        return xml_content
    inner = re.sub(rf"<{tag_name}\b[^>]*>.*?</{tag_name}>", "", xml_content, flags=re.DOTALL)
    return re.sub(rf"<{tag_name}\b[^>]*/>", "", inner)


def extract_actual_text_from_xml(xml_content: str) -> str:
    """The text of a HistoricalDocument XML transcription, or the input unchanged when it isn't one."""
    if "HistoricalDocument" not in xml_content:
        return xml_content
    for tag_name in ("Description", "Deletion", "Illegible", "Gap"):
        xml_content = _remove_tag(xml_content, tag_name)
    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return ""
    page_texts: list[str] = []
    for page in root.iter():
        if _local_name(page.tag) != "Page":
            continue
        sections: list[str] = []
        for child in page.iter():
            if _local_name(child.tag) not in {"Header", "Body", "Footer"}:
                continue
            lines = [line.strip() for line in child.itertext() if line.strip()]
            if lines:
                sections.append("\n".join(lines))
        if sections:
            page_texts.append("\n".join(sections))
    return "\n\n".join(page_texts).strip()


SUBSTITUTIONS = {"": "st", "": "ct", "": "ss", "": "si", "": "ssi", "": "sl",
                 "’": "'", "¬": "-"}
SUBSTITUTION_PATTERN = re.compile("|".join(map(re.escape, SUBSTITUTIONS)))


def normalize_characters(text: str, *, keep_long_s: bool = True) -> str:
    text = re.sub(r"(?<=\d)(?=[↉½⅓¼⅕⅙⅐⅛⅑⅒⅔⅖¾⅗⅜⅘⅚⅞])", " ", text)
    placeholder = ""
    if keep_long_s:
        text = text.replace("ſ", placeholder)
    text = unicodedata.normalize("NFKC", text)
    if keep_long_s:
        text = text.replace(placeholder, "ſ")
    return re.sub(r"(^|\s)~(?=\w)", r"\1", SUBSTITUTION_PATTERN.sub(lambda match: SUBSTITUTIONS[match.group(0)], text))


def normalize_text_for_evaluation(text: str) -> str:
    text = strip_rich_ocr_markup_to_plain_text(text).lower()
    text = re.sub(r"[*_`~#]", "", text)
    text = re.sub(r"[–—−‑‒―‐]", "-", text)
    text = re.sub(r"\[figure\s+\d+\]", "", text)
    text = re.sub(r"-{3,}", "", text)
    text = re.sub(r"\s+([.,?!;:])", r"\1", text)
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    text = text.strip("-")
    return re.sub(r"\s+", " ", normalize_characters(text, keep_long_s=False)).strip()


def prepare(text: str) -> str:
    """What CHURRO compares: the same steps for a prediction and for the gold transcription."""
    return normalize_text_for_evaluation(extract_actual_text_from_xml(strip_ocr_output_tag(text or "")))


def gold_text(transcription: str) -> str:
    """A CHURRO gold transcription as plain text with its line breaks, for scoring with this project's CER."""
    return extract_actual_text_from_xml(strip_ocr_output_tag(transcription or ""))


def similarity(prediction: str, gold: str) -> float:
    """CHURRO's normalized Levenshtein similarity for one page, in [0, 1]."""
    predicted, reference = prepare(prediction), prepare(gold)
    longer = max(len(predicted), len(reference))
    return 1.0 if longer == 0 else 1 - edit_distance(predicted, reference) / longer
