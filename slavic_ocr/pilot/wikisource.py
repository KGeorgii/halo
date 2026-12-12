"""Scanned pages and their proofread transcriptions from the Slavic Wikisources, for the OCR pilot.

Every Wikisource runs the same ProofreadPage extension, so one client covers all twelve. The harvester samples random
pages from the Page namespace and keeps those marked validated (4) or proofread (3), validated first. It takes the
transcription as the wiki renders the page, reduced to text, and the scan as the wiki's own thumbnail of that page.

Each page is labeled by its wiki and the letters on it: ѣ or a word-final ъ on a Russian page makes it ru-old. A page
whose letters don't fit its wiki is skipped, such as a Russian text on the Ukrainian Wikisource, Church Slavonic, or
Czech from before the 1849 spelling reform. Few pages come from any one file or series, so that one encyclopedia
does not fill a language.

The transcription conventions are each wiki's own: hyphenation, running heads, footnotes. Read a few pages per
language before trusting the numbers.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from pilot.store import new_file, read_all

# wiki subdomain -> the language codes its pages can get (ocr_eval/metrics.py knows them all)
WIKIS: dict[str, tuple[str, ...]] = {
    "ru": ("ru", "ru-old"), "uk": ("uk",), "be": ("be",), "bg": ("bg", "bg-old"), "mk": ("mk",),
    "sr": ("sr", "sr-Latn"), "hr": ("hr",), "bs": ("bs",), "sl": ("sl",), "cs": ("cs",), "sk": ("sk",),
    "pl": ("pl",),
}
CODES = tuple(code for codes in WIKIS.values() for code in codes)

_CYRILLIC = re.compile(r"[Ѐ-ԯ]")
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_FINAL_YER = re.compile(r"[ъЪ](?!\w)")
_CHURCH_SLAVONIC = "ѧѡѿꙋѯѱꙗѥ҃҇"  # small yus, omega, ot, uk, ksi, psi, iotified letters, titlo
# Letters each Latin-script wiki's pages must show, so that a Latin or German text on the same wiki is skipped.
_LATIN_LETTERS = {"hr": "čćđšž", "bs": "čćđšž", "sl": "čšž", "cs": "ěřůčšž", "sk": "äľĺŕôčšžťďň",
                  "pl": "ąęłśźżćńó"}
_FILE_SUFFIX = re.compile(r"\.(djvu|pdf|jpe?g|png|tiff?|gif|webp)$", re.IGNORECASE)


def wikis_for(codes: list[str] | None) -> dict[str, tuple[str, ...]]:
    """The wikis to visit for these codes, each with the codes it should fill (all codes when none are given)."""
    if not codes:
        return dict(WIKIS)
    unknown = sorted(set(codes) - set(CODES))
    if unknown:
        raise ValueError(f"unknown language codes {unknown}; known: {', '.join(CODES)}")
    chosen = {wiki: tuple(code for code in own if code in codes) for wiki, own in WIKIS.items()}
    return {wiki: own for wiki, own in chosen.items() if own}


def _count(text: str, letters: str) -> int:
    return sum(text.count(letter) for letter in letters)


def script_of(text: str) -> str | None:
    """Cyrl or Latn when one script holds three quarters of at least 100 letters, else None."""
    cyrillic, latin = len(_CYRILLIC.findall(text)), len(_LATIN.findall(text))
    if cyrillic + latin < 100:
        return None
    if cyrillic >= 0.75 * (cyrillic + latin):
        return "Cyrl"
    if latin >= 0.75 * (cyrillic + latin):
        return "Latn"
    return None


def label(wiki: str, text: str) -> tuple[str | None, str]:
    """(language code, "") for a page of `wiki`, or (None, the reason it is skipped)."""
    script, low = script_of(text), text.lower()
    old_cyrillic = _count(low, "ѣѳѵѫ") > 0
    final_yers = len(_FINAL_YER.findall(text))
    if wiki == "sr" and script == "Latn":
        return ("sr-Latn", "") if _count(low, "čćđšž") >= 3 else (None, "not-serbian")
    if wiki in ("ru", "uk", "be", "bg", "mk", "sr"):
        if script != "Cyrl":
            return None, "script"
        if _count(low, _CHURCH_SLAVONIC) >= 3:
            return None, "church-slavonic"
        if wiki == "ru":
            if _count(low, "їєґў") >= 3:
                return None, "not-russian"
            return ("ru-old", "") if old_cyrillic or final_yers >= 3 or low.count("і") >= 3 else ("ru", "")
        if wiki == "uk":
            if _count(low, "іїєґ") < 3:
                return None, "not-ukrainian"
            if old_cyrillic or _count(low, "ыэъё") >= 3:
                return None, "old-orthography"
            return "uk", ""
        if wiki == "be":
            if _count(low, "ўі") < 3 or _count(low, "щи") >= 3:
                return None, "not-belarusian"
            return (None, "old-orthography") if old_cyrillic else ("be", "")
        if wiki == "bg":
            if _count(low, "ыэёіїєґў") >= 3:
                return None, "not-bulgarian"
            return ("bg-old", "") if old_cyrillic or final_yers >= 3 else ("bg", "")
        if wiki == "mk":
            if _count(low, "ѓќѕјљњџ") < 3 or _count(low, "йщъыэюяё") >= 3:
                return None, "not-macedonian"
            return "mk", ""
        # Serbian in Cyrillic; Slavonic-Serbian (before Vuk's reform took hold) is skipped
        if old_cyrillic or final_yers >= 3 or _count(low, "йщъыэюяёі") >= 3:
            return None, "old-orthography"
        return ("sr", "") if _count(low, "ђћјљњџ") >= 2 else (None, "not-serbian")
    if wiki not in _LATIN_LETTERS:
        return None, "unknown-wiki"
    if script != "Latn":
        return None, "script"
    if "ſ" in low:
        return None, "old-orthography"
    if _count(low, _LATIN_LETTERS[wiki]) < 3:
        return None, f"not-{wiki}"
    if wiki == "cs" and low.count("w") > 0.004 * len(_LATIN.findall(low)):
        return None, "old-orthography"  # w for v: Czech before 1849
    if wiki == "sk" and _count(low, "ěřů") >= 2:
        return None, "not-slovak"
    return wiki, ""


def page_ref(title: str) -> tuple[str, int | None]:
    """(file name, page number) behind a Page: title; a single-image page has no number."""
    rest = title.split(":", 1)[1] if ":" in title else title
    match = re.match(r"^(.*)/(\d+)$", rest)
    return (match.group(1), int(match.group(2))) if match else (rest, None)


def work_key(title: str) -> str:
    """The file a page belongs to; for single-image pages, the file name without its trailing page numbers."""
    name, number = page_ref(title)
    if number is not None:
        return name
    return re.sub(r"([\s_\-.]*\d+)+(\.\w+)?$", "", name) or name


def series_key(title: str) -> str:
    """The first three words of the file name without digits: the volumes of one encyclopedia or journal share it."""
    name = _FILE_SUFFIX.sub("", work_key(title).lower())
    words = re.sub(r"[\d\W_]+", " ", name).split()
    return " ".join(words[:3]) or name


_BLOCKS = ("p", "div", "li", "ul", "ol", "dl", "dd", "dt", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table",
           "blockquote", "pre", "center", "hr", "section", "figure", "figcaption")
_DROP = ("sup.reference", ".mw-editsection", "style", "script", ".noprint", ".mw-cite-backlink", "link", "meta",
         ".mw-empty-elt", ".ws-noexport", "[style*='display:none']", "[style*='display: none']",
         "[class*='qualityheader']")  # ProofreadPage's "This page has been validated" line above every page

# Text that the rendered page shows but the scan does not, found in the first harvest (pilot). Each wiki prints its
# page's quality as a first line; the HTML rule above drops it, and these catch it in text harvested before that rule.
_STATUS_LINES = frozenset({
    "Эта страница была вычитана", "Эта страница выверена", "Ta strona została uwierzytelniona.",
    "Цю сторінку схвалено", "Stran je bila lektorirana", "Ова страница је лекторисана",
    "Táto stránka bola skontrolovaná", "Tato stránka byla zkontrolována", "Tato stránka byla ověřena",
    "Гэта старонка была вычытаная", "Старонка праверана", "Ova stranica je ispravljena", "Ova stranica je potvrđena",
    "Оваа страница е прегледана, но треба да биде потврдена.", "Страницата е проверена",
})
_MODERN_COPY = "Тот же текст в современной орфографии"  # ru: a second, modern-spelling copy of the page follows
# sk: a link back to the book's index page
_INDEX_LINK = re.compile(r"^(Naspäť na|Späť na|Zpět na|Back to) Index:", re.IGNORECASE)
_TYPO_NOTE = re.compile(r"^Опечатка, правильно:")  # ru {{опечатка}}: the correction, beside the printed typo
# The same note in text harvested before the HTML rule: the correction glued to the printed typo ("имеетимет").
_TYPO_IN_TEXT = re.compile(r"Опечатка, правильно: (\S+)")


def _edits(a: str, b: str) -> int:
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def _printed_form(match: re.Match) -> str:
    """Split the glued correction and printed typo where the two halves are most alike, and keep the printed one,
    which is what the scan shows. A single character is the correction alone: the print has nothing there."""
    glued = match.group(1)
    if len(glued) < 2:
        return ""

    def badness(k: int) -> tuple:
        head, tail = glued[:k], glued[k:]
        return _edits(head, tail) / max(len(head), len(tail)), head[0] != tail[0], abs(len(glued) - 2 * k)

    return glued[min(range(1, len(glued)), key=badness):]


# Pre-1918 spelling: letters the reform removed, or a hard sign ending a word.
_OLD_SPELLING = re.compile(r"[ѣіѳѵ]|[бвгджзклмнпрстфхцчшщ]ъ(?![а-яё])", re.IGNORECASE)


def clean_reference(text: str) -> str:
    """A rendered page's text without what the scan does not show: the quality line, ru's modern-spelling copy, an
    editor's typo correction, a link back to the book's index. Running it twice changes nothing.

    A page with several poems or chapters can have a modern-spelling copy after each. The last copy runs to the end
    of the page; an earlier one ends where pre-1918 spelling starts again. A title spelled the same both ways at the
    start of the next part is lost with the copy."""
    text = _TYPO_IN_TEXT.sub(_printed_form, text)
    lines = text.split("\n")
    copies = [i for i, line in enumerate(lines) if line.startswith(_MODERN_COPY)]
    kept, in_copy = [], False
    for i, line in enumerate(lines):
        if line.startswith(_MODERN_COPY):
            if i == copies[-1]:
                break
            in_copy = True
            continue
        if in_copy:
            if not _OLD_SPELLING.search(line):
                continue
            in_copy = False
        if line.strip() in _STATUS_LINES or _INDEX_LINK.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def html_to_text(html: str) -> str:
    """The text of a rendered page: footnote markers, edit links and hidden parts dropped, one line per line break or
    block, table cells joined by spaces, whitespace runs collapsed."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for selector in _DROP:
        for element in soup.select(selector):
            element.decompose()
    for node in soup.find_all(string=_TYPO_NOTE):  # keep the printed typo, drop the editor's correction
        node.replace_with("")
    for element in soup.find_all("br"):
        element.replace_with("\n")
    for element in soup.find_all(["td", "th"]):
        element.insert_after(" ")
    for element in soup.find_all(_BLOCKS):
        element.insert_before("\n")
        element.insert_after("\n")
    lines = (" ".join(line.split()) for line in soup.get_text().splitlines())
    return clean_reference("\n".join(line for line in lines if line))


def prepare_image(data: bytes, max_edge: int) -> tuple[bytes, tuple[int, int]]:
    """RGB JPEG with its longer side at most `max_edge` pixels."""
    from PIL import Image

    image = Image.open(io.BytesIO(data)).convert("RGB")
    scale = max_edge / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=90)
    return out.getvalue(), image.size


class WikiError(RuntimeError):
    pass


class Wiki:
    """A polite MediaWiki API client: one request at a time, retries on 429/5xx and maxlag, a pause after each call."""

    def __init__(self, domain: str, user_agent: str, pause: float = 0.25, session=None):
        import requests

        self.domain = domain
        self.api = f"https://{domain}/w/api.php"
        self.session = session or requests.Session()
        self.session.headers["User-Agent"] = user_agent
        self.pause = pause

    def _get(self, url: str, params: dict | None = None):
        import requests

        for attempt in range(7):
            try:
                response = self.session.get(url, params=params, timeout=90)
            except requests.RequestException:
                time.sleep(min(120, 2 ** attempt * 2))
                continue
            if response.status_code in (429, 500, 502, 503, 504):
                retry_after = response.headers.get("Retry-After", "")
                time.sleep(min(300, float(retry_after)) if retry_after.isdigit() else min(120, 2 ** attempt * 2))
                continue
            response.raise_for_status()
            time.sleep(self.pause)
            return response
        raise WikiError(f"gave up on {url}")

    def query(self, **params) -> dict:
        params = {"format": "json", "formatversion": "2", "maxlag": "5", **params}
        for attempt in range(6):
            data = self._get(self.api, params).json()
            error = data.get("error")
            if error and error.get("code") == "maxlag":
                time.sleep(5 * (attempt + 1))
                continue
            if error:
                raise WikiError(f"{self.domain}: {error.get('code')}: {error.get('info')}")
            return data
        raise WikiError(f"{self.domain}: the servers stayed lagged")

    def download(self, url: str) -> bytes:
        return self._get(url).content

    def proofread_info(self) -> tuple[int, dict[int, str]]:
        """The Page namespace id and the category of each quality level."""
        data = self.query(action="query", meta="proofreadinfo", prpiprop="namespaces|qualitylevels")["query"]
        levels = {int(level["id"]): level["category"] for level in data.get("proofreadqualitylevels", [])}
        page = data.get("proofreadnamespaces", {}).get("page", {}).get("id")
        if page is None:
            raise WikiError(f"{self.domain} has no Page namespace")
        return int(page), levels

    def random_qualities(self, namespace: int, count: int = 500) -> dict[str, int | None]:
        """Random pages of the namespace and the quality level of each (None for a page without one)."""
        data = self.query(action="query", generator="random", grnnamespace=namespace, grnlimit=min(count, 500),
                          grnfilterredir="nonredirects", prop="proofread")
        return {page["title"]: (page.get("proofread") or {}).get("quality")
                for page in data.get("query", {}).get("pages", [])}

    def category_titles(self, category: str, namespace: int, limit: int) -> list[str]:
        titles, more = [], {}
        while len(titles) < limit:
            data = self.query(action="query", list="categorymembers", cmtitle=f"Category:{category}",
                              cmnamespace=namespace, cmtype="page", cmlimit=500, **more)
            titles += [member["title"] for member in data["query"]["categorymembers"]]
            if "continue" not in data:
                break
            more = {"cmcontinue": data["continue"]["cmcontinue"]}
        return titles[:limit]

    def page_html(self, title: str) -> str:
        data = self.query(action="parse", page=title, prop="text", disablelimitreport=1, disableeditsection=1,
                          disabletoc=1)
        return data["parse"]["text"]

    def image_url(self, title: str, width: int) -> str:
        name, number = page_ref(title)
        params = {"action": "query", "prop": "imageinfo", "titles": f"File:{name}", "iiprop": "url|size",
                  "iiurlwidth": width}
        if number is not None:
            params["iiurlparam"] = f"page{number}-{width}px"
        pages = self.query(**params)["query"]["pages"]
        info = (pages[0].get("imageinfo") or [None])[0] if pages else None
        if not info:
            raise WikiError(f"no image for {title}")
        return info.get("thumburl") or info["url"]


def _gather(client, namespace: int, levels: dict[int, str], need: int, seen: set[str], max_rounds: int,
            stats: Counter, deadline: float) -> dict[int, list[str]]:
    """Validated and proofread titles not seen before: random draws first, the quality categories when draws run
    dry (a small wiki)."""
    pool: dict[int, list[str]] = {4: [], 3: []}
    dry = 0
    for _ in range(max_rounds):
        if time.time() > deadline:
            break
        drawn = {title: quality for title, quality in client.random_qualities(namespace).items() if title not in seen}
        stats["random_draws"] += 1
        if not drawn:
            dry += 1
            if dry >= 3:
                break
            continue
        dry = 0
        seen.update(drawn)
        for title, quality in drawn.items():
            if quality in pool:
                pool[quality].append(title)
        if len(pool[4]) + len(pool[3]) >= need:
            break
    if len(pool[4]) + len(pool[3]) < need:
        for level in (4, 3):
            if level in levels:
                listed = [title for title in client.category_titles(levels[level], namespace, limit=4 * need)
                          if title not in seen]
                seen.update(listed)
                pool[level] += listed
                stats[f"category_titles_{level}"] += len(listed)
    return pool


def diverse_order(titles: list[str], rng: random.Random) -> list[str]:
    """One title per series in turn, and within a series one per file in turn, so early picks spread widely."""
    by_series: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for title in titles:
        by_series[series_key(title)][work_key(title)].append(title)
    queues = []
    for works in by_series.values():
        files = [pages for pages in works.values()]
        rng.shuffle(files)
        for pages in files:
            rng.shuffle(pages)
        queue = []
        while any(files):
            queue += [pages.pop() for pages in files if pages]
        queues.append(queue)
    rng.shuffle(queues)
    order: list[str] = []
    depth = 0
    while True:
        layer = [queue[depth] for queue in queues if len(queue) > depth]
        if not layer:
            return order
        order += layer
        depth += 1


def series_of_run(items_dir: Path, wiki: str) -> frozenset[str]:
    """The series of every page another run took from this wiki: the books a new harvest must leave alone, so that
    run's pages can serve as a test set."""
    return frozenset(series_key(item["title"]) for item in read_all(items_dir, wiki))


def harvest(wiki: str, codes: tuple[str, ...], per_code: int, out_dir: Path, *, client=None, user_agent: str = "",
            seed: int = 0, max_rounds: int = 150, min_chars: int = 300, max_chars: int = 5000,
            thumb_width: int = 1920, max_edge: int = 2048, max_table_cells: int = 30, hours: float = 2.0,
            exclude_series: frozenset[str] = frozenset(), commit=lambda: None, log=print) -> dict:
    """Fill up to `per_code` pages per code from one wiki into out_dir/items/<wiki>.<token>.jsonl and
    out_dir/images/<id>.jpg. A page's id is its code and a hash of its title, so the same page always gets the same
    id; `rank` is the order it was taken in, validated and most varied pages first.

    Resumes: pages already harvested count toward the quotas and are not taken again. Caps per file and per series
    widen in three passes (2 and 10% of the quota, 6 and 25%, then none), so a small wiki still fills its quota from
    the few books it has; the report shows how many files and series each language drew on. Stops after `hours`.

    A page whose series is in `exclude_series` (series_of_run: another run's books) is never fetched."""
    from ocr_eval.metrics import normalize

    client = client or Wiki(f"{wiki}.wikisource.org", user_agent)
    rng = random.Random(f"{seed}-{wiki}")
    deadline = time.time() + hours * 3600
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    existing = list({item["id"]: item for item in read_all(out_dir / "items", wiki)}.values())
    items_path = new_file(out_dir / "items", wiki)
    have = Counter(item["lang"] for item in existing)
    per_work = Counter((item["lang"], item["work"]) for item in existing)
    per_series = Counter((item["lang"], series_key(item["title"])) for item in existing)
    used = {item["title"] for item in existing}
    seen = set(used)
    fetched: dict[str, tuple[str, str, int]] = {}  # title -> (text, code, chars) of pages that passed every check
    stats: Counter = Counter()
    started = time.time()
    passes = ((2, max(5, per_code // 10)), (6, max(10, per_code // 4)), (None, None))

    def open_codes() -> list[str]:
        return [code for code in codes if have[code] < per_code]

    def room(code: str, work: str, series: str, caps: tuple[int | None, int | None]) -> bool:
        work_cap, series_cap = caps
        return (have[code] < per_code and (work_cap is None or per_work[(code, work)] < work_cap)
                and (series_cap is None or per_series[(code, series)] < series_cap))

    def examine(title: str) -> tuple[str, str, int] | None:
        """Fetch and check a page once; None (and the title marked used) when it can never be taken."""
        if title in fetched:
            return fetched[title]
        html = client.page_html(title)
        if html.count("<td") > max_table_cells:
            reason = "table"
        else:
            text = html_to_text(html)
            size = len(normalize(text))
            code, reason = label(wiki, text)
            if not min_chars <= size <= max_chars:
                reason = "short" if size < min_chars else "long"
            elif code is not None and code not in codes:
                reason = f"other-code-{code}"
            elif code is not None:
                fetched[title] = (text, code, size)
                return fetched[title]
        used.add(title)
        stats[f"skip:{reason}"] += 1
        return None

    handle = None
    try:
        if open_codes():
            namespace, levels = client.proofread_info()
        for _ in range(3):  # more draws when the first candidates run out (a large wiki whose pages miss the checks)
            if not open_codes() or time.time() > deadline:
                break
            need = 6 * sum(per_code - have[code] for code in open_codes())
            pool = _gather(client, namespace, levels, need, seen, max_rounds, stats, deadline)
            stats["candidates_validated"] += len(pool[4])
            stats["candidates_proofread"] += len(pool[3])
            quality = {title: level for level in pool for title in pool[level]}
            order = diverse_order(pool[4], rng) + diverse_order(pool[3], rng)
            if not order:
                break
            for caps in passes:
                for title in order:
                    if not open_codes() or time.time() > deadline:
                        break
                    if title in used:
                        continue
                    work, series = work_key(title), series_key(title)
                    if series in exclude_series:
                        used.add(title)
                        stats["skip:held-out-book"] += 1
                        continue
                    if not any(room(code, work, series, caps) for code in open_codes()):
                        continue
                    try:
                        page = examine(title)
                        if page is None:
                            continue
                        text, code, size = page
                        if not room(code, work, series, caps):
                            stats["held:caps-or-full"] += 1
                            continue  # may fit a later pass with wider caps
                        image_url = client.image_url(title, thumb_width)
                        jpeg, (width, height) = prepare_image(client.download(image_url), max_edge)
                    except Exception as error:  # noqa: BLE001 - one bad page must not stop the night
                        used.add(title)
                        stats[f"error:{type(error).__name__}"] += 1
                        log(f"[{wiki}] {title}: {type(error).__name__}: {str(error)[:160]}")
                        continue
                    item_id = f"{code}-{hashlib.sha1(title.encode('utf-8')).hexdigest()[:10]}"
                    (images_dir / f"{item_id}.jpg").write_bytes(jpeg)
                    handle = handle or items_path.open("a", encoding="utf-8")
                    item = {"id": item_id, "lang": code, "rank": have[code], "wiki": f"{wiki}.wikisource.org",
                            "title": title, "work": work, "series": series, "quality": quality.get(title), "text": text,
                            "image": f"images/{item_id}.jpg", "width": width, "height": height, "chars": size,
                            "url": f"https://{wiki}.wikisource.org/wiki/{title.replace(' ', '_')}",
                            "image_url": image_url}
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                    handle.flush()
                    used.add(title)
                    have[code] += 1
                    per_work[(code, work)] += 1
                    per_series[(code, series)] += 1
                    stats["kept"] += 1
                    if stats["kept"] % 20 == 0:
                        commit()
                        log(f"[{wiki}] {dict(have)} after {time.time() - started:.0f}s")
    finally:
        if handle:
            handle.close()

    summary = {"wiki": wiki, "pages": {code: have[code] for code in codes}, "target": per_code,
               "files": {code: len({work for (lang, work) in per_work if lang == code}) for code in codes},
               "series": {code: len({name for (lang, name) in per_series if lang == code}) for code in codes},
               "minutes": round((time.time() - started) / 60, 1), "stats": dict(sorted(stats.items()))}
    (out_dir / "harvest").mkdir(parents=True, exist_ok=True)
    (out_dir / "harvest" / f"{wiki}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                                      encoding="utf-8")
    commit()
    log(f"[{wiki}] done: {summary['pages']} in {summary['minutes']} min")
    return summary
