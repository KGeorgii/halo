#!/usr/bin/env python
"""Build the smoke-test data: short Russian text blocks (modern and pre-1918 spelling) rendered as page crops, with
exact transcriptions. Ukrainian and Belarusian sentences stay available through --langs.

It is only for checking that training and scoring run end to end, not for training a useful model. The sentences
were written for this file (no third-party text), and train and eval draw on disjoint sentences.

Writes, under --out_dir:
  train.jsonl  Halo SFT rows: `prompt` (the conversation as a JSON string, image inline) and `reasoning_effort`
  eval.jsonl   scoring items: `id`, `lang`, `text` (ground truth) and `image` (a data URI)

    python tools/make_smoke_data.py --out_dir data/smoke            # ru and ru-old
    python tools/make_smoke_data.py --langs ru,ru-old,uk,be ...     # all four
"""

import argparse
import base64
import io
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ocr_eval.prompting import REASONING_EFFORT, chat_messages  # noqa: E402

SENTENCES = {
    "ru": [
        "Редакция журнала получила рукопись перевода в конце осени.",
        "Тираж первого номера разошёлся за несколько дней.",
        "В библиотеке сохранились подшивки за все довоенные годы.",
        "Переводчик просил оставить в тексте авторскую пунктуацию.",
        "Обзор новых книг был напечатан мелким шрифтом на последней странице.",
        "Письмо из издательства пришло только через месяц.",
        "На полях корректуры остались карандашные пометки редактора.",
        "Статья вызвала оживлённый спор среди читателей.",
        "Каталог выставки был отпечатан в двух цветах.",
        "Сноски к роману занимали почти треть журнальной полосы.",
        "Цензор вычеркнул из предисловия два абзаца.",
        "Объявление о подписке повторялось в каждом выпуске.",
    ],
    "ru-old": [
        "Редакція журнала получила рукопись перевода въ концѣ осени.",
        "Первый нумеръ вышелъ въ свѣтъ въ началѣ года.",
        "Въ библіотекѣ сохранились подшивки за всѣ прошлые годы.",
        "Переводчикъ просилъ сохранить авторскую пунктуацію.",
        "Обозрѣніе новыхъ книгъ напечатано мелкимъ шрифтомъ.",
        "Письмо изъ издательства пришло только черезъ мѣсяцъ.",
        "На поляхъ корректуры остались карандашныя помѣтки редактора.",
        "Статья вызвала оживленный споръ среди читателей.",
        "Ѳеодоръ Ивановичъ принесъ въ редакцію новую повѣсть.",
        "Въ сѵнодальной типографіи печатали и свѣтскія изданія.",
        "Цензоръ вычеркнулъ изъ предисловія два абзаца.",
        "Объявленіе о подпискѣ повторялось въ каждомъ выпускѣ.",
    ],
    "uk": [
        "Редакція журналу отримала рукопис перекладу наприкінці осені.",
        "Перший номер вийшов друком на початку року.",
        "У бібліотеці збереглися підшивки за всі довоєнні роки.",
        "Перекладач просив зберегти авторську пунктуацію.",
        "Огляд нових книжок надрукували дрібним шрифтом на останній сторінці.",
        "Лист із видавництва прийшов лише через місяць.",
        "На берегах коректури лишилися олівцеві позначки редактора.",
        "Стаття викликала жваву суперечку серед читачів.",
        "Ґанок старої друкарні фарбували щоосені.",
        "Її переклад з’явився в журналі під псевдонімом.",
        "Цензор викреслив із передмови два абзаци.",
        "Оголошення про передплату повторювалося в кожному випуску.",
        "Ґудзик із мідного дроту знайшли між сторінками рукопису.",
        "Є кілька варіантів цього вірша, і жоден не збігається з першодруком.",
    ],
    "be": [
        "Рэдакцыя часопіса атрымала рукапіс перакладу ўвосень.",
        "Першы нумар выйшаў з друку ў пачатку года.",
        "У бібліятэцы захаваліся падшыўкі за ўсе даваенныя гады.",
        "Перакладчык прасіў захаваць аўтарскую пунктуацыю.",
        "Ліст з выдавецтва прыйшоў толькі праз месяц.",
        "Артыкул выклікаў жывую спрэчку сярод чытачоў.",
    ],
}

FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerifCondensed.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/Library/Fonts/Times New Roman.ttf",
    "C:/Windows/Fonts/times.ttf",
]


def font_covers(path: str, text: str) -> bool:
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return True  # no way to check here; DejaVu, first in the list, covers every letter above
    cmap = TTFont(path, lazy=True).getBestCmap()
    return all(ord(ch) in cmap for ch in set(text) if not ch.isspace())


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and draw.textlength(candidate, font=font) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def render_block(text: str, fonts: list[str], rng: random.Random) -> tuple[Image.Image, str]:
    """A page crop holding `text`, and the transcription of what was drawn, line by line."""
    usable = [path for path in fonts if font_covers(path, text)]
    if not usable:
        raise RuntimeError(f"No font covers every letter of: {text}")
    font = ImageFont.truetype(rng.choice(usable), rng.randint(24, 34))
    width = rng.randint(760, 1000)
    scratch = ImageDraw.Draw(Image.new("L", (10, 10)))
    lines = wrap(scratch, text, font, width - 2 * 36)
    line_height = int(font.size * rng.uniform(1.3, 1.5))
    height = 2 * 30 + line_height * len(lines)

    paper = tuple(rng.randint(225, 250) - shade for shade in (0, 4, 14))
    ink = rng.randint(20, 60)
    page = Image.new("RGB", (width, height), paper)
    draw = ImageDraw.Draw(page)
    for row, line in enumerate(lines):
        draw.text((36 + rng.randint(-2, 2), 30 + row * line_height), line, font=font, fill=(ink, ink, ink))

    page = page.rotate(rng.uniform(-0.7, 0.7), resample=Image.BICUBIC, expand=True, fillcolor=paper)
    page = page.filter(ImageFilter.GaussianBlur(rng.uniform(0.0, 0.9)))
    speckles = ImageDraw.Draw(page)
    for _ in range(rng.randint(50, 250)):
        x, y = rng.randrange(page.width), rng.randrange(page.height)
        tone = rng.randint(90, 190)
        speckles.point((x, y), fill=(tone, tone, tone))
    return page, "\n".join(lines)


def data_uri(image: Image.Image, quality: int) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def split_pools(seed: int, langs: list[str]) -> tuple[dict, dict]:
    rng = random.Random(seed)
    train, held_out = {}, {}
    for lang in langs:
        sentences = SENTENCES[lang]
        shuffled = sentences[:]
        rng.shuffle(shuffled)
        cut = max(2, len(shuffled) // 3)
        held_out[lang], train[lang] = shuffled[:cut], shuffled[cut:]
    return train, held_out


def make_rows(pools: dict, count: int, rng: random.Random, fonts: list[str]) -> list[dict]:
    languages = sorted(pools)
    rows = []
    for index in range(count):
        lang = languages[index % len(languages)]
        sentences = rng.sample(pools[lang], k=min(len(pools[lang]), rng.randint(2, 3)))
        image, text = render_block(" ".join(sentences), fonts, rng)
        uri = data_uri(image, rng.randint(70, 92))
        rows.append({"id": f"smoke-{lang}-{index:03d}", "lang": lang, "text": text, "image": uri})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out_dir", default="data/smoke")
    parser.add_argument("--train_rows", type=int, default=32)
    parser.add_argument("--eval_rows", type=int, default=16)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--langs", default="ru,ru-old",
                        help="Comma-separated: ru, ru-old, uk, be (the project starts with Russian)")
    parser.add_argument("--font", action="append", help="Font file to render with (repeatable); default: system fonts")
    parser.add_argument("--preview", type=int, default=0, help="Also save this many eval images as JPEG files")
    args = parser.parse_args()

    fonts = [path for path in (args.font or FONT_CANDIDATES) if Path(path).is_file()]
    if not fonts:
        raise SystemExit("No font found. Pass one with --font /path/to/a/Cyrillic/serif.ttf")
    langs = [lang.strip() for lang in args.langs.split(",") if lang.strip()]
    unknown = sorted(set(langs) - set(SENTENCES))
    if unknown:
        raise SystemExit(f"Unknown language(s) {unknown}; choose from {sorted(SENTENCES)}")
    train_pool, eval_pool = split_pools(args.seed, langs)
    rng = random.Random(args.seed)
    train = make_rows(train_pool, args.train_rows, rng, fonts)
    held_out = make_rows(eval_pool, args.eval_rows, rng, fonts)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "train.jsonl", "w", encoding="utf-8") as handle:
        for row in train:
            conversation = chat_messages({"type": "image", "image": row["image"]}, answer=row["text"])
            record = {"id": row["id"], "lang": row["lang"], "reasoning_effort": REASONING_EFFORT,
                      "prompt": json.dumps(conversation, ensure_ascii=False)}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with open(out / "eval.jsonl", "w", encoding="utf-8") as handle:
        for row in held_out:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    for row in held_out[: args.preview]:
        payload = row["image"].split(",", 1)[1]
        (out / f"{row['id']}.jpg").write_bytes(base64.b64decode(payload))
    print(f"Wrote {len(train)} training rows and {len(held_out)} eval items to {out} (fonts: {len(fonts)})")


if __name__ == "__main__":
    main()
