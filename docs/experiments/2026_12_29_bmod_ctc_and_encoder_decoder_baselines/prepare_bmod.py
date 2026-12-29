"""B-MOD PAGE XML -> PAGE XML that `pero-training prepare page-xml` accepts, with the official line split.

    python prepare_bmod.py LISTS PAGE_XML OUTPUT

LISTS holds the official line lists ({train,valid,test}.{easy,medium,hard}); OUTPUT gets train/, valid/ and
difficulty.tsv. Adds the missing line IDs, reorders the polygon corners (stored as TL, BL, TR, BR) and keeps
only listed lines. Reports listed lines missing from the PAGE XML, and texts of at least 35 characters that
are listed for both training and validation (the authors split the data by source page).
"""

import argparse
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

SPLITS = ("train", "valid", "test")
PAGE = (
    '<?xml version="1.0" encoding="UTF-8"?>\n<PcGts><Page imageFilename="{}.jpg_rec.jpg"><TextRegion id="r0">'
)


def read_lists(lists: Path) -> tuple[dict[str, set[str]], dict[str, list[tuple[str, str]]]]:
    """Per photo: its splits, and the (text, difficulty) of its listed lines."""
    splits, texts = defaultdict(set), defaultdict(list)
    for split in SPLITS:
        for difficulty in ("easy", "medium", "hard"):
            for line in (lists / f"{split}.{difficulty}").open(encoding="utf-8"):
                name, _, text = line.rstrip("\n").partition(" ")
                photo = name.split(".")[0]
                splits[photo].add(split)
                texts[photo].append((text.strip(), difficulty))
    return splits, texts


def convert(job: tuple[Path, str, list[tuple[str, str]], Path]) -> list[str]:
    """Writes one page; returns its rows of difficulty.tsv."""
    source, split, listed, output = job
    photo = source.name.split(".")[0]
    wanted = defaultdict(list)
    for text, difficulty in listed:
        wanted[text].append(difficulty)
    lines, rows = [], []
    for index, line in enumerate(ET.parse(source).getroot().iter("TextLine")):
        text = line.findtext("TextEquiv/Unicode") or ""
        if not wanted[text.strip()]:
            continue
        rows.append(f"{photo}/l{index:04d}\t{split}\t{wanted[text.strip()].pop(0)}\n")
        top_left, bottom_left, top_right, bottom_right = line.find("Coords").get("points").split()
        baseline = quoteattr(line.find("Baseline").get("points"))
        lines.append(
            f'<TextLine id="l{index:04d}">'
            f'<Coords points="{top_left} {top_right} {bottom_right} {bottom_left}"/>'
            f"<Baseline points={baseline}/>"
            f"<TextEquiv><Unicode>{escape(text)}</Unicode></TextEquiv></TextLine>"
        )
    page = PAGE.format(photo) + "\n".join(lines) + "</TextRegion></Page></PcGts>\n"
    (output / split / f"{photo}.xml").write_text(page, encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name in ("lists", "page_xml", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    splits, texts = read_lists(args.lists)
    assert all(len(found) == 1 for found in splits.values()), "a photo is in several splits"
    for split in ("train", "valid"):
        (args.output / split).mkdir(parents=True, exist_ok=True)
    jobs, listed, long_texts = [], Counter(), {"train": set(), "valid": set()}
    for photo in sorted(splits):
        split = next(iter(splits[photo]))
        if split == "test":
            continue
        jobs.append((args.page_xml / f"{photo}.jpg_rec.xml", split, texts[photo], args.output))
        listed.update((split, difficulty) for _, difficulty in texts[photo])
        long_texts[split].update(text for text, _ in texts[photo] if len(text) >= 35)
    kept = Counter()
    with Pool(8) as pool, (args.output / "difficulty.tsv").open("w", encoding="utf-8") as table:
        for rows in pool.imap(convert, jobs, 64):
            table.writelines(rows)
            kept.update(tuple(row.rstrip("\n").split("\t")[1:]) for row in rows)
    for key, count in listed.items():
        print(*key, f"{count} listed, {kept[key]} written, {count - kept[key]} missing from the PAGE XML")
    print("long texts in both splits:", long_texts["train"] & long_texts["valid"])


if __name__ == "__main__":
    main()
