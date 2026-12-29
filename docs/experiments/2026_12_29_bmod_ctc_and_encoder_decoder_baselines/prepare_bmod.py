"""B-MOD PAGE XML -> PAGE XML that `pero-training prepare page-xml` accepts, with the official line split.

    python prepare_bmod.py LISTS PAGE_XML OUTPUT

LISTS holds the official line lists ({train,valid,test}.{easy,medium,hard}); OUTPUT gets train/, valid/ and
difficulty.tsv. Adds the missing line IDs, reorders the polygon corners (stored as TL, BL, TR, BR) and keeps
only listed lines. Also checks that no source page is in several splits: photos sharing at least three lines
of 35 or more characters are taken as photos of the same page.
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


def convert(job: tuple[Path, str, list[tuple[str, str]], Path]) -> tuple[str, list[str], list[str]]:
    """Writes one page; returns the photo, its rows of difficulty.tsv and its long texts."""
    source, split, listed, output = job
    photo = source.name.split(".")[0]
    wanted = defaultdict(list)
    for text, difficulty in listed:
        wanted[text].append(difficulty)
    lines, rows, long_texts = [], [], []
    for index, line in enumerate(ET.parse(source).getroot().iter("TextLine")):
        text = line.findtext("TextEquiv/Unicode") or ""
        if len(text) >= 35:
            long_texts.append(text.strip())
        if split == "test" or not wanted[text.strip()]:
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
    if split != "test":
        page = PAGE.format(photo) + "\n".join(lines) + "</TextRegion></Page></PcGts>\n"
        (output / split / f"{photo}.xml").write_text(page, encoding="utf-8")
    return photo, rows, long_texts


def pages_in_several_splits(long_texts: dict[str, list[str]], splits: dict[str, set[str]]) -> tuple[int, int]:
    """(number of source pages, number of them with photos in more than one split)."""
    photos_of = defaultdict(set)
    for photo, texts in long_texts.items():
        for text in texts:
            photos_of[text].add(photo)
    shared = Counter()
    for photos in photos_of.values():
        first, *others = sorted(photos)
        shared.update((first, other) for other in others)
    parent = {photo: photo for photo in long_texts}

    def root(photo: str) -> str:
        while parent[photo] != photo:
            photo = parent[photo]
        return photo

    for (a, b), count in shared.items():
        if count >= 3:
            parent[root(a)] = root(b)
    pages = defaultdict(set)
    for photo in long_texts:
        pages[root(photo)] |= splits[photo]
    return len(pages), sum(len(found) > 1 for found in pages.values())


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
    jobs = [
        (path, next(iter(splits[photo])), texts[photo], args.output)
        for photo in sorted(splits)
        if (path := args.page_xml / f"{photo}.jpg_rec.xml").exists()
    ]
    counts, long_texts = Counter(), {}
    with Pool(8) as pool, (args.output / "difficulty.tsv").open("w", encoding="utf-8") as table:
        for photo, rows, long in pool.imap(convert, jobs, 64):
            table.writelines(rows)
            counts.update(row.rstrip("\n").split("\t", 1)[1].replace("\t", " ") for row in rows)
            long_texts[photo] = long
    print("lines", dict(sorted(counts.items())))
    print("source pages, and those in several splits:", *pages_in_several_splits(long_texts, splits))


if __name__ == "__main__":
    main()
