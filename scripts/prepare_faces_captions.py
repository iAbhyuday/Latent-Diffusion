"""Prepare captions and a train/val split for MM-CelebA-HQ text-to-image runs.

Caption sources (pass one):
- ``--txt-dir``: MM-CelebA-HQ's own captions, one ``<id>.txt`` per image with
  10 sentences, one per line (Kaggle dataset ``kashyapkvh/mm-celeba-hq-dataset``,
  folder ``MM-CELEBA-HQ/text/celeba-caption``). Preferred.
- ``--csv``: the CelebA-HQ captions CSV from ``m7mdelganainy/celeba-hq-captions``
  (columns ``image,caption``; one attribute-list caption per image; names
  zero-padded, ``00009.jpg`` = image ``9``).

Output, in ``--out-dir``:
- ``captions.json``: ``{"9": ["The man has brown hair.", ...], ...}``, keyed by
  image name as ``ImageFolder`` / the encode task see it; read by
  ``latent_diffusion.data.CaptionedLatents``.
- ``train.txt`` / ``val.txt``: image names, one per line, for
  ``ImageFolder(names_file=...)``. Ids ``>= --val-start`` are validation.

    python scripts/prepare_faces_captions.py --txt-dir MM-CELEBA-HQ/text/celeba-caption --out-dir data/faces
"""
import argparse
import csv
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor


def _name(stem: str) -> str:
    return str(int(stem)) if stem.isdigit() else stem   # 00009 -> 9


def clean_caption(text: str) -> str:
    """CSV attribute lists: lower-case, one space after each comma, no trailing full stop."""
    parts = [p.strip().lower() for p in text.strip().rstrip(".").split(",")]
    return ", ".join(p for p in parts if p)


def _read_lines(path: str):
    with open(path, encoding="utf-8") as f:
        lines = [" ".join(line.split()) for line in f]
    return path, [line for line in lines if line]


def read_txt_dir(txt_dir: str, workers: int = 32) -> dict:
    """Read every ``<id>.txt``. Threads, because on network-mounted storage
    (Kaggle datasets) each small file costs a round trip, not CPU time."""
    paths = glob.glob(os.path.join(txt_dir, "*.txt"))
    captions = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for path, lines in pool.map(_read_lines, paths):
            if lines:
                captions[_name(os.path.splitext(os.path.basename(path))[0])] = lines
    return captions


def read_csv(csv_path: str) -> dict:
    captions = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            caption = clean_caption(row["caption"])
            if caption:
                stem = os.path.splitext(os.path.basename(row["image"]))[0]
                captions.setdefault(_name(stem), []).append(caption)
    return captions


def write_outputs(captions: dict, out_dir: str, val_start: int = 29000) -> dict:
    if not captions:
        raise ValueError("no captions found")

    def order(name):
        return (0, int(name)) if name.isdigit() else (1, name)

    names = sorted(captions, key=order)
    train = [n for n in names if not (n.isdigit() and int(n) >= val_start)]
    val = [n for n in names if n.isdigit() and int(n) >= val_start]

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "captions.json"), "w", encoding="utf-8") as f:
        json.dump({n: captions[n] for n in names}, f, indent=0)
    for split, items in (("train", train), ("val", val)):
        with open(os.path.join(out_dir, f"{split}.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(items) + "\n")
    per_image = [len(captions[n]) for n in names]
    return {"images": len(names), "train": len(train), "val": len(val),
            "captions_per_image": [min(per_image), max(per_image)]}


def convert(out_dir: str, txt_dir: str = None, csv_path: str = None, val_start: int = 29000) -> dict:
    if (txt_dir is None) == (csv_path is None):
        raise ValueError("give exactly one of txt_dir / csv_path")
    captions = read_txt_dir(txt_dir) if txt_dir else read_csv(csv_path)
    return write_outputs(captions, out_dir, val_start)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--txt-dir", help="MM-CELEBA-HQ/text/celeba-caption (one <id>.txt per image)")
    source.add_argument("--csv", help="celeba-hq-captions.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-start", type=int, default=29000, help="first validation id (default 29000)")
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.out_dir, txt_dir=args.txt_dir, csv_path=args.csv, val_start=args.val_start)))


if __name__ == "__main__":
    main()
