"""Prepare captions and a train/val split for MM-CelebA-HQ text-to-image runs.

Input: the CelebA-HQ captions CSV from the Kaggle dataset
``m7mdelganainy/celeba-hq-captions`` (columns ``image,caption``; one caption
per image, written as comma-separated attributes, e.g.
``00009.jpg,"male,light beard,brown hair,..."``). Its file names are
zero-padded (``00009.jpg``) while the MM-CelebA-HQ images are ``9.jpg``; the
ids are the same CelebA-HQ index.

Output, in ``--out-dir``:
- ``captions.json``: ``{"9": ["male, light beard, brown hair, ..."], ...}``,
  keyed by image name as ``ImageFolder`` / the encode task see it; read by
  ``latent_diffusion.data.CaptionedLatents``.
- ``train.txt`` / ``val.txt``: image names, one per line, for
  ``ImageFolder(names_file=...)``. Ids ``>= --val-start`` are validation.

    python scripts/prepare_faces_captions.py --csv celeba-hq-captions.csv --out-dir data/faces
"""
import argparse
import csv
import json
import os


def clean_caption(text: str) -> str:
    """Lower-case, one space after each comma, no trailing full stop."""
    parts = [p.strip().lower() for p in text.strip().rstrip(".").split(",")]
    return ", ".join(p for p in parts if p)


def convert(csv_path: str, out_dir: str, val_start: int = 29000) -> dict:
    captions = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            stem = os.path.splitext(os.path.basename(row["image"]))[0]
            name = str(int(stem)) if stem.isdigit() else stem   # 00009 -> 9
            caption = clean_caption(row["caption"])
            if caption:
                captions.setdefault(name, []).append(caption)
    if not captions:
        raise ValueError(f"no captions read from {csv_path!r}")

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
    return {"images": len(names), "train": len(train), "val": len(val)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="celeba-hq-captions.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--val-start", type=int, default=29000, help="first validation id (default 29000)")
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.csv, args.out_dir, args.val_start)))


if __name__ == "__main__":
    main()
