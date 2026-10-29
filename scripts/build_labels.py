"""Build DAB targets and tissue masks for every HER2match tile pair.

Run from the repo root:

    uv run python -m scripts.build_labels

Writes one npz per slide to data/her2match/labels/. Each file holds, for the
slide's n tiles in filename order:

    dab      float32 (n, 14, 14)  mean DAB optical density per square, from the IHC tile
    hema     float32 (n, 14, 14)  mean hematoxylin optical density per square, from the H&E tile
    tissue   bool    (n, 14, 14)  True where the square is tissue
    keep     bool    (n,)         True where the tile has at least 40 tissue squares
    name     str     (n,)         tile filename
    x, y     int     (n,)         tile position from the filename
    split    str                  train, val or test
"""

import argparse
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from her2patch.labels import dab_map, hema_map, keep_tile, tissue_mask

TILE_NAME = re.compile(r"wsi(\d+)_id\d+_x(\d+)_y(\d+)\.jpg$")
SPLITS = ("train", "val", "test")


def read_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"))


def label_pair(paths):
    he_path, ihc_path = paths
    he = read_rgb(he_path)
    return dab_map(read_rgb(ihc_path)), hema_map(he), tissue_mask(he)


def tiles_by_slide(tiles_dir):
    """Map slide number to (split, sorted tile names), checking every pair exists."""
    slides = {}
    for split in SPLITS:
        names = sorted(p.name for p in (tiles_dir / "HE" / split).glob("*.jpg"))
        for name in names:
            match = TILE_NAME.match(name)
            if not match:
                raise ValueError(f"unexpected tile name {name}")
            if not (tiles_dir / "IHC" / split / name).exists():
                raise FileNotFoundError(f"no IHC tile for {split}/{name}")
            slide = int(match.group(1))
            if slides.setdefault(slide, (split, []))[0] != split:
                raise ValueError(f"slide {slide} is in more than one split")
            slides[slide][1].append(name)
    return slides


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tiles", type=Path, default=Path("data/her2match/tiles"))
    parser.add_argument("--out", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    slides = tiles_by_slide(args.tiles)
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        "slide  split  tiles  kept  dropped  tissue squares per kept tile"
        "  mean DAB on tissue  mean hematoxylin on tissue"
    )
    total = kept = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for slide in sorted(slides):
            split, names = slides[slide]
            pairs = [(args.tiles / "HE" / split / n, args.tiles / "IHC" / split / n) for n in names]
            dab, hema, tissue = map(np.stack, zip(*pool.map(label_pair, pairs, chunksize=16)))
            keep = np.array([keep_tile(mask) for mask in tissue])
            positions = np.array([TILE_NAME.match(n).groups()[1:] for n in names], dtype=np.int64)
            np.savez_compressed(
                args.out / f"wsi{slide:03d}.npz",
                dab=dab,
                hema=hema,
                tissue=tissue,
                keep=keep,
                name=np.array(names),
                x=positions[:, 0],
                y=positions[:, 1],
                split=np.array(split),
            )
            total += len(names)
            kept += int(keep.sum())
            print(
                f"wsi{slide:03d}  {split:5}  {len(names):5d}  {keep.sum():4d}  {(~keep).sum():7d}"
                f"  {tissue[keep].sum(axis=(1, 2)).mean():28.1f}  {dab[keep][tissue[keep]].mean():18.4f}"
                f"  {hema[keep][tissue[keep]].mean():26.4f}",
                flush=True,
            )
    print(f"total  {total} tiles, {kept} kept, {total - kept} dropped")


if __name__ == "__main__":
    main()
