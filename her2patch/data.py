"""PyTorch data loading: H&E tiles paired with their DAB and tissue maps.

Each item is the central 896 px of a 1024 px H&E tile, reduced by 2 to 448 px
at 0.5 microns per pixel (the 224 px arm would reduce by 4, to 1.0 micron per
pixel), with the tile's 14 by 14 DAB map and tissue mask from build_labels.
Only kept tiles are used, since load_cases drops the rest.

Cases are weighted equally in training (docs/project-brief.md, "Splits"). How
is still open, so make_loader takes a switch, case_balance:

    "sample"  each draw picks a case uniformly, then a tile within it; every
              tile's loss weight is 1
    "loss"    tiles are shuffled as usual, and each tile carries a loss weight
              of n / (k * n_case), so every case adds up to the same total and
              the mean weight over the split is 1
    None      no balancing and no shuffling, for evaluation; weights are 1

Training code multiplies each tile's loss by its "weight" and averages.
"""

from collections import Counter

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from her2patch.labels import CROP_PX, TILE_PX

CASE_BALANCE = ("sample", "loss", None)


def read_he(path, reduce=2):
    """Central 896 px of an H&E tile, reduced by averaging blocks of reduce by reduce pixels."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (TILE_PX, TILE_PX):
            raise ValueError(f"expected a {TILE_PX} px tile, got {im.size} for {path}")
        margin = (TILE_PX - CROP_PX) // 2
        im = im.crop((margin, margin, margin + CROP_PX, margin + CROP_PX))
        return np.asarray(im.reduce(reduce))


def dihedral(array, k, flip):
    """Rotate the first two axes by k quarter turns, after a left-right flip if flip."""
    if flip:
        array = np.flip(array, axis=1)
    return np.rot90(array, k, axes=(0, 1))


def tile_weights(slides):
    """Loss weight per tile, n / (k * n_case): each case sums to n / k, and the mean is 1."""
    counts = Counter(slides)
    return np.array([len(slides) / (len(counts) * counts[s]) for s in slides], dtype=np.float32)


class TileDataset(Dataset):
    """Kept tiles of one split's cases.

    Items are dicts: image float32 (3, s, s) in [0, 1], dab float32 (14, 14),
    tissue bool (14, 14), slide int and weight float32. With augment, one of
    the eight flips and quarter turns is applied to the image and both maps
    together.
    """

    def __init__(self, cases, tiles_dir, split, augment=False, reduce=2, weights=None):
        if any(c.split != split for c in cases):
            raise ValueError(f"every case must be in the {split} split")
        self.paths = [f"{tiles_dir}/HE/{split}/{name}" for c in cases for name in c.name]
        self.dab = np.concatenate([c.dab for c in cases])
        self.tissue = np.concatenate([c.tissue for c in cases])
        self.slides = np.concatenate([np.full(len(c.name), c.slide) for c in cases])
        self.weights = np.ones(len(self.paths), dtype=np.float32) if weights is None else weights
        self.augment = augment
        self.reduce = reduce

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image, dab, tissue = read_he(self.paths[i], self.reduce), self.dab[i], self.tissue[i]
        if self.augment:
            k, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            image, dab, tissue = (dihedral(a, k, flip) for a in (image, dab, tissue))
        return {
            "image": torch.from_numpy(image.transpose(2, 0, 1).astype(np.float32) / 255.0),
            "dab": torch.from_numpy(dab.copy()),
            "tissue": torch.from_numpy(tissue.copy()),
            "slide": int(self.slides[i]),
            "weight": torch.tensor(self.weights[i]),
        }


def make_loader(cases, tiles_dir, split, batch_size, case_balance=None, augment=False, reduce=2,
                num_workers=0, seed=0):
    """DataLoader over one split; case_balance is "sample", "loss" or None (see module doc)."""
    if case_balance not in CASE_BALANCE:
        raise ValueError(f"case_balance must be one of {CASE_BALANCE}, got {case_balance!r}")
    slides = [c.slide for c in cases for _ in c.name]
    weights = tile_weights(slides) if case_balance == "loss" else None
    dataset = TileDataset(cases, tiles_dir, split, augment=augment, reduce=reduce, weights=weights)
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if case_balance == "sample":
        sampler = WeightedRandomSampler(
            torch.from_numpy(tile_weights(slides)).double(), len(dataset), replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=case_balance == "loss",
        num_workers=num_workers,
        generator=generator,
        persistent_workers=num_workers > 0,
    )
