"""Predict one split's DAB maps from a run's saved best.pt; test only behind --final.

Run from the repo root, after build_labels, with the H&E tiles unpacked:

    uv run python -m scripts.predict runs/<job>/<name> --arm A --split val

--arm is the base arm (an arm D run on A passes --arm A). A and B checkpoints hold
the whole model, so no pretrained weights are downloaded; a C checkpoint holds the
decoder only, so arm C needs the UNI2-h weights from Hugging Face (HF_TOKEN) and is
practical only on a GPU. Predictions are clipped at 0, as in training, and written
to <run>/predictions_<split>.npz (pred, slide, name), never over the run's own
val_predictions.npz. Test is held back: --split test needs --final, which is passed
only once Suraj has said every model is frozen.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from her2patch.cases import load_cases
from her2patch.data import make_loader
from her2patch.models import UNI2H, ResNetEncoder, StainMapModel, UNI2Encoder
from scripts.train import ARMS, SIZES, pick_device, predict, resolve_encoder

HELD_BACK = "test is held back: pass --final only when Suraj has said every model is frozen"


def check_split(split, final):
    """Refuse test unless --final was passed; call before anything is loaded."""
    if split == "test" and not final:
        raise SystemExit(HELD_BACK)


def build_model(arm, encoder):
    """The model as training builds it, without downloading ResNet weights (the checkpoint holds them)."""
    return StainMapModel(UNI2Encoder() if encoder == UNI2H else ResNetEncoder(encoder, pretrained=False),
                         frozen=ARMS[arm])


def load_weights(model, arm, path):
    """Load best.pt: into the decoder for arm C, else into the whole model. Missing keys raise."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    (model.decoder if arm == "C" else model).load_state_dict(state)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run", type=Path, help="run folder holding best.pt")
    parser.add_argument("--arm", choices=sorted(ARMS), required=True, help="the base arm (arm D: its --base)")
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--size", type=int, choices=sorted(SIZES), default=448)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--final", action="store_true", help="allow --split test; only once every model is frozen")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    parser.add_argument("--tiles", type=Path, default=Path("data/her2match/tiles"))
    parser.add_argument("--out", type=Path, default=None, help="default <run>/predictions_<split>.npz")
    args = parser.parse_args()
    check_split(args.split, args.final)

    encoder = resolve_encoder(args.arm, args.encoder)
    out = args.out or args.run / f"predictions_{args.split}.npz"
    cases = [c for c in load_cases(args.labels, args.scores) if c.split == args.split]
    loader = make_loader(cases, args.tiles, args.split, args.batch_size, reduce=SIZES[args.size],
                         num_workers=args.workers)
    device = pick_device()
    model = load_weights(build_model(args.arm, encoder), args.arm, args.run / "best.pt").to(device)
    predictions = predict(model, loader, device)
    np.savez_compressed(out, pred=predictions, slide=loader.dataset.slides,
                        name=np.array([Path(p).name for p in loader.dataset.paths]))
    print(f"device {device}, {len(predictions)} {args.split} tiles, written to {out}")
    if args.split == "test":
        print("TEST predictions written: do not use them to change any model or setting")


if __name__ == "__main__":
    main()
