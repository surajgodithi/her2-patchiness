"""Train a baseline arm with MSE on tissue squares and score it on val after each epoch.

Run from the repo root, after build_labels, e.g.

    uv run python -m scripts.train --arm A --epochs 20
    uv run python -m scripts.train --arm A --max-steps 300   # short check

Arms: A is the fine-tuned ImageNet ResNet U-Net, B the frozen ImageNet ResNet
with the same decoder, C the frozen UNI2-h with the same decoder. The run is
named arm-encoder-size-balance-seed, e.g. A-resnet50-448-sample-s0, and writes
to runs/<name>/:

    log.jsonl              one line per epoch: train loss, val MSE, patchiness error,
                           and epochs since the best val MSE
    best.pt                weights from the epoch with the lowest val MSE (arm C: the
                           decoder only, so UNI2-h's own weights are never copied)
    val_predictions.npz    that epoch's val predictions: pred (n, 14, 14), slide, name

Val MSE is computed as score_floors does (tissue squares of each case, then
the mean over cases), so it can be read against the floors, after clipping
predictions at 0. Test is not used. Settings decided 2026-11-08
(docs/project-brief.md, "Training"): AdamW, learning rate 1e-4, weight decay
1e-4, batch size 16, best epoch chosen by val MSE. Training stops early once
val MSE has gone 5 epochs without a new best (--patience), but never before
epoch 10 (--min-epochs), with --epochs as the cap. Both decided 2026-11-09;
patience 0 turns early stopping off.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from her2patch.cases import load_cases
from her2patch.data import make_loader
from her2patch.floors import case_mse
from her2patch.metrics import patchiness_errors, tile_metrics
from her2patch.models import UNI2H, StainMapModel, build_encoder, masked_mse

ARMS = {"A": False, "B": True, "C": True}  # arm: encoder frozen
SIZES = {448: 2, 224: 4}  # input px: reduction of the central 896 px


def resolve_encoder(arm, encoder):
    """The encoder name for this arm: arm C is UNI2-h, arms A and B are ResNets (ResNet-50 by default)."""
    default = UNI2H if arm == "C" else "resnet50"
    encoder = encoder or default
    if (arm == "C") != (encoder == UNI2H):
        raise ValueError(f"arm {arm} cannot use encoder {encoder!r}")
    return encoder


def weights_to_save(model, arm):
    """What best.pt holds: arm C keeps only the decoder, so UNI2-h's weights are never copied."""
    return model.decoder.state_dict() if arm == "C" else model.state_dict()


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict(model, loader, device):
    """Predicted DAB maps, clipped at 0 since real DAB never is below 0. Training uses the raw output."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(batch["image"].to(device)).clamp(min=0).cpu().numpy() for batch in loader])


def epochs_since_best(val_mses):
    """Epochs since the lowest val MSE so far; a tie is not a new best, as in the checkpoint rule."""
    return len(val_mses) - 1 - int(np.argmin(val_mses))


def should_stop(val_mses, patience, min_epochs):
    """Early stopping: no new best val MSE for patience epochs, and at least min_epochs run."""
    return bool(patience) and len(val_mses) >= min_epochs and epochs_since_best(val_mses) >= patience


def score_val(cases, predictions, real):
    """Per-case MSE and patchiness errors, each averaged over cases."""
    mses, errors, start = [], [], 0
    for case in cases:
        pred = predictions[start : start + len(case.name)]
        start += len(case.name)
        mses.append(case_mse(case, pred))
        errors.append(patchiness_errors(case, pred, real[case.slide]))
    patchiness = {m: float(np.nanmean([e[m] for e in errors])) for m in errors[0]}
    return float(np.mean(mses)), {f"wsi{c.slide:03d}": m for c, m in zip(cases, mses)}, patchiness


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=sorted(ARMS), default="A")
    parser.add_argument("--encoder", default=None, help="default: resnet50 for arms A and B, uni2h for arm C")
    parser.add_argument("--size", type=int, choices=sorted(SIZES), default=448)
    parser.add_argument("--balance", choices=("sample", "loss"), default="sample")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=None, help="stop training after this many steps")
    parser.add_argument("--patience", type=int, default=5,
                        help="stop after this many epochs without a new best val MSE; 0 turns it off")
    parser.add_argument("--min-epochs", type=int, default=10, help="never stop early before this epoch")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--labels", type=Path, default=Path("data/her2match/labels"))
    parser.add_argument("--scores", type=Path, default=Path("data/her2match/HER2match_scores.csv"))
    parser.add_argument("--tiles", type=Path, default=Path("data/her2match/tiles"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()
    args.encoder = resolve_encoder(args.arm, args.encoder)

    name = f"{args.arm}-{args.encoder}-{args.size}-{args.balance}-s{args.seed}"
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    device = pick_device()

    cases = load_cases(args.labels, args.scores)
    train_cases = [c for c in cases if c.split == "train"]
    val_cases = [c for c in cases if c.split == "val"]
    real = {c.slide: tile_metrics(c.dab, c.tissue) for c in val_cases}
    common = dict(reduce=SIZES[args.size], num_workers=args.workers, seed=args.seed)
    train_loader = make_loader(train_cases, args.tiles, "train", args.batch_size, case_balance=args.balance,
                               augment=True, **common)
    val_loader = make_loader(val_cases, args.tiles, "val", args.batch_size, **common)

    model = StainMapModel(build_encoder(args.encoder), frozen=ARMS[args.arm]).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    print(f"{name} on {device}: {sum(p.numel() for p in trainable) / 1e6:.1f}M trainable parameters, "
          f"{len(train_loader)} steps per epoch", flush=True)

    best, step, val_mses = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, start = [], time.time()
        for batch in train_loader:
            loss = masked_mse(model(batch["image"].to(device)), batch["dab"].to(device),
                              batch["tissue"].to(device), batch["weight"].to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                print(f"  step {step}: mean loss over the last 50 steps {np.mean(losses[-50:]):.5f}, "
                      f"{(time.time() - start) / len(losses):.2f} s/step", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        train_time = time.time() - start

        start = time.time()
        predictions = predict(model, val_loader, device)
        val_mse, per_case, patchiness = score_val(val_cases, predictions, real)
        val_mses.append(val_mse)
        row = {"epoch": epoch, "steps": step, "train_loss": float(np.mean(losses)), "train_s": round(train_time),
               "val_s": round(time.time() - start), "val_mse": val_mse, "val_mse_per_case": per_case,
               "val_patchiness": patchiness, "epochs_since_best": epochs_since_best(val_mses)}
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"epoch {epoch}: train loss {row['train_loss']:.5f}, val MSE {val_mse:.5f} "
              f"({row['train_s']} s train, {row['val_s']} s val)", flush=True)
        print("  val patchiness error:", {m: round(v, 4) for m, v in patchiness.items()}, flush=True)
        if val_mse < best:
            best = val_mse
            torch.save(weights_to_save(model, args.arm), out / "best.pt")
            names = [Path(p).name for p in val_loader.dataset.paths]
            np.savez_compressed(out / "val_predictions.npz", pred=predictions,
                                slide=val_loader.dataset.slides, name=np.array(names))
        if args.max_steps and step >= args.max_steps:
            break
        if should_stop(val_mses, args.patience, args.min_epochs):
            print(f"stopping early after epoch {epoch}: no new best val MSE for {row['epochs_since_best']} epochs",
                  flush=True)
            break
    print(f"best val MSE {best:.5f}; outputs in {out}")


if __name__ == "__main__":
    main()
