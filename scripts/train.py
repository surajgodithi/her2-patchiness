"""Train an arm on tissue squares and score it on val after each epoch.

Run from the repo root, after build_labels, e.g.

    uv run python -m scripts.train --arm A --epochs 20
    uv run python -m scripts.train --arm A --max-steps 300   # short check

Arms: A is the fine-tuned ImageNet ResNet U-Net, B the frozen ImageNet ResNet
with the same decoder, C the frozen UNI2-h with the same decoder; these train
with MSE only. D retrains a baseline arm (--base) with the patchiness loss of
her2patch/losses.py:

    uv run python -m scripts.train --arm D --base A --moran-weight 1 --stats-weight 1

Arm D trains with MSE only for --warmup-epochs epochs, then with the full loss;
the warm-up epochs are never picked as the best epoch.
A baseline run is named arm-encoder-size-balance-seed, e.g.
A-resnet50-448-sample-s0; an arm D run adds its base and weights, e.g.
DA-resnet50-448-sample-a1-b1-s0, with p for a decimal point (Tuhin's proposal 2026-11-10, for Suraj to
confirm, as are the loss options and the warm-up). Each run writes to runs/<name>/:

    log.jsonl              one line per epoch: train loss and its terms, val MSE, val
                           loss and its terms, patchiness error, and epochs since the best
    config.json            every argument of the run and the code's commit
    best.pt                weights from the best epoch (arm C, and arm D on C: the
                           decoder only, so UNI2-h's own weights are never copied)
    val_predictions.npz    that epoch's val predictions: pred (n, 14, 14), slide, name

Val MSE is computed as score_floors does (tissue squares of each case, then
the mean over cases), so it can be read against the floors, after clipping
predictions at 0. Test is not used. Settings decided 2026-11-08
(docs/project-brief.md, "Training"): AdamW, learning rate 1e-4, weight decay
1e-4, batch size 16, best epoch chosen by val MSE. Training stops early once
val MSE has gone 5 epochs without a new best (--patience), but never before
epoch 10 (--min-epochs), with --epochs as the cap. Both decided 2026-11-09;
patience 0 turns early stopping off. --select val_loss instead picks the best
epoch, and stops early, by the val patchiness loss with the run's weights; this
is open for arm D (the default stays val MSE, as decided).
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from her2patch.cases import load_cases
from her2patch.data import make_loader
from her2patch.floors import case_mse
from her2patch.losses import MIN_WINDOW, WINDOW, patchiness_loss
from her2patch.metrics import mean_correlation, patchiness_errors, tile_metrics, within_case_correlation
from her2patch.models import UNI2H, StainMapModel, build_encoder

ARMS = {"A": False, "B": True, "C": True}  # baseline arm: encoder frozen
SIZES = {448: 2, 224: 4}  # input px: reduction of the central 896 px


WARMUP_EPOCHS = 2


def option_tags(args):
    """Arm D's tags for loss options that differ from the decided defaults, in a fixed order (decided 2026-11-24)."""
    tags = []
    if (args.window, args.min_window) != (WINDOW, MIN_WINDOW):
        tags.append(f"w{args.window}m{args.min_window}")
    if args.spread != "sd":
        tags.append(args.spread)
    if args.moran_variance != "own":
        tags.append("mreal")
    if args.moran_form != "local":
        tags.append("mglob")
    if args.loss_input != "raw":
        tags.append("clip")
    if args.warmup_epochs != WARMUP_EPOCHS:
        tags.append(f"wu{args.warmup_epochs}")
    if args.select != "val_mse":
        tags.append("selloss")
    return tags


def run_name(args):
    """arm-encoder-size-balance-seed; arm D adds its base arm and loss weights, with p for the decimal point
    (SageMaker job names allow no dots), then a tag for each loss option that is not the default,
    e.g. DA-resnet50-448-sample-a0p5-b2-s0 or, for the L1 control, DA-resnet50-448-sample-a0-b0p3-w1m1-s0."""
    if args.arm == "D":
        def weight(w):
            return f"{w:g}".replace(".", "p")
        tags = "".join(f"-{t}" for t in option_tags(args))
        return (f"D{args.base}-{args.encoder}-{args.size}-{args.balance}"
                f"-a{weight(args.moran_weight)}-b{weight(args.stats_weight)}{tags}-s{args.seed}")
    return f"{args.arm}-{args.encoder}-{args.size}-{args.balance}-s{args.seed}"


COMMIT_ENV = "HER2PATCH_COMMIT"


def code_commit(environ=os.environ, git=None):
    """The commit of the running code: from the launcher's environment variable, else from git, else None."""
    if environ.get(COMMIT_ENV):
        return environ[COMMIT_ENV]
    git = git or (lambda: subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                         text=True, check=True).stdout.strip())
    try:
        return git()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_config(args, commit):
    """What config.json holds: every argument (paths as strings) and the code's commit. Never the environment."""
    return {"args": {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(args).items())},
            "commit": commit}


def base_arm(arm, base):
    """The baseline arm whose encoder and freezing a run uses: itself, or --base for arm D."""
    if arm == "D":
        if base not in ARMS:
            raise ValueError(f"arm D needs --base, one of {sorted(ARMS)}")
        return base
    if base is not None:
        raise ValueError("--base is only for arm D")
    return arm


def loss_weights(arm, epoch, moran_weight, stats_weight, warmup_epochs):
    """(a, b) for this epoch: 0 for baseline arms and during arm D's warm-up."""
    if arm != "D" or epoch <= warmup_epochs:
        return 0.0, 0.0
    return moran_weight, stats_weight


def selection_value(arm, epoch, warmup_epochs, value):
    """The value that picks the best epoch and drives early stopping.

    Infinite during arm D's warm-up (decided 2026-11-10), so a warm-up epoch is
    never the best, saves no best.pt, and patience counts from the first epoch
    after it. A run that ends inside its warm-up (a short --max-steps check)
    saves no best.pt; use --warmup-epochs 0 for those.
    """
    if arm == "D" and epoch <= warmup_epochs:
        return float("inf")
    return value


def resolve_encoder(arm, encoder):
    """The encoder name for this (baseline) arm: arm C is UNI2-h, A and B are ResNets (ResNet-50 by default)."""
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
    """Per-case MSE and patchiness errors, each averaged over cases, and within-case correlation.

    Correlation is reported only; it never picks the best epoch.
    """
    mses, errors, correlations, start = [], [], [], 0
    for case in cases:
        pred = predictions[start : start + len(case.name)]
        start += len(case.name)
        mses.append(case_mse(case, pred))
        errors.append(patchiness_errors(case, pred, real[case.slide]))
        correlations.append(within_case_correlation(case, pred))
    patchiness = {m: float(np.nanmean([e[m] for e in errors])) for m in errors[0]}
    per_case = {f"wsi{c.slide:03d}": m for c, m in zip(cases, mses)}
    return float(np.mean(mses)), per_case, patchiness, mean_correlation(correlations)


def val_loss(cases, predictions, a, b, **options):
    """The patchiness loss and its terms on the (clipped) val predictions, per case, then averaged over cases."""
    per_case, start = [], 0
    for case in cases:
        pred = torch.as_tensor(predictions[start : start + len(case.name)], dtype=torch.float64)
        start += len(case.name)
        terms = patchiness_loss(pred, torch.as_tensor(case.dab, dtype=torch.float64), torch.as_tensor(case.tissue),
                                torch.ones(len(pred), dtype=torch.float64), a, b, **options)
        per_case.append({k: v.item() for k, v in terms.items()})
    return {k: float(np.mean([t[k] for t in per_case])) for k in per_case[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arm", choices=sorted(ARMS) + ["D"], default="A")
    parser.add_argument("--base", choices=sorted(ARMS), default=None, help="arm D: the baseline arm it retrains")
    parser.add_argument("--encoder", default=None, help="default: resnet50 for arms A and B, uni2h for arm C")
    parser.add_argument("--moran-weight", type=float, default=0.0, help="arm D: a, on the local Moran's I term")
    parser.add_argument("--stats-weight", type=float, default=0.0, help="arm D: b, on the local mean and spread term")
    parser.add_argument("--warmup-epochs", type=int, default=WARMUP_EPOCHS, help="arm D: epochs of MSE only before the full loss")
    parser.add_argument("--window", type=int, default=WINDOW, help="window for local mean and spread (5; 3 as a check)")
    parser.add_argument("--spread", choices=("sd", "var"), default="sd", help="local spread: SD or variance")
    parser.add_argument("--moran-variance", choices=("own", "real"), default="own",
                        help="variance in the predicted map's local Moran's I: its own, or the real map's")
    parser.add_argument("--min-window", type=int, default=MIN_WINDOW,
                        help="fewest tissue squares in a window for its statistics to count")
    parser.add_argument("--moran-form", choices=("local", "global"), default="local",
                        help="Moran term: L1 of local Moran's I per square, or of each tile's global Moran's I")
    parser.add_argument("--loss-input", choices=("raw", "clipped"), default="raw",
                        help="what the Moran and stats terms see: the raw output, or it clipped at 0 (MSE stays raw)")
    parser.add_argument("--select", choices=("val_mse", "val_loss"), default="val_mse",
                        help="what picks the best epoch and drives early stopping")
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
    base = base_arm(args.arm, args.base)
    args.encoder = resolve_encoder(base, args.encoder)
    loss_options = dict(window=args.window, spread=args.spread, moran_variance=args.moran_variance,
                        min_window=args.min_window, moran_form=args.moran_form, loss_input=args.loss_input)

    name = run_name(args)
    out = args.out / name
    if (out / "log.jsonl").exists():
        raise SystemExit(f"{out} already holds a log.jsonl: move or delete that folder, or pass another --out")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "config.json", "w") as f:
        json.dump(run_config(args, code_commit()), f, indent=1)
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

    model = StainMapModel(build_encoder(args.encoder), frozen=ARMS[base]).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    print(f"{name} on {device}: {sum(p.numel() for p in trainable) / 1e6:.1f}M trainable parameters, "
          f"{len(train_loader)} steps per epoch", flush=True)

    best, step, selected = float("inf"), 0, []
    for epoch in range(1, args.epochs + 1):
        a, b = loss_weights(args.arm, epoch, args.moran_weight, args.stats_weight, args.warmup_epochs)
        model.train()
        losses, terms, start = [], [], time.time()
        for batch in train_loader:
            step_terms = patchiness_loss(model(batch["image"].to(device)), batch["dab"].to(device),
                                         batch["tissue"].to(device), batch["weight"].to(device), a, b,
                                         **loss_options)
            loss = step_terms["total"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            terms.append({k: v.item() for k, v in step_terms.items() if k != "total"})
            step += 1
            if step % 50 == 0:
                print(f"  step {step}: mean loss over the last 50 steps {np.mean(losses[-50:]):.5f}, "
                      f"{(time.time() - start) / len(losses):.2f} s/step", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        train_time = time.time() - start

        start = time.time()
        predictions = predict(model, val_loader, device)
        val_mse, per_case, patchiness, correlation = score_val(val_cases, predictions, real)
        # The val loss always uses the run's full weights, warm-up or not: it is what arm D aims at.
        val_terms = val_loss(val_cases, predictions, args.moran_weight, args.stats_weight, **loss_options)
        selected.append(selection_value(args.arm, epoch, args.warmup_epochs,
                                        val_mse if args.select == "val_mse" else val_terms["total"]))
        row = {"epoch": epoch, "steps": step, "loss_weights": [a, b], "train_loss": float(np.mean(losses)),
               "train_terms": {k: float(np.mean([t[k] for t in terms])) for k in terms[0]},
               "train_s": round(train_time), "val_s": round(time.time() - start), "val_mse": val_mse,
               "val_mse_per_case": per_case, "val_loss": val_terms, "val_patchiness": patchiness,
               "val_correlation": correlation,
               "select": args.select, "epochs_since_best": epochs_since_best(selected)}
        with open(out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"epoch {epoch}: train loss {row['train_loss']:.5f} (a={a:g}, b={b:g}), val MSE {val_mse:.5f}, "
              f"val loss {val_terms['total']:.5f} ({row['train_s']} s train, {row['val_s']} s val)", flush=True)
        print("  val terms:", {k: round(v, 5) for k, v in val_terms.items()}, flush=True)
        print("  val patchiness error:", {m: round(v, 4) for m, v in patchiness.items()}, flush=True)
        print("  val within-case correlation:", {m: round(v, 4) for m, v in correlation.items()}, flush=True)
        if selected[-1] < best:
            best = selected[-1]
            torch.save(weights_to_save(model, base), out / "best.pt")
            names = [Path(p).name for p in val_loader.dataset.paths]
            np.savez_compressed(out / "val_predictions.npz", pred=predictions,
                                slide=val_loader.dataset.slides, name=np.array(names))
        if args.max_steps and step >= args.max_steps:
            break
        if should_stop(selected, args.patience, args.min_epochs):
            print(f"stopping early after epoch {epoch}: no new best {args.select} for "
                  f"{row['epochs_since_best']} epochs", flush=True)
            break
    print(f"best {args.select} {best:.5f}; outputs in {out}")


if __name__ == "__main__":
    main()
