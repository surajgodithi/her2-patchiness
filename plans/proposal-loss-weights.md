# Proposal: how the loss weights a and b are set

Tuhin, 2026-11-23, for Suraj to decide. This is decision 2 in `plans/README.md` and the open definition "How a and b are set" in `docs/project-brief.md`. Nothing here is decided, and nothing has been run for it.

Arm D's loss is `MSE + a · Moran term + b · stats term`. The brief says the weights are set on val and that there is no combined score. So we need two things: a small set of a and b values to try, and a rule for picking one of them.

## What we know

- **Sizes of the terms**, from the 2026-11-16 audit on arm A seed 1's val predictions:
  - Matching each term's value to MSE's gives a ≈ 0.086 and b ≈ 0.30.
  - Matching gradient sizes gives a ≈ 0.0074 and b ≈ 0.107.
  - The Moran gradient is about 130 times MSE's on average, and 125 to 711 times on the low cases.
  - Plan 004's script reproduces these numbers once someone runs it on that run. The 1-epoch run on Tuhin's Mac gives different numbers and should not be used.
- **Noise:** best-epoch val numbers are noisy.
  - Arm A's seed spread is 7 to 27% of each patchiness metric at the best epoch, but 0 to 7% averaged over epochs 3 to 10.
  - Arm D trains on MSE alone for epochs 1 and 2, so epochs 3 to 10 are exactly its first eight epochs with the full loss. Every run has them, because the minimum is 10 epochs.
- **wsi013:** it gives 73 to 91% of arm A's error on strong share, island count, island size and proximity, but only 15% on Moran's I.
- **Cost:** an arm A run cost $0.92 to $1.77 and took 49 to 94 billed minutes. Arm D's extra loss is on 14 by 14 maps and should add little, but that has not been measured. SageMaker runs one job at a time.
- **Settled already:** the best epoch is picked on val MSE for every arm, arm D included. That stays. This proposal is only about choosing a and b, which is a separate choice.

## Proposed values to try (staged, on arm A, one seed each)

These assume arm D's base is arm A (decision 1). On arm C, each run costs about $12 and 11 hours, so a grid there is not affordable. We would carry the chosen a and b over to it instead.

**Stage 1: one term at a time, 8 runs.**
- Moran only (b = 0): a ∈ {0.003, 0.01, 0.03, 0.1}.
- Stats only (a = 0): b ∈ {0.03, 0.1, 0.3, 1}.

The values step by about 3 times and cover both the gradient-matched and the value-matched sizes. These runs double as the Moran-only and stats-only ablations the plan already asks for, so they cost nothing extra.

**Stage 2: both terms, 3 runs.** Take the best a from stage 1 with the best b, plus that pair with each weight one step smaller. A loss with both terms may need less of each.

That is 11 runs, an estimated 9 to 17 hours and $10 to $20 in a row on SageMaker. The chosen pair then gets seeds 1 and 2, its seed 0 coming from the grid, and the L1 control if decision 4 is yes.

## Proposed rule for choosing

1. **Readout.** Every run, and the arm A baseline, is read as the mean over epochs 3 to 10 of each val number. This needs decision 3 and plan 001. The best-epoch numbers are reported beside it but are not used for the choice.
2. **A win.** On each of the five patchiness metrics, a run wins if its error is below the arm A baseline's mean over 3 seeds by more than that baseline's seed SD on the same metric.
3. **Guard.** A run is out if its val MSE is more than 10% worse than the baseline's. The pass mark is patchiness, but we shouldn't buy it with much worse maps. The 10% is a placeholder for you to set.
4. **Pick.** Choose the run with the most wins. Break ties by the lowest Moran's I error, since that is the metric least driven by wsi013 and the one the loss targets. If still tied, take the smaller weights.
5. **If no run wins anything**, arm D's final seeds use the gradient-matched weights (a ≈ 0.0074, b ≈ 0.11), and the report says plainly that the loss did not help on val.

We would also report every run's per-case table, so a win that comes from wsi013 alone is visible.

## Alternatives

| Option | For | Against |
|---|---|---|
| **A. Win count with an MSE guard** (above) | Uses all five metrics without making a combined score; the SD threshold handles noise | Four of the five metrics are mostly wsi013; needs plan 001 |
| **B. No grid: fix the gradient-matched weights** | Cheapest (3 runs); no selection on noisy val; easy to explain | Untuned; if the weights are too weak, arm D looks like arm A |
| **C. One main metric: lowest Moran's I error, with the same guard** | Simple; matches what the loss targets; less wsi013-driven | Ignores islands and proximity in the choice |
| **D. Rank sum over the five metrics** | Uses every metric | Is a combined score in all but name, which the brief rules out |

I suggest A. If time runs short, B is the fallback: it can start as soon as decision 1 is made, with no grid.

## What we need from you

1. Arm D's base (decision 1). This proposal assumes arm A.
2. Pick A, B, C or another rule.
3. The readout for the choice: epochs 3 to 10 (decision 3), or the best epoch.
4. The MSE guard: 10%, another figure, or none.
5. Whether stage 1 doubles as the Moran-only and stats-only ablations.

Once these are set, we would record the rule in `docs/project-brief.md` under "Loss" and remove it from "Open definitions".
