# 01 — Training loop

## Goals
From the roadmap: **by hand**, a PyTorch logistic regression with a manual training loop, plus a small MLP;
**with tools**, sklearn `LogisticRegression` as the reference.

Done when:
- [ ] Coefficients match sklearn to a few decimals
- [ ] MLP overfits one batch on purpose, then generalizes
- [ ] Train/val curves plotted
- [ ] Same seed gives the same numbers

## Key concepts
<!-- Explain each in your own words once you understand it. -->
- Tensors
- Autograd
- `nn.Module`
- `DataLoader`
- BCE with logits
- L2 penalty vs weight decay
- Reproducibility
- standardization is normalizing features around zero, to ensure no disbalance between large and small features
- regularization allows to penalize training if it takes in all features; this automatically does feature selection in 
case of lasso, but ridge (L2) shrinks all weights but keep it non-zero; regularization is taming the training by conditioning. 
It tries to avoid overfitting, so weights don't get ballooned due to noise/outliers. Also, it solves for collinearity
- in sklearn, the loss function has counterpart to lambda - the regularization coeff. Both become same of k = 1/(CN), lam=1/(2CN)

## Files
| File | What it does |
|---|---|
| | |

## How to run
```bash
python 01_training_loop/<script>.py
```

## Results
Key plots (PNG), `metrics.json` and small logs are committed in [`results/`](results/) for review.
Checkpoints and bulk outputs go to the gitignored `outputs/01_training_loop/`.

| Experiment | Dataset | Machine | Metric | Value | Notes |
|---|---|---|---|---|---|
| | | laptop / 3090 | | | |

## Open questions (for the tutor)
- 
