# 01 — Training loop

## Goals
From the roadmap: **by hand**, a PyTorch logistic regression with a manual training loop, plus a small MLP;
**with tools**, sklearn `LogisticRegression` as the reference.

Done when:
- [x] Coefficients match sklearn to a few decimals
- [ ] MLP overfits one batch on purpose, then generalizes
- [ ] Train/val curves plotted
- [X] Same seed gives the same numbers

## Key concepts
<!-- Explain each in your own words once you understand it. -->
- Tensors, are multi-dim arrays. most mistakes are in shape, and dimensions; default is float32
- Autograd, torch provides auto gradient calculation, based on model and loss. records the operations as a graph and applies the chain rule backwards
- `nn.Module` is superclass used to make your own ml class; in this example we have used linear model X^T w + b
- `DataLoader`, 
- BCE with logits, BCE is basically a log likelihood, and logit is used for numerical stability of log (sigmoids)
- L2 penalty vs weight decay; simple training leads to overfitting. Without a penalty, separable data gives unbounded weights (no finite optimum); non-separable data has a finite optimum, but it can still overfit. and penalty is needed to contain it. This is at cost of training loss but gains on test loss. L2 penalty adds to loss func; weight decay is done by optimizer in the update step of the weights 
- Reproducibility: Without a seed, the the weights are randomly initialized  by nn.Linear. For reproducibility, it's important to give the seed. Same story goes for `test_train_split` from `sklearn`
- standardization is normalizing features around zero, to ensure no disbalance between large and small features
- regularization allows to penalize training if it takes in all features; this automatically does feature selection in case of lasso. However, ridge (L2) shrinks all weights but keep it non-zero; regularization changes the objective so a stable optimum exists; it also conditions the loss function; further, it tries to avoid overfitting, so weights don't get ballooned due to noise/outliers. Also, it solves for collinearity
- in sklearn, the loss function has counterpart to lambda - the regularization coeff. Both become same of k = 1/(CN), lam=1/(2CN)
- use logaddexp instead of log(sigmoid) for numerical stability
- torch LBFGS is quasi-Newton method which uses changes in gradients to estimate inverse of Hessian, which leads to better understanding of the curvature of loss func. It also uses line search, and a `closure()` is needed for the optimization step.
- in every optimizer, convergance is a play of iterations, the tolerance of both change in gradient and change in loss, and tuning this hyper-param is an important bit
- with little data, and lot of parameters, the network can just memorize labels; it will overfit, achieve desired loss, but will not generalize. passing the test proves the training code works, not that the data or labels are right.
- In test with overfitting, you can get poor val performance, that is val loss rises while training loss falls. If training param/data leaks from one dataset to another, you will have suspiciously good validation perf  and poor on test.
- I added four bugs in training on set of 32 data points; a clean run acheived good loss in 280 steps. In another bug, I broadcasted logits with y in losses, and loss coverged to 32 ln2. In adding another sigmoid on top of final sigmoid, the prob got stuck in (0.5 0.73); every point was predicted 1. When lr was increased to 10, the 
loss exploded, and then flat dead RELU. In removing the zeroing of grads, we got zig zag optimizer due to accumulation.
## Files
| File | What it does |
|---|---|
| `main.py` | NumPy logistic regression trained with hand-written gradient descent (L1/L2 options); compares coefficients against a converged sklearn `LogisticRegression` and saves the gap plot and `metrics.json` to `results/` |
| `torch_logreg.py` | Same ridge logistic regression in PyTorch (`nn.Module` + `BCEWithLogitsLoss` + L2 penalty), trained with SGD or L-BFGS (closure) in float32 or float64; compares against the same sklearn reference and saves loss, weight and gap plots plus `torch_metrics_<dtype>.json` |
## How to run
```bash
python 01_training_loop/main.py
python 01_training_loop/torch_logreg.py
```

## Results
Key plots (PNG), `metrics.json` and small logs are committed in [`results/`](results/) for review.
Checkpoints and bulk outputs go to the gitignored `outputs/01_training_loop/`.
| Experiment | Dataset | Machine | Metric | Value | Notes |
|---|---|---|---|---|---|
| NumPy GD vs sklearn | breast cancer | laptop | max \|Δw\| / \|Δb\| | 6.4e-7 / 3.2e-7 | 100k iterations, step 0.1, λ = 1/(2N), float64 |
| PyTorch L-BFGS vs sklearn | breast cancer | laptop | max \|Δw\| / \|Δb\| | 9.6e-7 / 5.7e-7 | float64, seed 42, 100 outer × 5 inner, strong Wolfe, tol_grad 1e-10, tol_change 1e-15 |
| PyTorch L-BFGS vs sklearn | breast cancer | laptop | max \|Δw\| / \|Δb\| | 3.7e-4 / 1.4e-4 | float32, seed 42, same settings: plateaus at the precision floor |
| sklearn reference | breast cancer | laptop | iterations | 48 | L-BFGS, tol 1e-10 (default tol 1e-4 stops after ~19, gap 1.5e-2) |
| All models | breast cancer | laptop | test accuracy | 98.2% | 114 test samples |

![NumPy GD gap](results/gap_to_sklearn.png)
![PyTorch L-BFGS float64 gap](results/torch_gap_to_sklearn_float64.png)
![PyTorch L-BFGS float32 gap](results/torch_gap_to_sklearn_float32.png)

**Why L-BFGS needs so few steps:** LBFGS needs fewer steps than GD, because it estimates the curvature  by estimating inverse of Hessians, and adapts the step and direction size accordingly; whereas GD uses current gradient with a fixed step. 

**Why float32 plateaus:** torch float32 vs float64 has consequences; float32 has can't resolve loss below 1e-8, and small changes (such as 1e-11) in gradients don't get registered, and optimizer stops making progress, as barely any change in gradient is observed. 

## Open questions (for the tutor)
- 
