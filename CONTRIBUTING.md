# Contributing

The goal is a repository that stays runnable and whose numbers can be traced back to files.

## 1. Commits: Conventional Commits

```
<type>(<optional scope>): <short description in the imperative>

<optional: what and why, in full sentences>
```

| Type | When |
|---|---|
| `feat` | new function, script or model variant |
| `fix` | bug fix (say **what** was wrong) |
| `docs` | documentation only |
| `refactor` | restructuring without behaviour change |
| `style` | formatting, no change in logic |
| `ci` | GitHub Actions |
| `chore` | tooling, dependencies, configuration, cleanup |
| `exp` | new experiment results in `results/` |

One commit is one logical change. Write the description in English, without a final period.

## 2. Code

- Shared code belongs in `src/skin_cancer/`; `scripts/` holds the command-line entry points.
- No hard-coded paths: use [`skin_cancer.paths`](src/skin_cancer/paths.py).
- Names, docstrings and comments are in English. Comments explain *why*.
- Formatting follows [`.editorconfig`](.editorconfig).

## 3. Experiments

- Add a model variant in `models.py` and register it in `MODEL_DICT`. New runs go to `runs/`.
- **Split first, then augment.** Group the split by `lesion_id` and augment the training part only,
  see [`docs/EVALUATION.md`](docs/EVALUATION.md#3-overlap-between-training-and-test-data-leakage).
- Select models on the validation split, not on the test split.
- Report accuracy **and** macro F1, and use several seeds before ranking variants.
- Numbers in the documentation come from `results/`.

## 4. What does not belong in the repository

- Images, `.npy` files, model weights and `runs/`
- Credentials and tokens
- HAM10000 data without its [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) notice

## 5. Before every push

- [ ] `make check` passes
- [ ] `make summary` and `make leakage` leave no unexpected changes in `results/`
- [ ] documentation in `docs/` is up to date
- [ ] no images, weights or secrets in the diff

CI runs the first two checks on every push to `main` and on pull requests.
