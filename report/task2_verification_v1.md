# Task 2 verification record v1

Validated on 17 November 2026 against the supplied shared specification and Task 2
guide. Scope: the CNN/training prototype and its synthetic integration artifacts.
This record makes no claim that the current team repository or real ABIDE data
have been tested: neither was supplied.

## Acceptance result

**42 passed, 1 skipped, 0 failures.** The skipped test is the conditional CUDA
training/validation/checkpoint cycle. The host has no CUDA device. The complete
JUnit record is `results/task2_synthetic_v1/acceptance_tests_v1.xml`.

Recorded command (26.22 seconds on this host):

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests -q --junitxml=../tmp/task2_tests_final.xml
```

Plugin auto-discovery was disabled to isolate this package from unrelated
host-installed pytest plugins. The initial ordinary pytest run also passed; an
external anyio plugin issued a pytest deprecation warning. No warning filter was
added to project code, and deterministic PyTorch warnings are not suppressed.

## Requirement-to-evidence mapping

| Requirement | Implementation / automated evidence | Result |
| --- | --- | --- |
| Exact v1 CNN, no BatchNorm, 16,434 parameters | `test_forward_shape_and_parameter_count` | Passed |
| Float32 `[4,1,116,116]` -> finite `[4,2]` | Forward and dtype tests | Passed |
| No hidden output softmax | Forced final biases `[-3,5]` emerge unchanged from `forward` | Passed |
| Input rank/channel guard; general adaptive spatial head | Invalid shape and alternate-size tests | Passed |
| Eval mode removes dropout randomness | `test_dropout_eval_is_deterministic` | Passed |
| Symmetric, zero-diagonal, seeded synthetic data | Structural/seed test; exact array equality for repeated seed | Passed |
| Same seed gives same shuffle order | Dedicated DataLoader-generator order comparison | Passed |
| Short run learns synthetic labels | 12-epoch fixture: >90% eval-mode training accuracy and >50% loss reduction | Passed |
| CPU training/validation/checkpoint cycle | `test_cpu_cycle` and full smoke fixture | Passed |
| GPU cycle if available | Conditional `test_cuda_training_validation_checkpoint_cycle` | Skipped: no CUDA |
| Exact inference after save/reload | All eval logits equal at zero tolerance in the observed CPU environment | Passed |
| Genuine resume | Uninterrupted versus interrupted/resumed histories, weights, optimizer tensors and RNG states match | Passed |
| Historical best retained independently of last epoch | Controlled validation sequence selects epoch 2, stops at epoch 12 | Passed |
| Early-stopping min_delta and patience | Separate boundary/counter test | Passed |
| Existing results protected | Existing-run and existing-CSV overwrite rejection | Passed |
| Wrong model class order/corrupted weights rejected | Checkpoint mutation tests | Passed |
| Changed data/config cannot silently resume | Fingerprint and config mismatch tests | Passed |
| Validation loss handles unequal batches | Known losses across 4+2 samples, compared with full-array CE | Passed |
| Only train/validation used for optimization/selection | Engine split guards and held-out-perturbation equality test | Passed |
| Optional class weights derived from train only | Imbalanced 3:1 train -> weights `[2/3,2]`, independent balanced validation | Passed |
| No split/label/schema guessing | Invalid split, diagnosis, finite/symmetry/diagonal/dtype rejection | Passed |
| Missing metadata documented, not imputed | Missing-age rejection and explicit-note acceptance | Passed |
| Correct matrix-to-person alignment | Reversed NPZ order restored by subject-ID join; duplicate IDs rejected | Passed |
| Raw CSV schema and exact class order | CSV logit columns compared against model output | Passed |
| One row per participant per seed | Exact count/ID set; shuffled loader and duplicate-ID cases | Passed |
| No hidden notebook state | Subprocess train -> resume -> export test | Passed |
| Config defaults and allowed tuning envelope | Out-of-envelope/unknown-key rejection tests | Passed |

## Delivered sample result

| Property | Observed value |
| --- | ---: |
| Model seed | 42 |
| Independent synthetic fixture seed | 2026 |
| Training / validation participants | 64 / 32 |
| Parameters | 16,434 |
| Batch size / CPU threads | 32 / 2 |
| Completed / selected epoch | 12 / 12 |
| First-epoch training cross-entropy | 0.69157454 |
| Selected-epoch training cross-entropy, dropout active | 0.04043569 |
| Selected-checkpoint training CE, eval mode | 0.00935508 |
| Selected-checkpoint training accuracy, eval mode | 100% |
| Validation CE | 0.00935109 |
| Validation balanced accuracy | 100% |
| Exported rows (train + validation) | 96 |
| Training-loop wall time | 10.77 s |
| Peak process RSS | 580.47 MiB |

The high accuracy is expected because the fixture is deliberately separable.
It proves working gradients/labels/optimization and **does not estimate ASD/TD
classification performance**. No hyperparameters were searched. The default
architecture, optimizer, learning rate, weight decay, batch size, and dropout
were retained; only the smoke-run epoch budget is 12 rather than the 100-epoch
production maximum.

Selected checkpoint ID:
`ConnectivityCNN_v1_seed42_epoch012_6291a11842f0`.

The sample best and last checkpoints share weights because the accepted
validation loss improved through epoch 12. Historical-best behavior when the
last epoch is worse is exercised separately by the controlled stopping test.

## Artifact regeneration

Training and export commands are in `model_handoff_v1.md`. Regenerate the CSV/JSON
summary and learning-curve PNG/SVG from the supplied best checkpoint:

```bash
python -m experiments.summarize_task2_smoke --checkpoint results/task2_synthetic_v1/checkpoints/synthetic_smoke_v1/seed42/best.pt
```

This summary command intentionally accepts synthetic configs only. Its output is
an aggregate systems-test summary, not the production Task 5 or Task 6 report.

## Handoff readiness

All required Task 2 source modules, the config template, tests, sample synthetic
checkpoint, raw-logit CSV, exact commands, parameter/memory observations, and
Pair C handoff documentation are present. The receiving pair must still perform
the shared project's integration acceptance, reconcile any existing same-name
repository files, connect the actual frozen data release, and run the available
GPU check on its production hardware. Those are explicit downstream dependencies,
not fabricated completion of Tasks 4-6.
