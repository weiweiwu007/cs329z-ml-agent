# Recovering two interrupted CIFAR-100 candidates

The requested VM resize stopped two training processes during CIFAR-100 seed 1. The resized VM retained the same two physical L4s and added two more. Both affected candidates resume on their original device. All completed trials, pending plans, model recipes, optimizer schedules and search budgets retain their pre-resize values.

| Arm and candidate | Saved work | Recovery | Pre-resize seconds charged | Time allowed for the remaining invocation |
| --- | --- | --- | ---: | ---: |
| B, round 2, candidate 1 | Initial model weights, before the first complete epoch | Replay from the same initialization and seed on GPU 1. Verify the initial weights after training. | 49.483 | 3,850.517 s |
| D, round 1, candidate 1 | The epoch-50 screening decision, followed by 37 more complete epochs of its original promotion | Restore the epoch-87 model and optimizer at update 30,624 on GPU 0. Restore the random generators for shuffling, model operations, NumPy, Python and CUDA. Continue through epoch 100 using the original 100-epoch schedule. | 793.104 | 2,123.407 s |

## Timing and interpretation

The two workers stopped before their supervisors could produce final timers. The primary accounting uses the elapsed time from each worker's ready marker to the recorded stop observation. This upper bound includes several seconds when the interrupted workers were already frozen. The wall time between VM shutdown and resumption is excluded. Each resumed worker receives the unused fraction of its original budget. The time from its own ready marker through worker exit is then charged separately.

The last completed write occurred 0.403 seconds after readiness for B and 724.649 seconds after readiness for D. D's completed epochs 51–87 contributed 724.101 seconds to the recorded training curve. The exact cost of the unfinished epoch is unavailable. Relative to the 11,520-second search budget, the interval between the last persisted write and the recorded stop-observation bound is 0.43% for B and 0.59% for D. The figure's time axis uses the upper bound. If a later decision sits within this interval of a budget cutoff, eligibility under the lower bound requires separate analysis. Later adaptive decisions can depend on the earlier measured runtime.

## Reproducibility

The recovery script verifies the frozen study, candidate, checkpoint, epoch history, original screen and prepared data. The original trainer accepts resume inputs through its screen-checkpoint interface. For D, a separate technical receipt passes the epoch-87 checkpoint through that interface. The agent made its only promotion decision at epoch 50. The technical receipt supplies no validation metric and does not appear in agent observations or scored experiments.

In the study directory, `provenance/resize-stop/verified-idle.json` records the interruption. `provenance/resize-recovery/{B,D}/authorized.json` pins the inputs, limits and source hashes before admission. The same directories retain the original stopped invocations and the raw receipts for their subsequent invocations. The canonical completed stages contain a `resize-recovery.json` record joining them, together with all completed epoch outputs. A single promotion observation covers D's original epochs 51–100. Previously saved raw bytes remain available for audit.

## Numerical check against uninterrupted training

B previously trained the same first-round candidate for 100 epochs in a single invocation. D screened it at epoch 50, promoted it, resumed after the resize at epoch 87 and finished at epoch 100. Comparing the two completed trainings gives an exact check of the restore path on real CIFAR-100 data.

- Both performed 35,200 optimizer updates and reached 78.14% accuracy on 5,000 validation images.
- All 500,000 float32 logits are identical. The largest absolute difference is zero.
- The numerical fields in all 100 learning-curve rows agree. Runtime is recorded separately for each execution.
- The final model tensors have the same content SHA-256, `a034fbc61a5d62196a56b5f291cf9f19b265d0de57349035801c0c002dfccf15`.

The shared recipe SHA-256 is `b3bf782563f04199cdbdc40ef3dc5f4e448a18fbf1d38b9370abb419491838de`. The screen ended at update 17,600. The saved epoch-87 checkpoint at update 30,624 has SHA-256 `65cdcd443fb63e80c67b746041e2396f9438c5f5ccd874d1a16c208d2b386628`. Both final `validation_outputs.npz` files have SHA-256 `a122014a6da7f00ce7989b854da6d0bba0c30d73e8753271dc1716c75507cef3`.

The shared candidate gives a direct reproducibility check. The remaining search trajectories determine the strategy comparison.

## Recovered stage measurements

| CIFAR-100 seed 1 stage | Validation accuracy | Best so far | New worker charge | Total logical stage charge | Total search charge at this result |
| --- | ---: | ---: | ---: | ---: | ---: |
| B, round 2, candidate 1 | 76.58% | 78.14% | 1,920.289 s | 1,969.772 s | 5,815.361 s |
| D, round 1, candidate 1 promotion | 78.14% | 78.14% | 252.656 s | 1,045.760 s | 3,007.358 s |

Both stages were adopted by the original controller. Both validation scores were separately recomputed from the saved logits and checked against the reported scores. B preserved every one of its 100 epoch outputs and matched the interrupted initialization byte for byte. D preserved all 50 epoch outputs in its promotion and the original separate screen. These two rows concern different search stages of a single seed.

## End-of-study timing check

From the `ml-agent` directory, run the following command after the two CIFAR-100 seed 1 summaries are complete. It requires Python's standard library and the mirrored JSON receipts.

```sh
python3 scripts/v3_resize_sensitivity.py --study artifacts/v3-plan-screen-20261123/study-records
```

The report lists full-horizon candidate scores at both clock bounds, identifies any change to budget eligibility, and names timed-out candidates and adaptive planning rounds affected by the uncertainty. It evaluates only observed candidates. The optional `--preview` flag accepts partial summaries during the run.
