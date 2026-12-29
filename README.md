# CL_Replay_LUCIR

**PAI-SG Phase 11 `LUCIR` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| LUCIR | no function code (learning algorithm); trained model: `perception.observed_attribute` | supervised (continual) | from_scratch, S budget | pass | 0.879 | 5 / 5 |

## Method

Cosine classifier, feature distillation, margin ranking, exemplars (720). Reference with the same seed, network and epochs: plain sequential fine-tuning; minimum = reference + 0.01.

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Hou et al., Learning a unified classifier incrementally via rebalancing, CVPR 2019

## Results

Data: FashionLetters36 object crops (36 classes, 14,400 train / 3,600 test), 6 tasks of 6 classes, class order = seed permutation.

Value: final average accuracy over the 6 tasks, all 36 classes compete (class-incremental).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cl_lucir` | 0.879 | 0.164 | 0.174 | 1.837 -> 0.571 | pass |
| 778 | `cl_lucir_s778` | 0.869 | 0.172 | 0.182 | 1.812 -> 0.580 | pass |
| 779 | `cl_lucir_s779` | 0.866 | 0.167 | 0.177 | 1.793 -> 0.569 | pass |
| 780 | `cl_lucir_s780` | 0.870 | 0.158 | 0.168 | 1.873 -> 0.584 | pass |
| 781 | `cl_lucir_s781` | 0.856 | 0.157 | 0.168 | 1.799 -> 0.554 | pass |

All 5 finished seeds: mean 0.868, range 0.856 - 0.879 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| til | [0.99, 0.9849, 0.9635, 0.9805, 0.9699, 0.9821] |
| cil | [0.8161, 0.8291, 0.8906, 0.9269, 0.9114, 0.8976] |
| forgetting | 0.0103 |
| ref_forgetting | 0.9723 |
| scenario | CIL |
| ref_sequential | 0.1637 |
| epochs | 15 |
| train_min | 0.6 |
| peak_vram_gb | 0.73 |

</details>

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs. For the task sequence the loss curve is averaged over the 6 tasks position by position, because every new task starts with a high loss.

## Weights

No weights are released: the run did not store a checkpoint.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_cl.py --model lucir --name cl_lucir
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
