# LAB REPORT: LoRA for catalog splitting

Date: 2026-12-16
Status: DONE
Related item: Catalog span extraction

## 1. Idea

**Question:** does rank 16 improve exact splitting over rank 4? **Recorded synthetic result:** 12/12 exact versus 6/12. Historical clean-catalog results are a separate evaluation, not evidence isolating rank.

## 2. Setup

- **Synthetic:** LFM2-700M, RTX 3060 Ti, BF16, seed 7, 30 steps, batch size one, attention projections, same 12-example generated holdout and decoding budget; alpha/rank ratio 2.
- **Variables:** rank (4 vs. 16) → exact ordered-list matches out of 12 and mean span F1. Controls: model, seed, split, steps, target modules, batch size, alpha/rank ratio, decoding.
- **Historical:** about 840 hand-checked rows or paired OCR-noisy variants; same 93 clean validation rows across recipes; mixed-data recipe added 131 long catalogs (`README.md`, lines 9–12). Budgets and recipe factors differ.

## 3. Method

**Controlled synthetic rank comparison; historical clean-split scores reported separately.** The script trains on `catalog(7, 96)`, evaluates on `catalog(11, 12)`, and seeds with 7 (`lfm_lora.py`, lines 30–70).

## 4. Results

Exact match means the entire ordered output list matches.

| Synthetic model | Exact / 12 | Mean span F1 |
|---|---:|---:|
| Prompted base | 3 | 0.329 |
| Rank 4 | 6 | 0.761 |
| Rank 16 | 12 | 1.000 |
| Learned boundary tagger | 12 | 1.000 |
| Boundary rules | 12 | 1.000 |

Rank results and rule-based checks are distinct baselines (`README.md`, lines 78–96).

| Historical recipe | Final exact / 93 | Best exact / 93 |
|---|---:|---:|
| Noisy baseline | 64 | 66 |
| Noisy, rank 16 | 66 | 66 |
| Noisy, extra MLP projections | 69 | 74 |
| Clean, same MLP recipe | 71 | 75 |
| Mixed clean and long catalogs, LFM2-700M | 82 | 83 |

Unified re-score fixed a parser bug: noisy MLP rose from 56 to 69 exact on the same output; comparable clean score was 71 (`README.md`, lines 13–25). The shared 93-row scores do not isolate rank.

## 5. Verification

Synthetic sweep uses one seed and 12 examples. Historical long-page evaluations use different sets: clean-fixture chunks 61/154 exact; reconstructed-page windows 12/23 (`README.md`, lines 37–46). Historical checkpoints, raw predictions, and run configs are not included.

## 6. Decision

**Synthetic rank result: CONFIRMED, narrowly** for the recorded seed-7, 30-step holdout: rank 16 scored 12/12 versus rank 4 at 6/12. Boundary rules separately scored 12/12. No claim about generalization. **Historical rank comparison: INCONCLUSIVE** because recipe factors and budgets differ.

## 7. Appendix

Sources: [`README.md`](README.md), [`lfm_lora.py`](lfm_lora.py), [`clean_checkpoint_scores.csv`](clean_checkpoint_scores.csv), [`splitting.py`](splitting.py).

Reproduction commands:

```sh
python -m adaptation.lfm_lora.lfm_lora --steps 30 --rank 4 --out runs/lfm-r4
python -m adaptation.lfm_lora.lfm_lora --steps 30 --rank 16 --out runs/lfm-r16
```

The script downloads model weights on first use. Multiple seeds and noisier held-out formats are needed before recommending a rank.
