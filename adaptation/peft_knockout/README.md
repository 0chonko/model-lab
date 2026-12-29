# PEFT methods against a tuned LoRA

## Motivation

Does another PEFT method learn a task faster than LoRA, meaning a lower loss on unseen questions after the same number of training steps? Here none was shown to. That does not prove LoRA is best: most methods were dropped after one seed. [Full write-up](https://blog.0chonko.dev/blog/can-another-peft-method-beat-lora/).

## Setup

Qwen3-0.6B-Base (bf16, float32 adapters), multiple-choice commonsense_170k, adapters on the query and value projections, batch 16, AdamW. Only the learning rate was tuned, over the same kind of grid for every method and LoRA. Runs were made on 26 and 27 December 2026 on one RTX 3060 Ti (8 GB) with torch 2.16.0 and transformers 5.27.1.

Rounds end at 100, 500, 1,500 and 5,000 steps. The best entries continue. The final check repeats the comparison on 8 new seeds and 1,000 other questions.

## Result

| Against LoRA, step 1,500, 8 seeds | Loss difference (95% interval) | Accuracy difference, points |
| --- | --- | --- |
| SHiRA | +0.011 (−0.003 to +0.025) | −0.6 (−1.8 to +0.6) |
| LoRA on MLP layers | −0.0075 (−0.017 to +0.002) | +0.8 (+0.2 to +1.4) |

SHiRA was added to the final check after seeing the round results, so its row is exploratory.

![Loss difference from LoRA for all entries at step 100, and per seed for the two entries in the final check](results.png)

## Files

| File | Content |
| --- | --- |
| [analyze.py](analyze.py) | Rebuilds the rounds and the final check from the CSVs |
| [knockout.py](knockout.py) | Trains one entry |
| [entries.json](entries.json) | Adapter settings for the 24 entries |
| [results/knockout.csv](results/knockout.csv) | Selection rounds, plus DeLoRA at lower strength |
| [results/final.csv](results/final.csv) | Final check, 8 seeds |
| [results/repeat.csv](results/repeat.csv) | Partial repeat of step 100, stopped early |
| [figures/](figures/) | All figures of the study, with an index |

## Reproduce

The tables need only Python:

```sh
python adaptation/peft_knockout/analyze.py
```

Training also needs a GPU and PEFT at [`ffbece50`](https://github.com/huggingface/peft/commit/ffbece50):

```sh
python -m pip install "peft @ git+https://github.com/huggingface/peft@ffbece50" transformers==5.27.1 datasets==5.2.0
python adaptation/peft_knockout/knockout.py --entry lora --lr 1e-4 --steps 100 --out runs/lora.json
```

## Limits

- One small model, one task, one seed until the final check.
- `knockout.py` is a shortened version of the code that made the CSVs. It builds the same data split and trained parameter counts, and LoRA's first training loss matches on CPU (2.4530 against 2.4522). It has not been rerun on a GPU. It trains from step 0 and does not resume.
- The recorded runs used PEFT with unmerged quantization patches on top of `ffbece50`. They touch the code of DeLoRA, GraLoRA, HRA and WaveFT. Nothing here was quantized, but these four have not been rerun on the unpatched commit.
- The weight-overlap and gradient analyses are included only as [figures](figures/), without their code or data.
