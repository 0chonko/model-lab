# Figures

LoRA on LFM2 and LFM3 for splitting catalog text, trained on one RTX 3060 Ti. Each configuration was run once.

## Corrected evaluation, 116 rows

93 clean rows and 23 reconstructed catalogs, with no row shared with training. [Write-up](https://blog.0chonko.dev/blog/teaching-a-700m-model-to-cut-catalogs-lora-on-an-8gb-gpu/).

| Figure | Shows |
| --- | --- |
| [performance-116](performance-116.svg) | Exact match and span F1 of a CPU tagger and two adapters |
| [paired-116](paired-116.svg) | Rows won and lost between the two adapters at step 1505 |
| [length-116](length-116.svg) | Sequence lengths, and how many rows exceed the 4,096-token training cap |
| [training-1505](training-1505.svg) | Logged training loss of both adapters |

## Earlier runs, 93 rows

**The evaluation leaked.** All 93 rows were in the prepared training file of the mixed clean and long run (`clean-long`, `clean + r3132`), so its scores do not estimate performance on unseen rows. The write-up also found that the original LFM2-700M adapters did not train the MLP projections named in their settings, because the layer names did not match.

| Figure | Shows |
| --- | --- |
| [exact-per-epoch](exact-per-epoch.svg) | Exact match per checkpoint for six runs |
| [lora-splitter-checkpoints](lora-splitter-checkpoints.svg) | Exact match and span F1 by checkpoint and by span count |
| [panels/](panels/) | Training loss, token accuracy, entropy and gradient norm, one chart each; [together](../training-metrics.svg) |

## Diagram

[split-then-classify](split-then-classify.svg): the splitter followed by a planned classifier. Illustrative, not measured.
