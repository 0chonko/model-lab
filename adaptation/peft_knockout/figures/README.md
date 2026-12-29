# Figures

All figures of the PEFT knockout: Qwen3-0.6B-Base, commonsense_170k, one RTX 3060 Ti, runs from 26 and 27 December 2026. Unless noted, they show one seed, with each method at its best learning rate. Labels such as `direct` (query and value weights trained directly) and `lora_mlp` (LoRA on the MLP layers) are entry names from [entries.json](../entries.json).

## Rounds and final check

| Figure | Shows |
| --- | --- |
| [round1](round1_curves.png), [round2](round2_curves.png), [round3](round3_curves.png), [round4](round4_curves.png) `_curves` | Loss on unseen questions over training |
| [round1](round1_loss_vs_rate.png), [round2](round2_loss_vs_rate.png), [round3](round3_loss_vs_rate.png), [round4](round4_loss_vs_rate.png) `_loss_vs_rate` | Loss at the end of the round against learning rate |
| [behaviour_seeds](behaviour_seeds.png) | Final check, all 8 seeds: LoRA, and the difference to LoRA for SHiRA and LoRA on MLP layers |
| [final_check](final_check.png) | Final check, SHiRA only; [results.png](../results.png) has both entries |

## Learning

| Figure | Shows |
| --- | --- |
| [two-phases](two-phases.png) | Loss on the fixed words against the answer itself, and unseen loss of all methods but DeLoRA |
| [behaviour_phases](behaviour_phases.png) | Training loss, unseen loss and accuracy of every entry |
| [behaviour_learning](behaviour_learning.png) | Loss against LoRA's, and the size of each method's own gradient |
| [size-vs-loss](size-vs-loss.png) | Trained parameters against loss at steps 100 and 500, without DeLoRA |
| [architecture_costs](architecture_costs.png) | Trained parameters, time per step, memory, and parameters against loss |

## Weight changes

There is no reference for how much two LoRA seeds overlap, so low overlap does not show that methods find different solutions.

| Figure | Shows |
| --- | --- |
| [overlap](overlap.png) | Overlap between methods at step 100, in the weights and on real text |
| [behaviour_similarity](behaviour_similarity.png) | Overlap in the weights at steps 100, 500 and 1,500 |
| [architecture_on_text](architecture_on_text.png) | Size and overlap of the changes on real text; Lily's values are approximate |
| [behaviour_directions](behaviour_directions.png) | How many directions each change is spread over |
| [behaviour_layers](behaviour_layers.png) | Which layers change most |
| [architecture_base](architecture_base.png) | Where the change lies relative to the model's own weights |
| [architecture_parts](architecture_parts.png) | Trained and fixed parts of every method, to scale |

## Gradients

| Figure | Shows |
| --- | --- |
| [adapters](adapters.png) | First-step gradient match and loss of every method |
| [start_match](start_match.png) | First-step match with the full gradient |
| [match_over_steps](match_over_steps.png) | Match of the weight change with the untrained model's gradient, every saved run |
| [gradient_rounds](gradient_rounds.png) | Match by layer at every stage a method reached |
| [gradient_all_runs](gradient_all_runs.png) | Size of the change against match and loss, every learning rate, without LoRA on MLP layers |
| [gradient_full](gradient_full.png) | The untrained model's gradient in every layer |
| [gradient_coverage](gradient_coverage.png), [gradient_maps](gradient_maps.png) | How much of that gradient each rank can cover |

## Survey of published methods

Collected up to 23 December 2026. The numbers come from [PEFT's benchmark](https://github.com/huggingface/peft/tree/main/method_comparison) and published papers, not from these runs.

| Figure | Shows |
| --- | --- |
| [survey-strengths](survey-strengths.svg) | What 50 methods with comparable results are good at |
| [survey-strengths-full](survey-strengths-full.svg) | The same, with accuracy against training memory |
| [survey-atlas](survey-atlas.svg) | Drawings of 336 methods |
| [methods/](methods/) | LoRA and the 21 methods run here, one drawing each |
