# Healthy leaf extension

H17 adds healthy apple, corn, grape, potato and tomato to the original 12 crop–disease categories. PlantVillage has no healthy squash class. The model must assign a healthy squash leaf to another category, so the benchmark cannot assess healthy squash.

## Data and evaluation

* PlantVillage supplies 13,165 training, 2,324 validation and 3,755 test images. The original disease subset keeps the B0 split procedure. The five healthy classes add 3,369 training, 595 validation and 998 test images. Training excludes exact test matches and repeated hashes. Each retained hash belongs to one split. The official lab test set retains two duplicate pairs within healthy apple to preserve its original membership.
* The [PlantWild v1 dataset card](https://huggingface.co/datasets/Voxel51/PlantWild/blob/main/README.md) describes its crop-specific leaf categories as healthy references. This mapping is specific to PlantWild. The experiment does not assign healthy status to generic PlantDoc categories. Web labels have not been independently verified by experts.
* Of 253 PlantWild healthy test candidates, 17 triggered the perceptual filter against PlantDoc and 24 against PlantVillage. The filter also checks the 530 retained disease images and earlier retained healthy images. It uses SHA-256 equality and 64-bit dHash distance at most six. The [audit](../outputs/healthy17/healthy_audit.csv) records the first match. A flagged pair can be visually similar without being identical.
* The [field test](../outputs/healthy17/wild.csv) contains 212 healthy and 530 diseased images. All field data remains outside training and checkpoint selection. The [counts](../outputs/healthy17/counts.csv) show class imbalance, including only 102 healthy potato training examples.

## Model and metrics

The original B0 ResNet-18 encoder stays frozen in evaluation mode. The experiment caches the 512 pooled features after the same deterministic preprocessing. A new linear head learns all 17 classes from scratch using seed 42, three epochs, cross-entropy, Adam at 0.001 and batches of 32. The best lab validation macro-F1 selects the epoch. No temperature from the original classifier is reused.

The full score averages F1 over 17 labels. The matched comparison scores both models on the exact same diseased images, averaging F1 over the original 12 disease labels. Predicting healthy on a diseased image remains an error. Binary health metrics group each top prediction by its health status. A healthy leaf assigned to the wrong healthy crop counts as correct for binary status and incorrect for 17-class classification.

## Findings

[Epoch 3](../outputs/healthy17/epochs.csv) reached 92.23% lab validation macro-F1. On the full test sets, the model classified 3,535 of 3,755 lab images correctly (94.14% accuracy, 93.33% macro-F1) and 152 of 742 field images correctly (20.49% accuracy, 18.17% macro-F1).

| True status | Lab errors | Field errors |
| --- | ---: | ---: |
| Healthy called diseased | 5 / 998 | 193 / 212 |
| Diseased called healthy | 21 / 2,757 | 10 / 530 |

Among 212 healthy field images, H17 recognized 19 as healthy. Of those, 17 had the correct crop and two had the wrong crop. The model called 158 healthy images tomato late blight. It correctly identified no healthy potato or healthy tomato examples. The high binary disease recall of 98.11% reflects a tendency to call almost everything diseased. It cannot establish which disease is present. See [field predictions](../outputs/healthy17/PlantWild_predictions.csv) and [health status counts](../outputs/healthy17/health_status.csv).

On [matched disease subsets](../outputs/healthy17/results.csv), lab macro-F1 changed from 92.08% to 91.97%. Field macro-F1 changed from 21.91% to 22.16%, with just two additional correct predictions. This single training seed gives little evidence of a gain. Neither earlier temperature has been validated for this new head.

## Reproduction

Use the original B0 checkpoint and prediction exports, the PlantVillage colour archive and official split lists, and the [PlantWild evaluation inputs](PlantWild.md), including the reference hash index and cached disease images. From the project root run these commands in order.

```powershell
python scripts/healthy_download.py
python scripts/healthy_split.py
python scripts/healthy_features.py
python scripts/healthy_train.py
```

The feature cache under `data/features17/` is specific to this encoder, data and preprocessing. Use a fresh cache if any of these change. The local checkpoint `outputs/healthy17/resnet18_healthy17.pt` includes the full state, class order, selected epoch and validation macro-F1. It is excluded from Git alongside the original weights.
