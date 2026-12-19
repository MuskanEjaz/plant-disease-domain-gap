# External evaluation on PlantWild v1

The evaluation uses the [PlantWild dataset](https://huggingface.co/datasets/uqtwei2/PlantWild) via the [Voxel51 mirror](https://huggingface.co/datasets/Voxel51/PlantWild/tree/f5da97ced2002670c0e7577a57e320b4d6ec332e). The mirror supplies v1 split tags and source pages. Images stay local. The repository exports annotations, predictions and aggregate results.

## Protocol

1. Select only v1 test images matching the pilot by crop and disease. The [mapping](../scripts/wild_download.py) includes tomato bacterial leaf spot as tomato bacterial spot and corn gray leaf spot as the PlantVillage Cercospora class. No generic leaf labels or healthy classes enter the benchmark. All 12 output classes remain available.
2. Compare each of the 607 candidates with all 54,305 PlantVillage colour images and 2,579 PlantDoc images. Remove exact SHA-256 matches and 64-bit dHash matches at Hamming distance six or less. Check surviving images against earlier retained PlantWild images in lexicographic path order. The [audit](../outputs/plantwild/audit.csv) records the first flagged reference for each exclusion. This conservative filter can miss crops or rotations and can exclude similar but distinct scenes.
3. Load the original epoch-3 ResNet-18 and apply the same ImageNet preprocessing. Keep the classifier frozen. Apply the previously fitted temperatures from the [calibration comparison](../outputs/field_calibration/comparison.csv) without fitting anything on PlantWild. Report accuracy, macro-F1, mean top-class confidence, ten-bin ECE and negative log likelihood. Temperature changes confidence only.
4. Repeat scoring with the first retained path per normalized source URL. The split contains web images, so different URLs may still represent the same photograph or plant. This checks repeated pages without claiming complete independence. The 95% intervals use 10,000 within-class bootstrap draws with seed 42. These intervals condition on class counts and the fixed checkpoint and do not model dependence between photos.

## Findings

The [screening log](../outputs/plantwild/audit.csv) accounts for all 607 candidates. Twelve matched PlantDoc byte for byte. The perceptual filter flagged 35 more against PlantDoc and 23 against PlantVillage. Within PlantWild, two exact and five perceptual matches were also excluded. These 77 exclusions left 530 test images from 512 distinct normalized URLs. A perceptual match is a screening flag, not proof of identity.

The [primary results](../outputs/plantwild/comparison.csv) were 25.09% accuracy and 21.91% macro-F1. Restricting evaluation to one photo per source page gave 24.61% and 21.61% respectively. See the [bootstrap intervals](../outputs/plantwild/intervals.csv), [prediction ledger](../outputs/plantwild/predictions.csv) and [reliability bins](../outputs/plantwild/bins.csv).

The [confusion matrix](../outputs/plantwild/confusion.png) shows the same tendency toward tomato late blight observed on PlantDoc. B0 caught 48 of 54 true cases but made 273 false positives for this class. It correctly identified none of the 122 photos of tomato bacterial spot, leaf mold or mosaic virus. Corn gray leaf spot had the strongest [class F1](../outputs/plantwild/per_class.csv) at 78.69%.

PlantDoc calibration reduced ECE from 45.39 to 5.49 points and negative log likelihood from 3.964 to 2.311. Lab calibration increased ECE to 54.48 points. The improvement in average calibration does not establish reliability for individual diseases. This experiment measures the frozen baseline only. Web search imagery may include different plant parts or image formats, and image hashing cannot establish that every source is independent.

## Swin-T reproduction

The original P2 weights were unavailable. A separate run of the 12-class joint fine-tuning protocol started locally and continued in Colab after epoch 4. The [training history](../SwinT_seed0_results/epochs.csv) selected epoch 9, with validation macro-F1 of 99.25% on PlantVillage and 71.94% on PlantDoc. PlantWild labels were excluded from model selection and calibration. The completed local checkpoint is `SwinT_seed0_results/swin_t_seed0.pt`. The earlier local checkpoint in `outputs/swin_external/` covers only the interrupted run.

| Domain | Plain macro-F1 | Flip macro-F1 | Flip ECE, raw | Flip ECE, lab fit | Flip ECE, field fit |
| --- | ---: | ---: | ---: | ---: | ---: |
| PlantVillage | 99.17% | 99.07% | 8.90 | 0.46 | 10.97 |
| PlantDoc | 64.52% | 66.84% | 9.60 | 23.64 | 10.36 |
| PlantWild | 59.83% | 59.52% | 6.61 | 24.92 | 4.18 |

Flip averaging combines original and horizontally flipped probabilities. The lab and field fits scale the log of those averaged probabilities using temperatures 0.4664 and 1.0558 respectively. On PlantWild the field fit reduced negative log likelihood from 1.274 to 1.269. On PlantDoc it increased from 0.923 to 0.927. Calibration effects depend on the target dataset. See the [full comparison](../SwinT_seed0_results/replica/comparison.csv).

Of the [530 matched predictions](../SwinT_seed0_results/replica/predictions.csv), flip-averaged Swin-T corrected 217 B0 mistakes and missed 35 cases B0 got right. The paired gains were 34.34 points in accuracy and 37.60 points in macro-F1. The [intervals](../SwinT_seed0_results/replica/paired_gain_ci.csv) resample the same images for both models within each true class. They exclude variation across training seeds. Swin-T used 856 labelled field training images while B0 used none, so these gains cannot be attributed solely to architecture.

![PlantWild class F1 comparison](../outputs/plantwild/swin_class_comparison.png)

Tomato bacterial spot remained the weakest class at 31.58% F1, with 12 of 48 images correctly classified. Corn gray leaf spot reached 95.89% F1. The [data behind the figure](../outputs/plantwild/swin_class_comparison.csv) use the same class counts for both models.

## Reproduction

From the repository root, install the project requirements and ensure `curl.exe` is on the Windows path. Keep the original checkpoint at `error_analysis_results/resnet18_baseline_repro.pt`, the PlantVillage ZIP at `data/PlantVillage_hf/data.zip` and the PlantDoc ZIP at `data/plantdoc_new.zip`. Run the following commands in order.

```powershell
python scripts/wild_download.py
python scripts/wild_references.py
python scripts/evaluate_wild.py
```

The scripts cache downloads and reference hashes under `data/`. Results go to [outputs/plantwild](../outputs/plantwild/). Raw predictions are the primary comparison with B0. Field scaling uses prior labelled PlantDoc validation data and is reported separately.
