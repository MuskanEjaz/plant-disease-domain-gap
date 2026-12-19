# Field analysis and experiment checklist

## 1. Setup and reproduction

Upload [Field_Analysis.ipynb](../Field_Analysis.ipynb) to Google Colab. Run all cells in order in a fresh runtime. The notebook includes the mapping and audit from the experiments notebook. It uses CPU for B0 and downloads a ZIP at the end. The checkpoint is available earlier in `outputs/error_analysis/resnet18_baseline_repro.pt`. Locally this notebook defaults to `./data` and supports `PDG_ROOT`. Use an empty output folder for each full run to avoid including older files in the ZIP.

The [previous B0 run](../outputs/b0_repro_test_scores.csv) selected epoch 3. Accuracy and macro-F1 were 92.46% and 92.08% on 2,757 lab images, 33.33% and 34.89% on 99 field images. The new notebook checks these rounded scores after loading the checkpoint. The [Colab run](../error_analysis_results/b0_epoch_log.csv) selected epoch 3 with validation macro-F1 of 92.41%. All 99 PlantDoc labels and predictions match the previous export. The checkpoint and logits are local files excluded by Git.

## 2. Audit

The [saved counts](../outputs/run_info.json) and [split table](../outputs/split_counts.csv) give 9,796 lab training and 1,729 validation images after three train/test overlaps and five within-pool copies were removed. The field audit starts with 1,083 files and 1,082 unique SHA-256 hashes. Six overlap source or test images. Four more match field test images perceptually. The [conflict log](../error_analysis_results/conflicting_groups.csv) confirms the remaining exclusion. Potato early blight 18028_1.jpg and potato late blight 24064_1.jpg share one SHA-256 hash. Removing both accounts for one redundant copy and one conflicting unique hash.

All four [image pairs](../outputs/fig_near_duplicates.png) show matching leaf outlines, markings and backgrounds. All have [dHash distance zero](../outputs/near_duplicates.csv). The second and fourth pairs change crop from tomato in training to potato in testing for late and early blight respectively. The images establish a disagreement, not which label is correct. The retained 1,071 images split into 856 adaptation and 215 validation images. The new class mapping and split tables match the earlier exports exactly.

## 3. Field errors

The [saved baseline predictions](../outputs/plantdoc_test_predictions.csv) contain 33 correct answers and 66 errors. Of 58 tomato late blight predictions, 10 were correct. That single predicted category accounts for 48 of 66 mistakes (72.7%). The [ranked confusion pairs](../outputs/b0_confusions.csv) include nine tomato mosaic virus images, seven potato late blight images and six each of potato and tomato early blight assigned to tomato late blight.

Inspect crop confusion separately from disease confusion. Potato late blight predicted as tomato late blight preserves the disease name. Tomato mosaic virus predicted as tomato late blight changes disease within a crop. Lesion similarity, clutter and lost leaf context are hypotheses to investigate with the paired views. Hard labels alone cannot distinguish them.

## 4. Visual review

The notebook exports up to three high-confidence examples with distinct true classes for each of correct lab, correct field and incorrect field predictions. The [completed visual review](../outputs/gradcam_review.csv) records the strongest regions for all nine images. Maps are normalized separately and the selected examples cannot estimate population frequencies. In the [lab examples](../error_analysis_results/PlantVillage_correct.png) and [correct field examples](../error_analysis_results/PlantDoc_correct.png), highlighted regions overlap visible damage, often spanning adjacent intact tissue as well.

In the [incorrect field examples](../error_analysis_results/PlantDoc_wrong.png), the apple scab and potato late blight maps also overlap damage. The potato image has a conflicting tomato-labelled near duplicate in the excluded training set. Treat the crop identity cautiously. The tomato leaf mold example BIGSD.jpg shows a document crop with the strongest response on a greenhouse. It received 99.21% confidence for tomato late blight. Flag it for independent label and image review while retaining all 99 benchmark images. These examples give no basis for attributing all errors to background reliance.

## 5. Confidence

The notebook fits temperature on lab validation logits only. Read `calibration.csv` for accuracy, macro-F1, mean confidence, negative log likelihood and ten-bin ECE before and after scaling. Compare the change in field ECE against lab ECE. Check counts in `bins.csv` before interpreting sparse points on `reliability.png`. Confidence is stored as a fraction in the per-image exports. Accuracy and F1 should remain unchanged. The 99 field images provide limited precision.

Recomputing ten-bin ECE from the saved logits confirmed the [export](../error_analysis_results/calibration.csv). Temperature 0.7003 sharpened predictions. Lab ECE fell from 5.38 to 0.92 points, while field ECE rose from 40.52 to 49.71. Negative log likelihood followed the same pattern, moving from 0.252 to 0.223 in the lab and from 3.593 to 4.858 in the field. The follow-up fitted a field temperature of 3.5879335693 using the 215 labelled validation images. The [held-out comparison](../outputs/field_calibration/comparison.csv) shows that field ECE fell to 11.04 points and field negative log likelihood to 2.162. The same temperature reduced lab confidence to 40.60% despite 92.46% accuracy. Separate temperatures are appropriate when the domain is known. Even on PlantDoc the remaining error is material. For example, the [30-40% bin](../outputs/field_calibration/bins.csv) contains 19 images with mean confidence 34.48% and accuracy 15.79%.

### Reproduce the field fit

Run `python scripts/field_temperature.py` with the original Colab exports in `error_analysis_results/` and the [PlantDoc archive](https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master) at `data/plantdoc_new.zip`. The original logits omit field validation. The script reconstructs the pool in SHA-256 order, checks the six exact overlaps, uses the recorded conflicting group and four near-duplicate exclusions, and repeats the stratified 80/20 split with seed 42. The [validation manifest](../outputs/field_calibration/validation.csv) records the selected hashes and paths. Class counts match the original split. The original export had no per-image validation manifest for a direct membership comparison.

The frozen epoch-3 checkpoint uses the original ResNet-18 preprocessing. The script minimizes validation cross-entropy over temperatures from 0.05 to 20 and applies softmax to logits divided by the fitted temperature. No test labels are used to fit it. The two test sets use the original saved logits. Ten equal-width bins measure top-label ECE. Updated notebook runs also export field validation logits and paths, allowing the script to skip reconstruction. See [field predictions](../outputs/field_calibration/PlantDoc.csv), [lab predictions](../outputs/field_calibration/PlantVillage.csv) and [reliability plots](../outputs/field_calibration/reliability.png).

## 6. Further experiments

* Compare the fixed excess-green crop against B0 on both domains in `crop.csv`. Review brown lesions and scenes with multiple plants for failures.
* Compare the [DANN](https://jmlr.org/papers/v17/15-239.html) projection against its matched zero-reversal control in `dann.csv` over seeds 0, 1 and 2. The encoder stays frozen. Only the projection receives reversed gradients. Field labels play no role in the loss. Both runs completed. [Cropping](../error_analysis_results/crop.csv) cost 1.82 field and 3.68 lab macro-F1 points. [DANN](../error_analysis_results/dann.csv) changed field macro-F1 by -1.83, -2.48 and +4.04 points relative to the matched control across seeds. The mean difference was -0.09 points. Lab macro-F1 averaged 94.15% for each method. The result applies to this frozen-encoder setup.
* [PlantWild v1](https://huggingface.co/datasets/Voxel51/PlantWild/blob/main/README.md) is a candidate external evaluation pool with 18,542 images across 89 classes. Verify crop and disease mappings, source URLs, exact and perceptual overlaps with both existing datasets before claiming independence. Report retained test counts and evaluate the fixed checkpoint on supported classes only. No external score is available yet.
* The downloaded PlantVillage colour split lists contain healthy apple (1,359 train / 286 test), corn (912 / 250), grape (323 / 100), potato (120 / 32) and tomato (1,261 / 330). Squash has no healthy entry. These are pre-audit counts. A 17-class experiment needs explicit healthy field labels and a new head. Generic crop names alone do not establish health. Keep the original 12-class benchmark separate.

Run `python scripts/check_field_analysis.py` for an offline synthetic check of the model and analysis cells. It bypasses dataset download and audit and uses random weights. Its scores have no scientific meaning.
