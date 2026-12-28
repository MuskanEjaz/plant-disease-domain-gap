# What transfers from lab photographs to field images?
## Mid-semester progress report for the revised classical study

Muskan Ejaz, Zainab Hashmi and Juwairiya Haroon

### Problem and scope

A leaf photographed against a board has a different distribution of colours and edges from a leaf surrounded by plants. We ask whether a classifier with explicitly measured image features can identify the same crop and disease under both conditions. Each image receives one of twelve labels. A correct disease on the wrong crop is an error. The main study assumes a diseased leaf from the known classes.

### Prior work and research gap

Hughes and Salathé [1] made large-scale supervised experiments possible through controlled imaging. A held-out split from one collection can preserve the same camera and background. Mohanty et al. [2] reported a sharp drop on outside photographs. Their categories and metric differ from ours, so their scores motivate the comparison without defining our baseline.

Singh et al. [3] offered images from less controlled settings. Their experiments distinguished crops of leaves from full scenes. We retain whole scenes throughout to avoid adding a segmentation system or a second set of annotations. Noyan [4] obtained substantial predictive information from only eight background pixels in PlantVillage. This makes colour both useful and suspect. We explicitly compare it with texture.

Phadikar et al. [5] described rice symptoms using colour change, spot shape and position. We trade lesion localisation for a fixed feature vector computable on every photograph. Our texture measurements reflect contrast, without identifying lesions. Breiman [6] motivates averaging randomized trees to reduce the instability of a single partition. We can test whether that advantage survives a change of image source by keeping the features fixed.

### Preliminary evidence and data quality

Filtering the stored image manifests to six crops and twelve labels gives 9,796 training, 1,729 validation and 2,757 test images from PlantVillage. The smallest lab training class is tomato mosaic virus (261), while tomato bacterial spot has 1,437. A classifier always choosing bacterial spot would get 436 of 2,757 lab test cases right (15.81%) and only 9 of 99 field cases (9.09%). This count-based reference establishes the effect of prevalence before fitting visual models.

PlantDoc supplies 1,083 candidate training files. The earlier audit excluded twelve, including exact overlaps, four visual matches and two conflicting copies. The retained 856 training and 215 validation photos are separate from the 99 test images. The checksums and class counts in the saved manifests, split_counts.csv and mapping table are preliminary evidence independent of the previous classifiers. These counts alone cannot establish transfer performance.

### First fitted models

All 14,282 lab photographs matched their recorded SHA-256 checksums. We fitted the 46-feature models on 9,796 images and compared them on 1,729 validation examples. These are in-domain measurements. The field test remains outside this preliminary ranking.

| Model | Training macro-F1 | Validation macro-F1 | Difference in points |
|---|---:|---:|---:|
| Logistic regression | 86.89% | 85.27% | 1.62 |
| Decision tree | 89.54% | 72.82% | 16.72 |
| Random forest | 99.93% | 92.43% | 7.49 |

The single tree fit its training labels better than the linear classifier but performed worse on unseen photographs. This reversal and its 16.72-point gap suggest high variance. The ensemble recovered 19.61 validation points over the tree. This is a comparison of two configured estimators, since the minimum leaf size also differs. The next test asks whether either advantage travels across image sources.

### Method and course connections

1. Match crop and condition labels. Keep fixed splits and verify file hashes. Filter exact and conflicting copies and flag near matches using a 64-bit brightness comparison with at most six differing bits. Stratify by class with seed 42.
2. Resize to 128 by 128. Extract six RGB moments, three eight-bin HSV histograms and two eight-bin neighbouring intensity difference histograms. Normalize histogram counts by the number of pixels or adjacent pairs.
3. Fit standardized multinomial logistic regression as a linear baseline. Scaling uses training examples only. A depth-12 decision tree learns nonlinear thresholds with a depth limit to control variance. A 150-tree random forest averages randomized decisions and requires at least two examples per leaf.
4. Repeat each fit with field training photos included. Keep all training examples, so the lab still dominates. Compare colour alone and texture alone against all features in the forest. This is a controlled feature ablation.
5. Average the two validation macro-F1 scores with equal weight. Each class F1 is twice the number of true positives divided by twice true positives plus false positives and false negatives. Undefined scores contribute zero. Report the fixed baseline and the highest validation candidate on held-out data. Preserve predictions for paired comparisons.

### Challenges and responses

Identical images can have conflicting annotations. We discard conflicting training copies instead of choosing a label arbitrarily. A visual match is a screening flag and could reject two distinct scenes. A single missed example can change corn recall by 25 percentage points. Show support beside class scores and estimate paired differences by resampling within each class.

A large gap between training and validation F1 on the same domain suggests overfitting. Low scores on both may indicate weak features, label ambiguity or excessive constraints. A fall between domains alone does not diagnose overfitting. We inspect directional confusion counts and high-confidence mistakes and compare them against all errors before proposing causes.

### Revision to the original plan

We retained the lab-to-field question and replaced pretrained representations with directly computed features to fit the fundamental machine learning scope. Prior model results are excluded. We added a field training comparison to distinguish a change in data from a change in algorithm. The final phase evaluates the selected classifier and reports the errors even if the preferred hypothesis fails.

### References

1. D. Hughes and M. Salathé, [An open access repository of images on plant health](https://arxiv.org/abs/1511.08060), 2015.
2. S. Mohanty et al., [Using deep learning for image-based plant disease detection](https://doi.org/10.3389/fpls.2016.01419), 2016.
3. D. Singh et al., [PlantDoc](https://arxiv.org/abs/1911.10317), 2020.
4. M. A. Noyan, [Uncovering bias in the PlantVillage dataset](https://arxiv.org/abs/2206.04374), 2022.
5. S. Phadikar et al., [Rice diseases classification using feature selection and rule generation techniques](https://www.sciencedirect.com/science/article/pii/S016816991200258X), 2013.
6. L. Breiman, [Random forests](https://doi.org/10.1023/A:1010933404324), 2001.
