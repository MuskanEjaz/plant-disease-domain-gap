# Submission guide

The revised work uses only computed image measurements and classical classifiers. Use the files named Classical. Earlier materials and the old public presentation describe a different experiment.

| Assessment item | Evidence |
|---|---|
| Midterm introduction and survey | Classical_Midterm.pdf page 1 connects six sources to the research question. |
| Preliminary progress | Page 1 records the data audit and three lab fits. |
| Course concepts, challenges and revisions | Page 2 covers stratification, scaling, model variance, error metrics, conflicting annotations and revision of the feature extractor. |
| Final format | Classical_Final.pdf uses IEEEtran conference on A4. Pages 1–6 contain the study and page 7 contains references. |
| Abstract and problem | Abstract and Sections I–II on page 1. |
| Original contribution | Sections III–V compare training domains and refit the forest with different feature groups. The algorithms themselves are established. |
| Experimental results | Tables II–IV show candidate selection, ablation and held-out comparison. |
| Error analysis | Section VI, Table V and Figures 4–5 show actual errors. Section V compares fit and importance. |
| Limitations and next steps | Sections VII–VIII distinguish the observed gains from practical reliability. |
| In-class presentation | Nine slides, three technical speakers, 7:30 target plus a 30-second buffer. Rehearse with a timer. |

## Finding the evidence during questions

Open scripts/classical.py and scripts/diagnostics.py alongside the notebook. The source functions and CSV files below are sufficient to trace the slides. Within outputs/classical/main12, all metrics are fractions before display rounding.

- Slides 1–2 use outputs/fig_domain_examples.png, manifests and field_splits. The field training count excludes validation and test examples.
- Slide 3 uses features and models. Six RGB moments plus 24 HSV bins plus 16 texture bins give 46 inputs.
- Slides 4–5 use evaluate and validation.csv. For mixed runs, lab_fit_gap and field_fit_gap use only the corresponding training subset.
- Slide 6 uses ablation.csv and mixed_forest_importance.csv. The highest field-only ablation result was exploratory. Selection used both validation domains and all features.
- Slide 7 uses test.csv and paired_gain.csv. Subtract unrounded scores before converting to percentage points. The paired interval measures test sampling variation for these fitted models.
- Slide 8 uses diagnose, mixed_forest_PlantDoc_classes.csv, the heatmap and predictions. Sum the tomato late blight column for 32 calls. Only three are on the diagonal.
- Slide 9 uses domain.csv and test.csv. A gap of 76.47 points remains. A test of unknown or healthy cases is future work in this paper.

No instructor submission, contact with the class representative, live rehearsal or public-site replacement has been performed.
