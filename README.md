# Plant disease classification with classical machine learning

Can a classifier trained on lab images recognize the same 12 crop and disease categories in field photos?

## Run from this directory with Python 3.12

    python -m pip install -r requirements.txt
    python scripts/classical.py --download

The first run uses curl and downloads the full PlantVillage ZIP and the mapped PlantDoc classes under data/. An existing data/pilot.zip containing the checksum-matched 12-class files can replace the full ZIP in the main experiment. Use --archive to select another local ZIP with the same raw/color paths. Omit --download for subsequent offline runs. Alternatively open Plant_Disease_Domain_Gap.ipynb in Jupyter.

    python scripts/classical.py --download --wild
    python scripts/classical.py --download --healthy
    python -m unittest discover -s scripts

The optional runs use curl for PlantWild. The healthy study compares lab-only models on 17 classes using lab validation and evaluates on PlantVillage and PlantWild.

## Method

The saved village.csv and wild.csv manifests under outputs/healthy17 provide paths, labels and checksums. The main study filters them to the classes in outputs/class_mapping_counts.csv. PlantDoc training images are screened for exact overlap, label conflicts and near copies of field test images before stratified splitting.

Resize each image to 128 by 128 pixels. Calculate six RGB statistics, 24 colour histogram bins and 16 bins for horizontal and vertical brightness differences. Compare logistic regression with standardized features, a decision tree and a random forest. Fit each on lab data alone and on pooled lab and field training data. Use mean validation macro-F1 across domains for selection. Test the lab logistic baseline and the selected model.

Only outputs/classical contains current model results. Each run saves validation.csv, test.csv and confusion matrices. Scores are fractions. The existing reports, presentation, historical result folders and other output metrics describe the earlier study and must not be quoted for these classifiers. The original source remains available in Git history.

## Classical submission

- [Midterm report](docs/Classical_Midterm.pdf) covers related work, design, early measurements, challenges and the revision.
- [Final paper](docs/Classical_Final.pdf) and [IEEEtran source](docs/Classical_Final.tex) report the 12-class experiment. Compile from docs/ with the outputs/ folder alongside docs/.
- [Presentation](Presentation/Classical-ML.pptx) and [speaker script](Presentation/Classical-Script.md) use those same runs. Earlier materials without the Classical prefix are historical.

## Reading outputs/classical/main12

- validation.csv compares the six candidates and records same-domain training minus validation gaps. The train column uses the entire fitted sample for each model. The field fit gap is blank for models that never learned from field data.
- ablation.csv tests the two feature groups alone and together on validation. Forest importance charts show impurity reduction. Correlated measurements can share credit.
- test.csv contains held-out metrics, confidence, error counts and ten-bin expected calibration error. paired_gain.csv gives the class-stratified 95% interval on the difference between selected and baseline macro-F1. Multiply by 100 for percentage points.
- domain.csv compares each class across collections. The *_classes, *_errors and *_predictions tables give class support, ranked directional errors and individual decisions. Heatmaps show counts. Mistake panels show up to six highest-confidence errors and are omitted for a perfect classifier.
- The optional external and healthy runs are separate studies. No results for them are claimed in the paper.
