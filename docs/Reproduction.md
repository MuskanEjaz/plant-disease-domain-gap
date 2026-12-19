# Reproducing the results

Run commands from the repository root. Install the packages in [requirements.txt](../requirements.txt). Git and curl are needed for dataset downloads. The tracked tables and figures can be inspected without downloading any images. Paths in the original notebook exports reflect the machine that generated them.

## Local inputs

1. Run [Field Analysis](../Field_Analysis.ipynb) and extract its results into `error_analysis_results/`. Keep the generated `resnet18_baseline_repro.pt` and `logits.pt` locally.
2. Retain the [PlantVillage](https://huggingface.co/datasets/mohanty/PlantVillage) files `data.zip`, `splits/color_train.txt` and `splits/color_test.txt` under `data/PlantVillage_hf/`. Download the [PlantDoc ZIP](https://codeload.github.com/pratikkayal/PlantDoc-Dataset/zip/refs/heads/master) as `data/plantdoc_new.zip`. Keep both archives zipped.
3. Run the following scripts for calibration, the external benchmark and the healthy class extension. Keep the PlantWild files local and observe the [source dataset terms](https://huggingface.co/datasets/uqtwei2/PlantWild).

```bash
python scripts/field_temperature.py
python scripts/wild_download.py
python scripts/wild_references.py
python scripts/evaluate_wild.py
python scripts/healthy_download.py
python scripts/healthy_split.py
python scripts/healthy_features.py
python scripts/healthy_train.py
```

## Swin-T

The [Colab continuation notebook](../SwinT_Independent_Evaluation_Colab.ipynb) requires the team's private epoch-4 ZIP. To reproduce the experiment independently, use the local inputs above through `healthy_split.py` and download the [official ImageNet weights](https://download.pytorch.org/models/swin_t-704ceda3.pth) as `data/swin_t-704ceda3.pth`.

```bash
python scripts/swin_train.py
python scripts/swin_evaluate.py
```

The scripts use the original checkpoint if `outputs/part2/swin_t_joint.pt` is present. For a fresh seed-0 run, start with that path and `data/swin_resume.pt` absent. The local training script saves progress after every epoch. It writes to `outputs/swin_external/` so the archived [Colab results](../SwinT_seed0_results/replica/comparison.csv) remain separate. Exact values may vary across devices and library versions.
