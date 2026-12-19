"""Offline integration check for Field_Analysis.ipynb using synthetic inputs."""
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

os.environ.update(MPLBACKEND="Agg", PDG_SMOKE="1")
cells = json.loads((Path(__file__).resolve().parents[1] / "Field_Analysis.ipynb").read_text(encoding="utf8"))["cells"]
sources = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
for source in sources:
    compile(source, "cell", "exec")


def run_cell(prefix):
    source, = [s for s in sources if s.startswith(prefix)]
    exec(source.replace("model = resnet18(weights=weights)", "model = resnet18(weights=None)"), globals())


if __name__ == "__main__":
    import torch
    import matplotlib.pyplot as plt
    torch.set_num_threads(2)
    original = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        try:
            os.chdir(directory)
            os.environ["PDG_ROOT"] = directory
            run_cell("import os, sys")
            class_map = {"a":"a","b":"b"}
            pd_test_paths = []
            for key in class_map:
                (ROOT/key).mkdir()
                path = ROOT/key/"test.jpg"
                Image.new("RGB",(250,250),"green").save(path)
                pd_test_paths.append(path)
            train_data = val_data = field_adapt = field_val = pd.DataFrame(
                dict(path=pd_test_paths,label=list(class_map)))
            audit_paths = {"PlantVillage test":pd_test_paths}
            for prefix in ["import torch", "test_frames =", "def calibration_rows", "def gradcam",
                           "def green_crop", "class Reverse", "import shutil"]:
                run_cell(prefix)
            assert len(metrics) == 4 and len(runs) == 4 and len(review) == 3
            assert all(0 <= e <= 100 for e in metrics.ECE_pp)
            v = torch.ones(1,requires_grad=True)
            Reverse.apply(v,0.1).sum().backward()
            assert torch.allclose(v.grad,torch.tensor([-0.1]))
            with ZipFile(bundle) as archive:
                assert {"calibration.csv","reliability.png","PlantDoc_wrong.png","PlantVillage_correct.png",
                        "dann.csv","crop.csv","resnet18_baseline_repro.pt"} <= set(archive.namelist())
            print("Synthetic checks passed")
        finally:
            plt.close("all")
            os.chdir(original)
