"""Download only mapped PlantWild v1 test images from the pinned Voxel51 mirror."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import quote
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs" / "plantwild"
REV = "f5da97ced2002670c0e7577a57e320b4d6ec332e"
URL = "https://huggingface.co/datasets/Voxel51/PlantWild/resolve/" + REV + "/"
MAPPING = {
    "apple scab":"Apple___Apple_scab",
    "corn gray leaf spot":"Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "grape black rot":"Grape___Black_rot",
    "potato early blight":"Potato___Early_blight",
    "potato late blight":"Potato___Late_blight",
    "squash powdery mildew":"Squash___Powdery_mildew",
    "tomato bacterial leaf spot":"Tomato___Bacterial_spot",
    "tomato early blight":"Tomato___Early_blight",
    "tomato late blight":"Tomato___Late_blight",
    "tomato leaf mold":"Tomato___Leaf_Mold",
    "tomato mosaic virus":"Tomato___Tomato_mosaic_virus",
    "tomato septoria leaf spot":"Tomato___Septoria_leaf_spot",
}


def download(path):
    assert re.fullmatch(r"data/data_\d+/[\w. ()-]+\.jpg|samples\.json",path), path
    dst = DATA / ("wild_samples.json" if path == "samples.json" else "wild/"+path)
    if dst.exists():
        return dst
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp = dst.with_suffix(".part")
    result = subprocess.run(["curl","-fsSL","--retry","3","--max-time","120",URL+quote(path),"-o",str(tmp)])
    if result.returncode:
        raise RuntimeError(path)
    if path.endswith(".jpg"):
        with Image.open(tmp) as im:
            im.verify()
    tmp.replace(dst)
    return dst


def candidates():
    rows = []
    for item in json.loads(download("samples.json").read_bytes())["samples"]:
        label = item["ground_truth"]["label"]
        if item["dataset_version"]=="v1" and item["split"]=="test" and label in MAPPING:
            rows.append(dict(path=item["filepath"],original=label,label=MAPPING[label],url=item.get("source_url") or ""))
    assert len(rows)==len({r["path"] for r in rows})
    assert {r["original"] for r in rows} == set(MAPPING)
    return sorted(rows,key=lambda r:r["path"])


if __name__ == "__main__":
    rows = candidates()
    print(len(rows),flush=True)
    with ThreadPoolExecutor(6) as pool:
        jobs = [pool.submit(download,row["path"]) for row in rows]
        failures = [j.exception() for j in jobs if j.exception()]
        if failures:
            raise RuntimeError(failures)
