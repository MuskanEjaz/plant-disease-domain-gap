"""Build a reference index from original project images without extracting the ZIPs."""
import csv
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from PIL import Image

DATA = Path(__file__).resolve().parents[1] / "data"


def fingerprint(raw):
    with Image.open(BytesIO(raw)) as image:
        pixels = image.convert("L").resize((9,8), Image.Resampling.BILINEAR).tobytes()
    bits = sum((pixels[i+1] > pixels[i]) << j for j,i in
               enumerate(i for i in range(72) if i % 9 != 8))
    return sha256(raw).hexdigest(), bits


if __name__ == "__main__":
    with (DATA/"references.tmp").open("w",newline="",encoding="utf8") as out:
        writer = csv.writer(out)
        for dataset, archive in [("PlantDoc","plantdoc_new.zip"),("PlantVillage","PlantVillage_hf/data.zip")]:
            count = 0
            with ZipFile(DATA/archive) as z:
                for name in z.namelist():
                    if dataset == "PlantVillage" and not name.startswith("raw/color/"):
                        continue
                    if Path(name).suffix.lower() in {".jpg",".jpeg",".png",".bmp",".webp"}:
                        writer.writerow([dataset,name,*fingerprint(z.read(name))])
                        count += 1
            print(dataset,count,flush=True)
    (DATA/"references.tmp").replace(DATA/"references.csv")
