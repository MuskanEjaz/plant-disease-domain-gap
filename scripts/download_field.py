"""Download only the mapped PlantDoc classes with portable local filenames."""
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


def retrieve(folder, mapping):
    url = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/git/trees/master?recursive=1"
    tree = json.loads(subprocess.check_output(["curl", "-fsSL", "--retry", "3", url]))
    rows = [r for r in tree["tree"] if r["type"] == "blob" and
            len(r["path"].split("/")) == 3 and r["path"].split("/")[1] in mapping
            and Path(r["path"]).suffix.lower() in {".jpg",".jpeg",".bmp",".png",".webp"}]
    if len(rows) != 1182:
        raise ValueError("PlantDoc source changed. Review class counts before training.")

    used = set()
    def local_path(row):
        split, label, name = row["path"].split("/")
        safe = name.translate(str.maketrans({c:"_" for c in '?*|<>:"'}))
        if len(safe) > 120 or (split,label,safe.casefold()) in used:
            safe = hashlib.sha256(name.encode()).hexdigest() + Path(name).suffix
        used.add((split,label,safe.casefold()))
        return folder / split / label / safe

    def fetch(pair):
        row, dest = pair
        dest.parent.mkdir(parents=True, exist_ok=True)
        def verified():
            if not dest.is_file() or dest.stat().st_size != row["size"]:
                return False
            header = f"blob {row['size']}".encode() + bytes(1)
            return hashlib.sha1(header + dest.read_bytes()).hexdigest() == row["sha"]
        if not verified():
            src = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master/"
            subprocess.run(["curl", "-fsSL", "--retry", "3", src+quote(row["path"]), "-o", str(dest)], check=True)
            if not verified():
                raise ValueError(f"Download verification failed for {name}")
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch,[(row, local_path(row)) for row in rows]))
    (folder / "source.json").write_text(json.dumps(tree), encoding="utf8")
