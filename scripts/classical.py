"""Classical plant classification. Run from the project root."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from wild_references import fingerprint
from diagnostics import compare, diagnose, forest_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
ARCHIVE = DATA / "PlantVillage_hf/data.zip"
DOC = DATA / "PlantDoc"
MAPPING = dict(pd.read_csv(OUT / "class_mapping_counts.csv").iloc[:, :2].values)


def features(raw):
    """24 HSV histogram bins, six RGB statistics and 16 texture bins."""
    with Image.open(BytesIO(raw)) as image:
        image = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(image, dtype=float) / 255
    hsv = np.asarray(image.convert("HSV"))
    gray = np.asarray(image.convert("L"), dtype=float)
    hist = [np.bincount(channel.ravel() // 32, minlength=8) / gray.size
            for channel in hsv.transpose(2, 0, 1)]
    for axis in (0, 1):
        delta = np.abs(np.diff(gray, axis=axis))
        hist.append(np.histogram(delta, bins=[0, 2, 4, 8, 16, 32, 64, 128, 256])[0] / delta.size)
    return np.concatenate([rgb.mean((0, 1)), rgb.std((0, 1)), *hist])


def manifests(healthy=False):
    folder = OUT / "healthy17"
    lab = pd.read_csv(folder / "village.csv")
    wild = pd.read_csv(folder / "wild.csv")
    if not healthy:
        lab = lab[lab.label.isin(MAPPING.values())]
        wild = wild[wild.label.isin(MAPPING.values())]
    if lab.groupby("sha256").split.nunique().max() != 1 or set(lab.sha256) & set(wild.sha256):
        raise ValueError("Overlap between image splits")
    return lab, wild


def field_splits(exclude):
    rows = []
    for split in ("train", "test"):
        for folder, label in MAPPING.items():
            for path in sorted((DOC / split / folder).iterdir()):
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    digest, bits = fingerprint(path.read_bytes())
                    rows.append((path, label, digest, bits, split))
    df = pd.DataFrame(rows, columns=["path", "label", "sha256", "bits", "split"])
    test = df[df.split == "test"]
    pool = df[df.split == "train"]
    pool = pool[~pool.sha256.isin(exclude | set(test.sha256))]
    # Discard all conflicting copies before retaining one image per hash.
    pool = pool[pool.groupby("sha256").label.transform("nunique") == 1]
    pool = pool.drop_duplicates("sha256").sort_values("sha256")
    refs = list(test.bits)
    pool = pool[pool.bits.map(lambda b: all((int(b) ^ int(t)).bit_count() > 6 for t in refs))]
    train, val = train_test_split(pool, test_size=.2, stratify=pool.label, random_state=42)
    return train, val, test


def extract(frame, read):
    vectors = []
    for row in frame.itertuples():
        raw = read(row.path)
        if sha256(raw).hexdigest() != row.sha256:
            raise ValueError(f"Image differs from manifest: {row.path}")
        vectors.append(features(raw))
    return np.stack(vectors), frame.label.to_numpy()


def models():
    return {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "tree": DecisionTreeClassifier(max_depth=12, random_state=42),
        "forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=2,
                                         random_state=42, n_jobs=-1),
    }


def evaluate(lab, field, external, dest, images=None):
    dest.mkdir(exist_ok=True, parents=True)
    labels = np.unique(lab[0][1])
    validations = {}
    fitted = {}
    ablation = []
    for mode in ("lab", "mixed") if field else ("lab",):
        x, y = lab[0]
        if mode == "mixed":
            x = np.vstack([x, field[0][0]])
            y = np.concatenate([y, field[0][1]])
        for name, model in models().items():
            key = mode + "_" + name
            fitted[key] = model.fit(x, y)
            if name == "forest":
                forest_report(model, dest, key)
                for family, cols in [("colour", slice(0,30)), ("texture", slice(30,None)), ("both", slice(None))]:
                    sub = model if family == "both" else models()["forest"].fit(x[:, cols], y)
                    for domain, splits in [("lab", lab), ("field", field)]:
                        if splits:
                            vx, vy = splits[1]
                            ablation.append([mode, family, domain, f1_score(vy, sub.predict(vx[:, cols]),
                                             labels=labels, average="macro", zero_division=0)])
            scores = {}
            for domain, splits in [("lab", lab), ("field", field)]:
                if splits:
                    vx, vy = splits[1]
                    scores[domain] = f1_score(vy, model.predict(vx), labels=labels,
                                              average="macro", zero_division=0)
            validations[key] = dict(scores, mean=np.mean(list(scores.values())),
                                    train=f1_score(y, model.predict(x), average="macro"))
            for domain, splits in [("lab",lab), ("field",field)]:
                if splits and (mode == "mixed" or domain == "lab"):
                    tx, ty = splits[0]
                    validations[key][domain+"_fit_gap"] = f1_score(ty, model.predict(tx),average="macro")-scores[domain]
    pd.DataFrame(ablation,columns=["mode","features","domain","f1"]).to_csv(dest/"ablation.csv",index=False)
    table = pd.DataFrame.from_dict(validations, orient="index")
    table.to_csv(dest / "validation.csv")
    winner = table["mean"].idxmax()
    tests = {"PlantVillage": lab[2]}
    if field:
        tests["PlantDoc"] = field[2]
    if external:
        tests["PlantWild"] = external
    results = []
    predictions = {}
    for key in dict.fromkeys(["lab_logistic", winner]):
        predictions[key] = {}
        for domain, (x, y) in tests.items():
            pred = fitted[key].predict(x)
            scores = dict(model=key, selected=key == winner, dataset=domain, images=len(y),
                          accuracy=accuracy_score(y, pred),
                          macro_f1=f1_score(y, pred, labels=labels, average="macro", zero_division=0))
            results.append(scores)
            matrix = confusion_matrix(y, pred, labels=labels)
            predictions[key][domain] = (domain, y, pred)
            scores.update(diagnose(dest,key,domain,matrix,labels,y,pred,
                                   fitted[key].predict_proba(x).max(axis=1),images))
            pd.DataFrame(matrix, index=labels, columns=labels).to_csv(dest / f"{key}_{domain}.csv")
    compare(dest,table,labels,predictions)
    result = pd.DataFrame(results)
    result.to_csv(dest / "test.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--archive", type=Path, help="Local ZIP with the same raw/color paths")
    parser.add_argument("--wild", action="store_true")
    parser.add_argument("--healthy", action="store_true", help="17-class lab and PlantWild study")
    args = parser.parse_args()
    if args.archive is None:
        args.archive = DATA / "pilot.zip" if not args.healthy and (DATA / "pilot.zip").exists() else ARCHIVE
    lab, wild = manifests(args.healthy)
    if args.download:
        from huggingface_hub import hf_hub_download
        if args.archive == ARCHIVE and not ARCHIVE.exists():
            hf_hub_download("mohanty/PlantVillage", filename="data.zip", repo_type="dataset",
                            local_dir=ARCHIVE.parent)
        if not args.healthy and not (DOC / ".git").exists():
            from download_field import retrieve
            retrieve(DOC, MAPPING)
        if args.wild or args.healthy:
            from wild_download import download
            for path in wild.path:
                download(path)
    if not args.archive.exists() or (not args.healthy and not DOC.is_dir()):
        parser.error("Missing datasets. Run with --download first.")
    def read_lab(path):
        with ZipFile(args.archive) as archive:
            return archive.read(path)
    images = {"PlantVillage": (lab[lab.split == "test"], read_lab)}
    with ZipFile(args.archive) as archive:
        lab_sets = [extract(lab[lab.split == s], archive.read) for s in ("train", "val", "test")]
    field = external = None
    if not args.healthy:
        frames = field_splits(set(lab.sha256))
        if tuple(map(len,frames)) != (856,215,99):
            raise ValueError("Unexpected PlantDoc split sizes. Check the download and audit.")
        images["PlantDoc"] = (frames[2], Path.read_bytes)
        field = [extract(frame, Path.read_bytes) for frame in frames]
    if args.wild or args.healthy:
        images["PlantWild"] = (wild, lambda p: (DATA / "wild" / p).read_bytes())
        external = extract(*images["PlantWild"])
    run = "healthy17" if args.healthy else ("external12" if args.wild else "main12")
    print(evaluate(lab_sets, field, external, OUT / "classical" / run, images))


if __name__ == "__main__":
    main()
