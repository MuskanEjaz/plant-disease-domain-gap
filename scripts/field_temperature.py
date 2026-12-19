"""Recreate B0 PlantDoc validation from the upstream ZIP, then calibrate frozen logits."""
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torchvision.models import resnet18, ResNet18_Weights

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "error_analysis_results"
OUT = ROOT / "outputs" / "field_calibration"
ARCHIVE = ROOT / "data" / "plantdoc_new.zip"


def field_split(archive):
    mapping = pd.read_csv(RUN / "class_mapping_counts.csv", index_col=0)
    labels = mapping["PlantVillage class"].to_dict()
    groups = defaultdict(list)
    test = set()
    counts = {"train": Counter(), "test": Counter()}
    for name in archive.namelist():
        path = PurePosixPath(name)
        if len(path.parts) != 4 or path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        _, split, folder, _ = path.parts
        if split not in counts or folder not in labels:
            continue
        counts[split][folder] += 1
        digest = sha256(archive.read(name)).hexdigest()
        if split == "train":
            groups[digest].append(path)
        else:
            test.add(digest)
    for split in counts:
        assert counts[split] == mapping["PlantDoc " + split].to_dict(), counts[split]
    # All six exact overlaps in this run must be accounted for by field test hashes.
    assert len(groups) == 1082 and len(test.intersection(groups)) == 6
    conflicts = set(pd.read_csv(RUN / "conflicting_groups.csv").sha256)
    near = {PurePosixPath(s).parts[-2:] for s in pd.read_csv(RUN / "near_duplicates.csv").plantdoc_train}
    pool = []
    for digest, paths in sorted(groups.items()):
        path = min(paths)
        if digest in test or digest in conflicts or path.parts[-2:] in near:
            continue
        assert len({p.parent for p in paths}) == 1
        pool.append((str(path), labels[path.parent.name], digest))
    assert len(pool) == 1071
    df = pd.DataFrame(pool, columns=["path", "label", "sha256"])
    train, val = train_test_split(df, test_size=.2, random_state=42, stratify=df.label)
    counts = pd.read_csv(RUN / "split_counts.csv", index_col=0)["Field val"].drop("Total")
    assert len(val) == 215 and val.label.value_counts().to_dict() == counts.to_dict()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def validation_rows(archive):
    return field_split(archive)[1]


@torch.no_grad()
def infer(archive, val, classes):
    ckpt = torch.load(RUN / "resnet18_baseline_repro.pt", map_location="cpu", weights_only=True)
    assert ckpt["class_names"] == classes and ckpt["epoch"] == 3
    model = resnet18(weights=None, num_classes=len(classes))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    transform = ResNet18_Weights.DEFAULT.transforms()
    batches = []
    for start in range(0, len(val), 32):
        images = []
        for name in val.path.iloc[start:start+32]:
            with Image.open(BytesIO(archive.read(name))) as im:
                images.append(transform(im.convert("RGB")))
        batches.append(model(torch.stack(images)))
    return torch.cat(batches), torch.tensor([classes.index(s) for s in val.label])


def fit(z, y):
    result = minimize_scalar(lambda t: torch.nn.functional.cross_entropy(z.double()/t, y).item(),
                             bounds=(.05, 20.), method="bounded")
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.x)


def evaluate(domain, z, y, method, temperature):
    scaled = z / temperature
    conf, pred = scaled.softmax(1).max(1)
    assert torch.equal(pred, z.argmax(1))
    correct = pred.eq(y).double()
    ids = (conf * 10).long().clamp(max=9)
    bins = []
    for i in ids.unique().tolist():
        mask = ids == i
        bins.append(dict(domain=domain, method=method, bin_index=i, n=int(mask.sum()),
                         confidence_pct=100*conf[mask].double().mean().item(),
                         accuracy_pct=100*correct[mask].mean().item()))
    ece = sum(b["n"]*abs(b["accuracy_pct"]-b["confidence_pct"]) for b in bins)/len(y)
    return dict(domain=domain, method=method, temperature=temperature, n=len(y),
                accuracy_pct=100*correct.mean().item(), macro_f1_pct=100*f1_score(y,pred,average="macro"),
                confidence_pct=100*conf.double().mean().item(), ECE_pp=ece,
                NLL=torch.nn.functional.cross_entropy(scaled,y).item()), bins, conf.numpy()


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True, parents=True)
    saved = torch.load(RUN / "logits.pt", map_location="cpu", weights_only=True)
    if "field_validation" in saved:
        val = pd.read_csv(RUN / "field_validation.csv")
        z, y = saved["field_validation"]
        counts = pd.read_csv(RUN / "split_counts.csv", index_col=0)["Field val"].drop("Total")
        assert len(val) == 215 and val.label.value_counts().to_dict() == counts.to_dict()
        assert val.label.tolist() == [saved["classes"][i] for i in y]
        assert val.path.is_unique and val.path.str.contains("/train/", regex=False).all()
    else:
        with ZipFile(ARCHIVE) as archive:
            val = validation_rows(archive)
            print("Verified validation split", len(val), flush=True)
            z, y = infer(archive, val, saved["classes"])
    assert z.shape == (215, 12) and torch.isfinite(z).all()
    temps = {"raw":1., "lab":fit(*saved["validation"]), "field":fit(z,y)}
    assert abs(temps["lab"]-.70031245) < .0001
    torch.save(dict(logits=z, targets=y, classes=saved["classes"]), OUT / "field_validation.pt")
    val["raw_confidence"] = z.softmax(1).amax(1).numpy()
    val["predicted"] = [saved["classes"][i] for i in z.argmax(1)]
    val.to_csv(OUT / "validation.csv",index=False)
    results, bins = [], []
    for domain, (test_z, test_y) in saved["tests"].items():
        name = domain.split()[0]
        table = pd.read_csv(RUN / (name+"_predictions.csv"))
        assert table.label.tolist() == [saved["classes"][i] for i in test_y]
        for method,t in temps.items():
            row, detail, confidence = evaluate(domain,test_z,test_y,method,t)
            results.append(row)
            bins.extend(detail)
            if method == "field":
                table["field_scaled_confidence"] = confidence
            else:
                assert np.allclose(confidence, table["raw_confidence" if method=="raw" else "scaled_confidence"],atol=1e-5)
        table.rename(columns={"scaled_confidence":"lab_scaled_confidence"}).to_csv(OUT / (name+".csv"),index=False)
    summary = pd.DataFrame(results)
    summary.to_csv(OUT / "comparison.csv", index=False)
    detail = pd.DataFrame(bins)
    detail.to_csv(OUT / "bins.csv", index=False)
    print(summary.round(4).to_string(index=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(11,5),sharey=True,layout="constrained")
    for ax,domain in zip(axes,saved["tests"]):
        ax.plot([0,100],[0,100],"--",color="gray",lw=1)
        for method,label in zip(temps,["Unscaled","Lab fit","Field fit"]):
            data = detail[(detail.domain==domain)&(detail.method==method)]
            ax.scatter(data.confidence_pct,data.accuracy_pct,s=25+160*data.n/data.n.sum(),
                       label=label,alpha=.8,edgecolor="white",linewidth=.5)
        ax.set(title=domain,xlabel="Mean confidence (%)",xlim=(-3,103),ylim=(-3,103))
        ax.legend(loc="upper left")
    axes[0].set_ylabel("Accuracy (%)")
    fig.savefig(OUT / "reliability.png",dpi=160)


if __name__ == "__main__":
    main()
