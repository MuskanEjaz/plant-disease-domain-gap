"""Compare B0 and P2 on matched PlantDoc images, conditional on class counts."""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs"


def predictions(path, column):
    data = pd.read_csv(path, usecols=["path", "true", column])
    if data.isna().any().any():
        raise ValueError("Missing prediction, path or label")
    # Ignore machine-specific prefixes while retaining the class folder.
    data["path"] = data.path.str.replace("\\", "/", regex=False).str.rsplit("/", n=2).str[-2:].str.join("/")
    if data.path.duplicated().any():
        raise ValueError("Duplicate test image")
    return data.set_index("path").sort_index()


def macro_f1(y, pred, k):
    counts = np.eye(k, dtype=int)
    denominator = counts[y].sum(axis=1) + counts[pred].sum(axis=1)
    hits = (counts[y] * (y == pred)[..., None]).sum(axis=1)
    return (200 * hits / denominator).mean(axis=1)


def compare(a, b, repeats=10000):
    if not a.true.equals(b.true):
        raise ValueError("Test images or ground truth differ")
    labels = pd.Index(sorted(a.true.unique()))
    y, base, joint = [labels.get_indexer(col) for col in (a.true, a.pred_B0, b.pred_P2)]
    if len(y) != 99 or len(labels) != 12 or min(base.min(), joint.min()) < 0:
        raise ValueError("Expected the 99-image, 12-class pilot")
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(y == i) for i in range(len(labels))]
    # Row zero holds the observed sample. Both models get identical draws.
    idx = np.vstack([np.arange(len(y)), np.hstack([
        rng.choice(g, (repeats, len(g))) for g in groups
    ])])
    rows = []
    for metric, score in [
        ("accuracy", lambda p: 100 * (p == y[idx]).mean(axis=1)),
        ("macro_f1", lambda p: macro_f1(y[idx], p, len(labels))),
    ]:
        before, after = score(base[idx]), score(joint[idx])
        delta = after - before
        rows.append([metric, before[0], after[0], delta[0], *np.percentile(delta[1:], [2.5, 97.5])])
    return pd.DataFrame(rows, columns=["metric", "B0_pct", "P2_seed0_TTA_pct", "gain_pp", "low_pp", "high_pp"])


if __name__ == "__main__":
    result = compare(predictions(OUT / "plantdoc_test_predictions.csv", "pred_B0"),
                     predictions(OUT / "part2/p2_plantdoc_test_predictions.csv", "pred_P2"))
    print(result.round(2).to_string(index=False))
    result.to_csv(OUT / "paired_field_gain.csv", index=False, float_format="%.4f")
