"""Evaluate the frozen B0 checkpoint on overlap-screened PlantWild v1 test images."""
import csv
from collections import Counter
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from field_temperature import evaluate, infer
from wild_download import DATA, OUT, MAPPING, ROOT, candidates
from wild_references import fingerprint


def screen(rows):
    with (DATA/"references.csv").open(encoding="utf8",newline="") as f:
        refs = [(ds,name,digest,int(bits)) for ds,name,digest,bits in csv.reader(f)]
    assert Counter(r[0] for r in refs)=={"PlantVillage":54305,"PlantDoc":2579}
    exact = {r[2]:r for r in refs}
    kept = []
    records = []
    for row in rows:
        path = row["path"]
        digest, bits = fingerprint((DATA/"wild"/path).read_bytes())
        match = exact.get(digest)
        reason = "exact" if match else "near"
        if match is None:
            match = next((r for r in refs if (bits ^ r[3]).bit_count() <= 6),None)
        if match is None:
            match = next((r for r in kept if (bits ^ r[3]).bit_count() <= 6),None)
            if match and digest==match[2]:
                reason = "exact"
        if match is None:
            kept.append(("PlantWild",path,digest,bits))
        url = urlsplit(row["url"])
        records.append(dict(**row,sha256=digest,source=(url.netloc.lower()+url.path.rstrip("/")+("?"+url.query if url.query else "")) or path,
            status=reason if match else "keep",matched_dataset=match[0] if match else "",
            matched_path=match[1] if match else "",distance=(bits ^ match[3]).bit_count() if match else None))
    audit = pd.DataFrame(records)
    audit.to_csv(OUT/"audit.csv",index=False)
    print(audit.groupby(["status","matched_dataset"]).size(),flush=True)
    return audit[audit.status=="keep"].reset_index(drop=True)


class Images:
    def read(self, name):
        return (DATA/"wild"/name).read_bytes()


def main():
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True,parents=True)
    rows = candidates()
    assert len(rows)==607
    frame = screen(rows)
    classes = sorted(MAPPING.values())
    assert set(frame.label)==set(classes)
    z,y = infer(Images(),frame,classes)
    temps = pd.read_csv(ROOT/"outputs/field_calibration/comparison.csv").query("domain == 'PlantDoc test'")
    assert set(temps.method)=={"raw","lab","field"} and len(temps)==3
    results, bins = [], []
    for subset,idx in [("screened",frame.index),("one_per_source",frame.drop_duplicates("source").index)]:
        indices = torch.tensor(idx.tolist())
        for t in temps.itertuples():
            summary, detail, conf = evaluate(subset,z[indices],y[indices],t.method,t.temperature)
            results.append(summary)
            bins.extend(detail)
            if subset=="screened":
                frame[t.method+"_confidence"] = conf
    pred = z.argmax(1)
    frame["predicted"] = [classes[i] for i in pred]
    frame["correct"] = pred.eq(y).numpy()
    frame.to_csv(OUT/"predictions.csv",index=False)
    pd.DataFrame(results).to_csv(OUT/"comparison.csv",index=False)
    pd.DataFrame(bins).to_csv(OUT/"bins.csv",index=False)
    p,r,f,s = precision_recall_fscore_support(y,pred,labels=range(12),average=None,zero_division=0)
    per = pd.DataFrame(dict(label=classes,n=s,precision=p,recall=r,f1=f))
    per.to_csv(OUT/"per_class.csv",index=False)
    cm = confusion_matrix(y,pred,labels=range(12))
    pd.DataFrame(cm,index=classes,columns=classes).to_csv(OUT/"confusion.csv")
    bootstrap(cm)
    print(pd.DataFrame(results).round(4).to_string(index=False))
    print(per.round(3).to_string(index=False))
    print(frame.predicted.value_counts())
    plot(cm,classes)


def bootstrap(cm):
    """Resample within each true class via its empirical prediction frequencies."""
    rng = np.random.default_rng(42)
    draws = np.stack([rng.multinomial(row.sum(),row/row.sum(),size=10000) for row in cm],axis=1)
    tp = draws.diagonal(axis1=1,axis2=2)
    accuracy = tp.sum(axis=1)/cm.sum()
    macro = (2*tp/(draws.sum(axis=1)+draws.sum(axis=2))).mean(axis=1)
    bounds = np.percentile(100*np.stack([accuracy,macro]),[2.5,97.5],axis=1)
    table = pd.DataFrame(bounds.T,index=["accuracy","macro_f1"],columns=["low_pct","high_pct"])
    table.to_csv(OUT/"intervals.csv")
    print(table.round(2))


def plot(cm,classes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [next(k for k,v in MAPPING.items() if v==c).capitalize() for c in classes]
    fig,ax = plt.subplots(figsize=(10,9),layout="constrained")
    frac = cm/cm.sum(axis=1,keepdims=True)
    ax.imshow(frac,cmap="Blues",vmin=0,vmax=1)
    for (i,j),count in np.ndenumerate(cm):
        if count:
            ax.text(j,i,str(count),ha="center",va="center",color="white" if frac[i,j]>.55 else "#112945")
    ax.set_xticks(range(12),names,rotation=45,ha="right")
    ax.set_yticks(range(12),names)
    ax.set(xlabel="Predicted class",ylabel="PlantWild label")
    ax.set_title(f"B0 on PlantWild v1  |  {cm.sum()} screened test images\nCounts by class, shaded by share of each row",pad=16)
    fig.savefig(OUT/"confusion.png",dpi=150)


if __name__=="__main__":
    main()
