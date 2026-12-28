"""Reproducible diagnostics for classical classifiers."""
from io import BytesIO
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, f1_score

NAMES = ([f"{c}_{stat}" for stat in ("mean","sd") for c in "RGB"] +
         [f"{c}_bin{i}" for c in ("hue","saturation","value","horizontal","vertical") for i in range(8)])


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def forest_report(model, dest, key):
    df = pd.DataFrame(dict(feature=NAMES, group=["colour"]*30+["texture"]*16,
                           importance=model.feature_importances_))
    df.to_csv(dest / f"{key}_importance.csv", index=False)
    top = df.nlargest(10, "importance").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(top.feature, top.importance, color=["#137162" if x=="colour" else "#bb5523" for x in top.group])
    ax.set_xlabel("Mean impurity decrease (green = colour, orange = texture)")
    save(fig, dest / f"{key}_importance.png")


def diagnose(dest, key, domain, matrix, labels, y, pred, confidence, images):
    prefix = f"{key}_{domain}"
    def output(name):
        return dest / (prefix + "_" + name)
    p,r,f,n = precision_recall_fscore_support(y, pred, labels=labels, average=None, zero_division=0)
    pd.DataFrame(dict(label=labels, precision=p, recall=r, f1=f, support=n)).to_csv(output("classes.csv"), index=False)
    rows = pd.DataFrame(dict(actual=y, predicted=pred, confidence=confidence, correct=pred==y))
    if images:
        frame, reader = images[domain]
        rows["path"] = frame.path.astype(str).values
    rows.to_csv(output("predictions.csv"), index=False)
    wrong = rows[~rows.correct].sort_values("confidence", ascending=False)
    wrong.groupby(["actual","predicted"]).size().sort_values(ascending=False).rename("count").to_csv(output("errors.csv"))
    bins = pd.cut(confidence, np.linspace(0,1,11), include_lowest=True)
    summary = rows.groupby(bins, observed=True).agg(count=("correct","size"),
                    accuracy=("correct","mean"), confidence=("confidence","mean"))
    summary.to_csv(output("confidence.csv"), index_label="bin")
    fig,ax = plt.subplots(figsize=(8,7))
    ax.imshow(matrix,cmap="Greens")
    for (i,j),v in np.ndenumerate(matrix):
        if v:
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>matrix.max()*.56 else "black",fontsize=8)
    names = [str(s).replace("___"," / ").replace("_"," ") if "Cercospora" not in str(s)
             else "Corn / gray leaf spot" for s in labels]
    ax.set_xticks(range(len(labels)),names,rotation=65,ha="right",fontsize=8)
    ax.set_yticks(range(len(labels)),names,fontsize=8)
    ax.set(xlabel="Predicted",ylabel="Actual",title=f"{domain}   |   {key}")
    save(fig,output("heatmap.png"))
    if images and len(wrong):
        fig, axes = plt.subplots(2,3,figsize=(11,7))
        for ax in axes.flat:
            ax.axis("off")
        for ax,idx in zip(axes.flat,wrong.head(6).index):
            item = rows.iloc[idx]
            with Image.open(BytesIO(reader(frame.iloc[idx].path))) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"Actual  {names[list(labels).index(item.actual)]}\n"
                         f"Predicted  {names[list(labels).index(item.predicted)]} ({item.confidence:.0%})",fontsize=8)
        save(fig,output("mistakes.png"))
    return dict(errors=len(wrong), confidence=confidence.mean(),
                ece=np.average(abs(summary.accuracy-summary.confidence), weights=summary["count"]),
                confident_errors=int((wrong.confidence>=.9).sum()))


def compare(dest, table, labels, predictions):
    gaps = []
    for key, data in predictions.items():
        if "PlantDoc" not in data:
            continue
        for name, y, pred in data.values():
            if name == "PlantVillage":
                continue
            for label in labels:
                def score(truth, guesses):
                    return f1_score(truth,guesses,labels=[label],average="macro",zero_division=0)
                lab = score(*data["PlantVillage"][1:])
                field = score(y,pred)
                gaps.append([key,name,label,lab,field,lab-field])
    if gaps:
        pd.DataFrame(gaps,columns=["model","target","label","lab_f1","target_f1","gap"]).to_csv(dest/"domain.csv",index=False)
    fig, ax = plt.subplots(figsize=(8,4))
    table[["train","lab"] + (["field"] if "field" in table else [])].plot.bar(ax=ax,rot=25,color=["#919a99","#137162","#bb5523"])
    ax.set(ylabel="Macro-F1", ylim=(0,1))
    save(fig,dest/"fit.png")
    # Paired resampling holds observed class sizes fixed for both classifiers.
    if len(predictions)==2:
        a,b = predictions.values()
        rng = np.random.default_rng(42)
        intervals = []
        for name, (_,truth,base) in a.items():
            def encode(arr):
                return np.searchsorted(labels,arr)
            y,p,q = map(encode,(truth,base,b[name][2]))
            groups = [np.flatnonzero(y==k) for k in range(len(labels))]
            def macro(idx,pred):
                n = len(labels)
                counts = np.bincount(y[idx]*n+pred[idx], minlength=n*n).reshape(n,n)
                return (2*counts.diagonal()/np.maximum(1,counts.sum(0)+counts.sum(1))).mean()
            diffs = []
            for _ in range(2000):
                idx = np.concatenate([rng.choice(g,len(g)) for g in groups if len(g)])
                diffs.append(macro(idx,q)-macro(idx,p))
            intervals.append([name,*np.percentile(diffs,[2.5,97.5])])
        pd.DataFrame(intervals,columns=["dataset","low","high"]).to_csv(dest/"paired_gain.csv",index=False)
