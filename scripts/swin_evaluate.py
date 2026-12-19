"""Evaluate original or independently reproduced P2. Never fit on test labels."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torchvision import models

from field_temperature import ARCHIVE, evaluate, fit
from swin_train import (ROOT, DATA, ORIGINAL, OUT, REPLICA, CLASSES, TF, DEVICE,
                        Images, datasets, predict, setup, atomic_save)


def scores(views,tta):
    # Scaling log averaged probabilities preserves the P2 TTA decision rule.
    if tta:
        return torch.logsumexp(views.double().log_softmax(2),1)-np.log(2)
    return views[:,0].double()


def load_model(path):
    checkpoint = torch.load(path,map_location="cpu",weights_only=True)
    assert checkpoint["class_names"] == CLASSES and checkpoint["backbone"] == "Swin-T"
    if path==REPLICA:
        hist = pd.read_csv(OUT/"epochs.csv")
        assert hist.epoch.tolist()==list(range(1,13))
        assert checkpoint["epoch"]==int(hist.loc[hist["mean"].idxmax(),"epoch"])
    model = models.swin_t(weights=None,num_classes=12)
    model.load_state_dict(checkpoint["model_state"])
    return model.eval().to(DEVICE), checkpoint["epoch"]


def collect(net, wild, pv, field):
    lab,_,val,cache = datasets(field)
    doc = pd.read_csv(ROOT/"error_analysis_results/PlantDoc_predictions.csv")[["path","label"]]
    doc["path"] = doc.path.str.replace("/content/PlantDoc/","PlantDoc-Dataset-master/",regex=False)
    assert len(doc)==99 and len(wild)==530 and wild.sha256.is_unique
    for path in doc.path:
        with Image.open(BytesIO(field.read(path))) as src:
            im = src.convert("RGB")
        w,h = im.size
        s = 256/min(w,h)
        cache[path] = im.resize((round(w*s),round(h*s)),Image.Resampling.BILINEAR) if s<1 else im
    for r in wild.itertuples():
        assert sha256((DATA/"wild"/r.path).read_bytes()).hexdigest()==r.sha256
    samples = {"lab_val":Images(lab["val"],TF,pv),"field_val":Images(val,TF,cache=cache),
               "PlantWild":Images(wild,TF),"PlantDoc":Images(doc,TF,cache=cache),
               "PlantVillage":Images(lab["test"],TF,pv)}
    tensors = {}
    for key,ds in samples.items():
        print("Scoring",key,len(ds),flush=True)
        tensors[key]=predict(net,ds,True)
    return tensors


def paired(y,before,after):
    rng = np.random.default_rng(42)
    keys = np.arange(12)
    repeats = 10000
    wins = []
    for _ in range(repeats//200):
        idx = np.hstack([rng.choice(g,(200,len(g))) for g in [np.flatnonzero(y==i) for i in keys]])
        results = []
        for p in [before,after]:
            counts = np.bincount((144*np.arange(200)[:,None]+12*y[idx]+p[idx]).ravel(),
                                 minlength=200*144).reshape(200,12,12)
            tp = counts.diagonal(axis1=1,axis2=2)
            results.append(np.stack([tp.sum(1)/len(y),(2*tp/(counts.sum(1)+counts.sum(2))).mean(1)],1))
        wins.append(results[1]-results[0])
    return np.percentile(100*np.concatenate(wins),[2.5,97.5],axis=0)


def report(tensors,wild,epoch,out):
    summary,details = [],[]
    frame = wild[["path","label","predicted"]].rename(columns={"predicted":"B0"}).copy()
    for tta in (False,True):
        method = "flip" if tta else "plain"
        temperatures = {"raw":1.}
        for name in ["lab","field"]:
            views,y = tensors[name+"_val"]
            temperatures[name] = fit(scores(views,tta),y)
        for domain in ["PlantWild","PlantDoc","PlantVillage"]:
            views,y = tensors[domain]
            z = scores(views,tta)
            for source,temp in temperatures.items():
                row,bins,conf = evaluate(domain,z,y,source,temp)
                summary.append(dict(row,tta=tta,epoch=epoch))
                details.extend(dict(b,tta=tta) for b in bins)
                if domain=="PlantWild":
                    frame[method+"_"+source] = conf
            if domain=="PlantWild":
                assert [CLASSES[i] for i in y]==frame.label.tolist()
                frame[method]=[CLASSES[i] for i in z.argmax(1)]
    results = pd.DataFrame(summary)
    results.to_csv(out/"comparison.csv",index=False)
    frame.to_csv(out/"predictions.csv",index=False)
    pd.DataFrame(details).to_csv(out/"bins.csv",index=False)
    cm = confusion_matrix(frame.label,frame["flip"],labels=CLASSES)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/"confusion.csv")
    p,r,f,s = precision_recall_fscore_support(frame.label,frame["flip"],labels=CLASSES,average=None,zero_division=0)
    pd.DataFrame(dict(label=CLASSES,n=s,precision=p,recall=r,f1=f)).to_csv(out/"per_class.csv",index=False)
    ci = paired(*[frame[k].map(CLASSES.index).to_numpy() for k in ["label","B0","flip"]])
    pd.DataFrame(ci.T,index=["accuracy","macro_f1"],columns=["low_pp","high_pp"]).to_csv(out/"paired_gain_ci.csv")
    print(results.round(4).to_string(index=False),flush=True)
    print(ci)


def main():
    setup()
    path = ORIGINAL if ORIGINAL.exists() else REPLICA
    out = OUT/("original" if path==ORIGINAL else "replica")
    out.mkdir(exist_ok=True)
    model,epoch = load_model(path)
    wild = pd.read_csv(ROOT/"outputs/plantwild/predictions.csv")
    with ZipFile(DATA/"PlantVillage_hf/data.zip") as pv,ZipFile(ARCHIVE) as field:
        tensors = collect(model,wild,pv,field)
    atomic_save(dict(views=tensors,classes=CLASSES,epoch=epoch),out/"scores.pt")
    report(tensors,wild,epoch,out)


if __name__=="__main__":
    main()
