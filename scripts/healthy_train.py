"""Train a new 17-class head on frozen B0 features and evaluate both domains."""
from copy import deepcopy
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix

from healthy_features import CACHE, DATA, ROOT, encoder, features, paths_for
from healthy_split import OUT, CLASSES, HEALTHY, MAPPING


def cached_lab():
    index = {}
    for split in ["train","test"]:
        paths = paths_for(split)
        for i in range(0,len(paths),512):
            data = torch.load(CACHE/f"{split}_{i:05d}.pt",weights_only=True)
            assert data["paths"] == paths[i:i+512]
            index.update(zip(data["paths"],data["x"]))
    return index


def train(x,y,vx,vy):
    torch.manual_seed(42)
    head = nn.Linear(512,len(CLASSES))
    opt = torch.optim.Adam(head.parameters(),lr=.001)
    best = -1
    log = []
    for epoch in range(1,4):
        loss_sum = 0.
        for idx in torch.randperm(len(y)).split(32):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(head(x[idx]),y[idx])
            loss.backward()
            opt.step()
            loss_sum += loss.item()*len(idx)
        with torch.no_grad():
            f1 = float(f1_score(vy,head(vx).argmax(1),average="macro"))
        log.append(dict(epoch=epoch,loss=loss_sum/len(y),validation_macro_f1=f1))
        if f1 > best:
            best, selected, state = f1, epoch, deepcopy(head.state_dict())
    pd.DataFrame(log).to_csv(OUT/"epochs.csv",index=False)
    head.load_state_dict(state)
    return head.eval(),selected,best


def score(domain,frame,logits,original):
    table = frame[["path","label"]].reset_index(drop=True).copy()
    p = logits.softmax(1)
    table["predicted"] = [CLASSES[i] for i in p.argmax(1)]
    table["confidence"] = p.amax(1).numpy()
    table["healthy_probability"] = p[:,[CLASSES.index(s) for s in HEALTHY.values()]].sum(1).numpy()
    table["correct"] = table.label==table.predicted
    healthy = table.label.isin(HEALTHY.values())
    called = table.predicted.isin(HEALTHY.values())
    table.to_csv(OUT/f"{domain}_predictions.csv",index=False)
    labels = sorted(MAPPING.values())
    disease = table.loc[~healthy]
    assert set(disease.label)==set(labels)
    # Healthy calls on diseased images remain false negatives.
    rows = []
    for method,a,b,keys in [
        ("B0 disease subset",disease.label,original,labels),
        ("H17 disease subset",disease.label,disease.predicted,labels),
        ("H17 all",table.label,table.predicted,CLASSES)]:
        rows.append(dict(domain=domain,method=method,n=len(a),accuracy_pct=100*(a.to_numpy()==b.to_numpy()).mean(),
                         macro_f1_pct=100*f1_score(a,b,labels=keys,average="macro",zero_division=0)))
    prec,rec,f1,n = precision_recall_fscore_support(table.label,table.predicted,labels=CLASSES,average=None,zero_division=0)
    pd.DataFrame(dict(label=CLASSES,n=n,precision=prec,recall=rec,f1=f1)).to_csv(OUT/f"{domain}_classes.csv",index=False)
    cm = confusion_matrix(table.label,table.predicted,labels=CLASSES)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(OUT/f"{domain}_confusion.csv")
    binary = dict(domain=domain,healthy=int(healthy.sum()),diseased=int((~healthy).sum()),
                  healthy_as_disease=int((healthy & ~called).sum()),disease_as_healthy=int((~healthy & called).sum()),
                  healthy_correct_crop=int((healthy & table.correct).sum()),
                  healthy_wrong_crop=int((healthy & called & ~table.correct).sum()),
                  healthy_recall_pct=100*called[healthy].mean(),disease_recall_pct=100*(~called[~healthy]).mean())
    return rows,binary


def main():
    torch.set_num_threads(2)
    lab = pd.read_csv(OUT/"village.csv")
    cache = cached_lab()

    def tensors(split):
        data = lab[lab.split==split]
        return torch.stack([cache[p] for p in data.path]),torch.tensor([CLASSES.index(c) for c in data.label])

    head,epoch,best = train(*tensors("train"),*tensors("val"))
    print("Selected",epoch,best,flush=True)
    net = encoder()
    net.fc = head
    torch.save(dict(model_state=net.state_dict(),class_names=CLASSES,epoch=epoch,val_macro_f1=best),
               OUT/"resnet18_healthy17.pt")
    wild = pd.read_csv(OUT/"wild.csv")
    test = lab[lab.split=="test"]
    labx,_ = tensors("test")
    wildx = features(encoder(),wild.path.tolist(),lambda p:(DATA/"wild"/p).read_bytes())
    lab0 = pd.read_csv(ROOT/"error_analysis_results/PlantVillage_predictions.csv")
    lab0.index = lab0.path.str.split("/test/").str[-1]
    wild0 = pd.read_csv(ROOT/"outputs/plantwild/predictions.csv",index_col="path")
    results,health = [],[]
    with torch.no_grad():
        for name,images,x,old in [("PlantVillage",test,labx,lab0),("PlantWild",wild,wildx,wild0)]:
            subset = images[images.label.isin(MAPPING.values())]
            assert len(old)==len(subset) and old.index.is_unique
            aligned = old.loc[subset.path]
            assert aligned.label.tolist()==subset.label.tolist()
            metrics,binary = score(name,images,head(x),aligned.predicted)
            results.extend(metrics)
            health.append(binary)
    for file,rows in [("results",results),("health_status",health)]:
        df = pd.DataFrame(rows)
        df.to_csv(OUT/f"{file}.csv",index=False)
        print(df.round(3).to_string(index=False))


if __name__=="__main__":
    main()
