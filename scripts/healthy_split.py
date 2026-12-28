"""Preserve the existing disease split and stratify the additional healthy classes separately."""
import csv
from collections import defaultdict
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

from wild_download import ROOT, DATA, MAPPING
from healthy_download import healthy_rows
from wild_references import fingerprint

OUT = ROOT/"outputs"/"healthy17"
HEALTHY = {crop.lower().split("_")[0]+" leaf":crop+"___healthy"
           for crop in ["Apple","Corn_(maize)","Grape","Potato","Tomato"]}
CLASSES = sorted(list(MAPPING.values()) + list(HEALTHY.values()))


def village(refs):
    digests = {path:digest for ds,path,digest,_ in refs if ds=="PlantVillage"}
    groups = defaultdict(list)
    test = []
    for split in ["train","test"]:
        for path in (DATA/"PlantVillage_hf/splits"/f"color_{split}.txt").read_text().splitlines():
            label = path.split("/")[-2]
            if label not in CLASSES:
                continue
            row = dict(path=path,label=label,sha256=digests[path])
            if split=="train":
                groups[row["sha256"]].append(row)
            else:
                test.append(row)
    excluded = {r["sha256"] for r in test}
    excluded.update(d for ds,p,d,_ in refs if ds=="PlantDoc" and "/test/" in p)
    pool = []
    for digest,items in sorted(groups.items()):
        if digest not in excluded:
            assert len({r["label"] for r in items})==1
            pool.append(min(items,key=lambda r:r["path"]))
    chunks = [pd.DataFrame(test).assign(split="test")]
    for labels in [MAPPING, HEALTHY]:
        df = pd.DataFrame([r for r in pool if r["label"] in labels.values()])
        train,val = train_test_split(df,test_size=.15,random_state=42,stratify=df.label)
        chunks.extend([train.assign(split="train"),val.assign(split="val")])
    pv = pd.concat(chunks,ignore_index=True)
    assert pv.groupby("sha256").split.nunique().max()==1
    counts = pd.crosstab(pv.label,pv.split)
    old = pd.read_csv(ROOT/"outputs/split_counts.csv",index_col=0).drop("Total")
    assert (counts.loc[old.index,["train","val","test"]].values==old.iloc[:,:3].values).all()
    pv.to_csv(OUT/"village.csv",index=False)
    print(counts.sum(),flush=True)
    return counts


def wild(refs):
    baseline = pd.read_csv(ROOT/"outputs/plantwild/audit.csv").query("status == 'keep'")
    assert len(baseline)==530
    for row in baseline.itertuples():
        digest,bits = fingerprint((DATA/"wild"/row.path).read_bytes())
        assert digest==row.sha256
        refs.append(("PlantWild",row.path,digest,bits))
    exact = {r[2]:r for r in refs}
    audit = []
    for row in healthy_rows():
        digest,bits = fingerprint((DATA/"wild"/row["path"]).read_bytes())
        match = exact.get(digest) or next((r for r in refs if (r[3]^bits).bit_count()<=6),None)
        if not match:
            refs.append(("PlantWild",row["path"],digest,bits))
            exact[digest]=refs[-1]
        audit.append(dict(**row,label=HEALTHY[row["original"]],sha256=digest,
            status=("exact" if match[2]==digest else "near") if match else "keep",
            matched_dataset=match[0] if match else "",matched_path=match[1] if match else "",
            distance=(bits^match[3]).bit_count() if match else None))
    audit = pd.DataFrame(audit)
    audit.to_csv(OUT/"healthy_audit.csv",index=False)
    print(audit.groupby(["status","matched_dataset"]).size())
    cols = ["path","label","sha256"]
    images = pd.concat([baseline[cols],audit.loc[audit.status=="keep",cols]],ignore_index=True)
    assert images.sha256.is_unique and set(images.label)==set(CLASSES)
    images.to_csv(OUT/"wild.csv",index=False)
    return images.label.value_counts()


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (DATA/"references.csv").open(encoding="utf8",newline="") as f:
        refs = [(ds,name,digest,int(bits)) for ds,name,digest,bits in csv.reader(f)]
    assert len(refs)==56884
    counts = village(refs)
    counts["PlantWild"]=wild(refs)
    counts.to_csv(OUT/"counts.csv")
    print(counts)
