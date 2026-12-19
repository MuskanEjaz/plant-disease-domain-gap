"""Reproduce P2 seed 0 with the original data splits and a resumable training loop."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import random
import time
from zipfile import ZipFile

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

from field_temperature import field_split, ARCHIVE
from wild_download import DATA, ROOT, MAPPING

CLASSES = sorted(MAPPING.values())
OUT = ROOT/"outputs/swin_external"
ORIGINAL = ROOT/"outputs/part2/swin_t_joint.pt"
REPLICA = OUT/"swin_t_seed0.pt"
TF = models.Swin_T_Weights.IMAGENET1K_V1.transforms()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def setup():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True,parents=True)


class Images(Dataset):
    def __init__(self, rows, transform, archive=None, cache=None):
        self.rows = list(zip(rows.path,rows.label))
        self.transform, self.archive, self.cache = transform, archive, cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        name,label = self.rows[i]
        if self.cache is not None and name in self.cache:
            im = self.cache[name]
        else:
            raw = self.archive.read(name) if self.archive else (DATA/"wild"/name).read_bytes()
            with Image.open(BytesIO(raw)) as src:
                im = src.convert("RGB")
        return self.transform(im),CLASSES.index(label)


def datasets(field):
    train,val = field_split(field)
    assert val.sha256.tolist()==pd.read_csv(ROOT/"outputs/field_calibration/validation.csv").sha256.tolist()
    pv = pd.read_csv(ROOT/"outputs/healthy17/village.csv")
    pv = pv[pv.label.isin(CLASSES)]
    lab = {k:pv[pv.split==k].reset_index(drop=True) for k in ["train","val","test"]}
    assert [len(x) for x in lab.values()]==[9796,1729,2757]
    cache = {}
    for name in [*train.path,*val.path]:
        with Image.open(BytesIO(field.read(name))) as src:
            im = src.convert("RGB")
        w,h = im.size
        s = 256/min(w,h)
        cache[name] = im.resize((round(w*s),round(h*s)),Image.Resampling.BILINEAR) if s<1 else im
    return lab,train,val,cache


@torch.inference_mode()
def predict(net,ds,flip=False):
    net.eval()
    scores,labels = [],[]
    for x,y in DataLoader(ds,batch_size=16):
        x = x.to(DEVICE)
        z = net(x)
        if flip:
            z = torch.stack([z,net(x.flip(3))],dim=1)
        scores.append(z.cpu())
        labels.append(y)
    return torch.cat(scores),torch.cat(labels)


def atomic_save(obj,path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj,tmp)
    tmp.replace(path)


def train(archive,field):
    lab,adapt,val,cache = datasets(field)
    seed = 0
    torch.manual_seed(seed)
    random.seed(seed)
    rng = np.random.default_rng(seed)
    weights = DATA/"swin_t-704ceda3.pth"
    assert sha256(weights.read_bytes()).hexdigest().startswith("704ceda3")
    net = models.swin_t(weights=None)
    net.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    net.head = nn.Linear(net.head.in_features,12)
    net.requires_grad_(False)
    body = [p for part in [*list(net.features)[5:],net.norm] for p in part.parameters()]
    for p in body+list(net.head.parameters()):
        p.requires_grad_(True)
    net.to(DEVICE)
    opt = torch.optim.AdamW([dict(params=body,lr=1e-4),dict(params=net.head.parameters(),lr=1e-3)],weight_decay=.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=12)
    aug = T.Compose([T.RandomResizedCrop(224,scale=(.35,1)),T.RandomHorizontalFlip(),
                     T.RandomVerticalFlip(),T.RandomRotation(25),T.ColorJitter(.4,.4,.4,.05),
                     T.RandomApply([T.GaussianBlur(5,sigma=(.1,2))],p=.3),T.ToTensor(),T.Normalize(TF.mean,TF.std)])
    ce = nn.CrossEntropyLoss(label_smoothing=.1)
    resume = DATA/"swin_resume.pt"
    history = []
    if resume.exists():
        state = torch.load(resume,map_location="cpu",weights_only=True)
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["torch_rng"])
        rng.bit_generator.state = state["rng"]
        history = state["history"]
        del state
    for epoch in range(len(history)+1,13):
        start = time.monotonic()
        rows = lab["train"].iloc[rng.choice(len(lab["train"]),2*len(adapt),replace=False)]
        ds = Images(pd.concat([rows,adapt]),aug,archive,cache)
        loader = DataLoader(ds,batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(epoch))
        net.train()
        total = 0
        for step,(x,y) in enumerate(loader,1):
            opt.zero_grad()
            loss = ce(net(x.to(DEVICE)),y.to(DEVICE))
            loss.backward()
            opt.step()
            total += loss.item()*len(y)
            if step in (1,5,20,40,60,81):
                print(epoch,step,round(total/min(step*32,len(ds)),4),round(time.monotonic()-start),flush=True)
        sched.step()
        scores = []
        for sample in [Images(lab["val"],TF,archive),Images(val,TF,cache=cache)]:
            z,y = predict(net,sample)
            scores.append(float(f1_score(y,z.argmax(1),average="macro")))
        mean = sum(scores)/2
        if mean>max((h["mean"] for h in history),default=-1):
            atomic_save(dict(model_state=net.state_dict(),class_names=CLASSES,epoch=epoch,backbone="Swin-T"),REPLICA)
        history.append(dict(epoch=epoch,loss=total/len(ds),lab=scores[0],field=scores[1],mean=mean))
        pd.DataFrame(history).to_csv(OUT/"epochs.csv",index=False)
        atomic_save(dict(model=net.state_dict(),opt=opt.state_dict(),sched=sched.state_dict(),
                         torch_rng=torch.get_rng_state(),rng=rng.bit_generator.state,history=history),resume)
        print(history[-1],flush=True)
        if ORIGINAL.exists():
            break


if __name__=="__main__":
    setup()
    if not ORIGINAL.exists():
        with ZipFile(DATA/"PlantVillage_hf/data.zip") as pv,ZipFile(ARCHIVE) as pd_zip:
            train(pv,pd_zip)
