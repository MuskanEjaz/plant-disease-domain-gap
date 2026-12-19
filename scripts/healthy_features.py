"""Cache deterministic ResNet-18 pooled features for the 17-class experiment."""
from io import BytesIO
from zipfile import ZipFile
from PIL import Image
import torch
from torchvision.models import resnet18, ResNet18_Weights
from wild_download import ROOT, DATA
from healthy_split import CLASSES
CACHE = DATA/"features17"


def encoder():
    checkpoint = torch.load(ROOT/"error_analysis_results/resnet18_baseline_repro.pt",
                            map_location="cpu",weights_only=True)
    model = resnet18(weights=None,num_classes=12)
    model.load_state_dict(checkpoint["model_state"])
    model.fc = torch.nn.Identity()
    return model.eval()


@torch.no_grad()
def features(net, paths, read):
    tf = ResNet18_Weights.DEFAULT.transforms()
    chunks = []
    for start in range(0,len(paths),32):
        batch = []
        for name in paths[start:start+32]:
            with Image.open(BytesIO(read(name))) as image:
                batch.append(tf(image.convert("RGB")))
        chunks.append(net(torch.stack(batch)))
    return torch.cat(chunks)


def paths_for(split):
    names = (DATA/"PlantVillage_hf/splits"/f"color_{split}.txt").read_text().splitlines()
    return [p for p in names if p.split("/")[-2] in CLASSES]


if __name__=="__main__":
    torch.set_num_threads(3)
    CACHE.mkdir(exist_ok=True)
    net = encoder()
    with ZipFile(DATA/"PlantVillage_hf/data.zip") as archive:
        for split in ["train","test"]:
            names = paths_for(split)
            print(split,len(names),flush=True)
            for i in range(0,len(names),512):
                path = CACHE/f"{split}_{i:05d}.pt"
                part = names[i:i+512]
                if not path.exists():
                    x = features(net,part,archive.read)
                    torch.save(dict(paths=part,x=x),path.with_suffix(".tmp"))
                    path.with_suffix(".tmp").replace(path)
                print(i+len(part),flush=True)
