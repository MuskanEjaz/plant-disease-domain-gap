"""Retrieve only the five matched healthy classes on PlantWild v1 test."""
from concurrent.futures import ThreadPoolExecutor
import json
from wild_download import download

LABELS = {"apple leaf","corn leaf","grape leaf","potato leaf","tomato leaf"}


def healthy_rows():
    rows = []
    for item in json.loads(download("samples.json").read_bytes())["samples"]:
        name = item["ground_truth"]["label"]
        if item["dataset_version"]=="v1" and item["split"]=="test" and name in LABELS:
            rows.append(dict(path=item["filepath"],original=name,url=item["source_url"]))
    assert len(rows)==253
    return sorted(rows,key=lambda r:r["path"])


if __name__=="__main__":
    with ThreadPoolExecutor(6) as pool:
        print(len(list(pool.map(download,[r["path"] for r in healthy_rows()]))))
