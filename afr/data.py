"""Dataset listings (MVTec AD, VisA, BTAD), the fixed held-out normal split, and image and mask loading."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from afr.paths import BTAD_ROOT, DATASET_ROOTS, MVTEC_ROOT, SPLIT_ROOT, VISA_ROOT

MVTEC_CATEGORIES = ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut",
                    "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"]
VISA_CATEGORIES = ["candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2",
                   "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum"]
BTAD_CATEGORIES = ["01", "02", "03"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def list_mvtec(root=MVTEC_ROOT):
    """Returns (train, test). train: dicts {path, category}. test adds label, mask (path or None) and defect."""
    root = Path(root)
    train, test = [], []
    for cat in MVTEC_CATEGORIES:
        for p in sorted((root / cat / "train" / "good").glob("*.png")):
            train.append(dict(path=str(p), category=cat))
        for d in sorted((root / cat / "test").iterdir()):
            for p in sorted(d.glob("*.png")):
                if d.name == "good":
                    test.append(dict(path=str(p), category=cat, label=0, mask=None, defect="good"))
                else:
                    m = root / cat / "ground_truth" / d.name / (p.stem + "_mask.png")
                    assert m.exists(), m
                    test.append(dict(path=str(p), category=cat, label=1, mask=str(m), defect=d.name))
    return train, test


def list_visa(root=VISA_ROOT, split_csv="split_csv/1cls.csv"):
    """VisA with its official 1cls split."""
    root = Path(root)
    train, test = [], []
    with open(root / split_csv) as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["object"], r["split"], r["image"]))
    for r in rows:
        item = dict(path=str(root / r["image"]), category=r["object"])
        if r["split"] == "train":
            assert r["label"] == "normal"
            train.append(item)
        else:
            lab = int(r["label"] == "anomaly")
            item.update(label=lab, mask=str(root / r["mask"]) if lab else None, defect="anomaly" if lab else "good")
            test.append(item)
    return train, test


def list_btad(root=BTAD_ROOT):
    """BTAD (BTech_Dataset_transformed): <cat>/train/ok, <cat>/test/ok, <cat>/test/ko, masks <cat>/ground_truth/ko/<stem>.{png,bmp}."""
    root = Path(root)
    ext = (".bmp", ".png")
    train, test = [], []
    for cat in BTAD_CATEGORIES:
        for p in sorted(q for q in (root / cat / "train" / "ok").iterdir() if q.suffix.lower() in ext):
            train.append(dict(path=str(p), category=cat))
        for d in ("ok", "ko"):
            for p in sorted(q for q in (root / cat / "test" / d).iterdir() if q.suffix.lower() in ext):
                if d == "ok":
                    test.append(dict(path=str(p), category=cat, label=0, mask=None, defect="good"))
                else:
                    gt = [g for g in (root / cat / "ground_truth" / "ko").glob(p.stem + ".*") if g.suffix.lower() in ext]
                    assert len(gt) == 1, (p, gt)
                    test.append(dict(path=str(p), category=cat, label=1, mask=str(gt[0]), defect="ko"))
    return train, test


def list_dataset(name):
    return {"mvtec": list_mvtec, "visa": list_visa, "btad": list_btad}[name]()


def get_split(name):
    """The held-out normal images of every category (10% of its training images, at least 5), as absolute paths.
    The split shipped in splits/<name>_val_normal.json is the one used for all results. It was drawn once by
    sorting each category's training paths and holding out the first max(5, round(0.1 n)) of a permutation
    with numpy RandomState(0)."""
    root = DATASET_ROOTS[name]
    rel = json.load(open(SPLIT_ROOT / f"{name}_val_normal.json"))
    return {cat: [str(Path(root) / p) for p in paths] for cat, paths in rel.items()}


def load_image(path, size):
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def load_mask(path, size=256):
    """Ground-truth mask at size x size (nearest neighbor, nonzero = defect). None gives an empty mask."""
    if path is None:
        return torch.zeros(size, size, dtype=torch.uint8)
    m = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return torch.from_numpy((np.asarray(m) > 0).astype(np.uint8))


class ImageList(torch.utils.data.Dataset):
    def __init__(self, items, size, mask_size=256, with_mask=False):
        self.items, self.size, self.mask_size, self.with_mask = items, size, mask_size, with_mask

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        x = load_image(it["path"], self.size)
        if self.with_mask:
            return x, load_mask(it.get("mask"), self.mask_size)
        return x
