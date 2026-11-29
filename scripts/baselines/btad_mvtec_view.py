"""MVTec-AD-style view of BTAD for INP-Former's and Dinomaly's data loaders (symbolic links only):
<out>/<product>/train/good, <product>/test/good, <product>/test/ko, <product>/ground_truth/ko/<stem>.png.
Product 03's masks are .bmp files; their links are named .png (PIL reads the content, not the name).
Usage: python scripts/baselines/btad_mvtec_view.py <out folder>"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from afr.data import list_btad  # noqa: E402

out = Path(sys.argv[1])
train, test = list_btad()
n = 0
for it in train:
    p = Path(it["path"])
    d = out / it["category"] / "train" / "good"
    d.mkdir(parents=True, exist_ok=True)
    (d / p.name).symlink_to(p)
    n += 1
for it in test:
    p = Path(it["path"])
    d = out / it["category"] / "test" / ("good" if it["label"] == 0 else "ko")
    d.mkdir(parents=True, exist_ok=True)
    (d / p.name).symlink_to(p)
    if it["label"] == 1:
        g = out / it["category"] / "ground_truth" / "ko"
        g.mkdir(parents=True, exist_ok=True)
        (g / (p.stem + ".png")).symlink_to(it["mask"])
    n += 1
print("links:", n)
