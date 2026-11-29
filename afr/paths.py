"""Where the datasets live and where outputs are written. Override with environment variables."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("AFR_DATA_ROOT", REPO / "data"))
MVTEC_ROOT = Path(os.environ.get("AFR_MVTEC_ROOT", DATA_ROOT / "mvtec_anomaly_detection"))
VISA_ROOT = Path(os.environ.get("AFR_VISA_ROOT", DATA_ROOT / "VisA_20220922"))
BTAD_ROOT = Path(os.environ.get("AFR_BTAD_ROOT", DATA_ROOT / "BTAD" / "BTech_Dataset_transformed"))
DATASET_ROOTS = {"mvtec": MVTEC_ROOT, "visa": VISA_ROOT, "btad": BTAD_ROOT}

WORK = Path(os.environ.get("AFR_WORK", REPO / "work"))   # everything the code writes
FEAT_ROOT = WORK / "features"                            # <dataset>/<feature>/{train,val_normal,test,stats}.pt
RUNS_ROOT = WORK / "runs"                                # trained flow models
PASS_ROOT = WORK / "passes"                              # per-level standardized residuals of a model
RESULTS_ROOT = WORK / "results"                          # metric tables
SPLIT_ROOT = REPO / "splits"                             # fixed held-out normal images (paths relative to the dataset root)
