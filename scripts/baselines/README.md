# Baselines: INP-Former and Dinomaly

The paper runs INP-Former and Dinomaly with the authors' code and evaluates their anomaly maps with our metric code, on our test lists,
with strict and with loose masks. MVTec AD and VisA use the authors' released multi-class weights. On BTAD, which neither method reports,
both are trained with the authors' code and default settings.

## 1. Code

```bash
git clone https://github.com/luow23/INP-Former && (cd INP-Former && git checkout 17d2653)
git clone https://github.com/guojiajeremy/Dinomaly && (cd Dinomaly && git checkout 1f252be)
```

Install their requirements and put the DINOv2 backbone weights where their code expects them (`backbones/weights/`), as described in
their READMEs. Download their released multi-class weights for MVTec AD and VisA from the links in their READMEs.

## 2. Training on BTAD

Both training scripts are copied once and changed in a few lines (product list, plus for Dinomaly the GPU index, the final save of the
weights, which is commented out in their script, and a two-line shim for `pandas.DataFrame.append`, which pandas 2 removed).
Model, training settings and evaluation are unchanged.

```bash
python scripts/baselines/btad_mvtec_view.py /path/to/BTAD_mvtec     # MVTec-style view of BTAD (symbolic links)

cd INP-Former
cp INP_Former_Multi_Class.py INP_Former_BTAD.py && git apply /path/to/afr/scripts/baselines/inp_former_btad.patch
python INP_Former_BTAD.py --dataset BTAD --data_path /path/to/BTAD_mvtec --phase train --save_name INP-Former-BTAD

cd ../Dinomaly
cp dinomaly_mvtec_uni.py dinomaly_btad_uni.py && git apply /path/to/afr/scripts/baselines/dinomaly_btad.patch
python dinomaly_btad_uni.py --data_path /path/to/BTAD_mvtec --save_dir ./saved_results --save_name dinomaly_btad_uni
```

## 3. Anomaly maps on our test lists

`baseline_maps.py` builds each method's model as their test script does, loads the weights, and computes their anomaly map and image
score for every image of our `test.pt` (run `python -m afr.features --dataset <dataset>` first).

```bash
python scripts/baselines/baseline_maps.py --method inp      --repo INP-Former --weights <INP-Former MVTec AD weights> --dataset mvtec --tag released
python scripts/baselines/baseline_maps.py --method dinomaly --repo Dinomaly   --weights <Dinomaly MVTec AD weights>   --dataset mvtec --tag dinomaly
# BTAD, trained above
python scripts/baselines/baseline_maps.py --method inp      --repo INP-Former --weights INP-Former/saved_results/<run>/model.pth --dataset btad --tag inptrained
python scripts/baselines/baseline_maps.py --method dinomaly --repo Dinomaly   --weights Dinomaly/saved_results/dinomaly_btad_uni/model.pth --dataset btad --tag dinomalytrained
```

## 4. Evaluation and paired bootstrap

```bash
python -m afr.evaluate --dataset mvtec --save-maps                                   # AFR crop maps
python scripts/baselines/evaluate_baselines.py --dataset mvtec --maps released dinomaly
python scripts/bootstrap.py --dataset mvtec --baselines released dinomaly           # 300 replicates, strict masks
# expected 95% interval of AFR minus the stronger baseline (mAD): MVTec AD [0.63, 0.99], VisA [1.42, 1.88], BTAD [0.83, 2.08]
```

Expected mAD on the crop (strict / loose masks):

| | MVTec AD | VisA | BTAD |
|---|---|---|---|
| Dinomaly   | 89.36 / 90.16 | 83.90 / 85.01 | 86.77 / 87.12 |
| INP-Former | 89.66 / 90.43 | 83.76 / 84.85 | 85.88 / 86.17 |
| AFR        | 90.48 / 91.25 | 85.48 / 86.57 | 88.17 / 88.61 |

The published Dinomaly and INP-Former numbers on MVTec AD and VisA are consistent with loose masks. BTAD baselines are our training runs,
so they vary somewhat with the training run.
