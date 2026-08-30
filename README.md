# DCVC-RT-VCM: uniform variable-rate training

This repository contains the reproducible code for the latest machine-task-only
DCVC-RT-VCM experiment. It fine-tunes one variable-rate DCVC-RT video model for
object detection while keeping the image codec and YOLO task network frozen.

## Current experiment

| Item | Setting |
|---|---|
| Training data | Vimeo-90K Septuplet (`sep_trainlist.txt`) |
| Validation data | held-out `sep_testlist.txt` |
| Clip | 7 frames: one frozen DMCI I-frame + six DMC P-frames |
| Crop | random `256x256`, horizontal flip during training |
| Trainable | DCVC-RT DMC + cloned YOLOv5s frontend layers `0..4` |
| Frozen | DMCI, YOLO teacher, YOLO backend |
| Base QP | one uniform integer from `[0,63]` per optimizer batch |
| DDP QP policy | rank 0 samples, then broadcasts the same base QP to every rank |
| Frame QP offsets | `[0,8,0,4,0,4,0,4]` |
| Lambda | `lambda(q) = 64 ** (q / 63)`; range `[1,64]` |
| Loss | `estimated_BPP + lambda(base_qp) * w_t * feature_MSE` |
| Feature objective | YOLOv5s layer 4, teacher RGB vs decoded-RGB clone |
| Optimizer | Adam, DMC LR `1e-6`, cloned frontend LR `1e-6` |
| Final schedule | 30 epochs, no early stopping, validation every epoch |
| Distributed setup | 2 GPUs, batch 2/GPU, global batch 4 |

Lambda is computed from the sampled **base QP**. The effective frame QP is used
only to select the hierarchical DCVC-RT QP bank.

```text
Vimeo 7-frame clip
  -> sample base QP q ~ Uniform{0,...,63}; broadcast q to all DDP ranks
  -> frozen DMCI reconstructs frame 0
  -> trainable DMC reconstructs frames 1..6 with hierarchical QP offsets
  -> frozen YOLO teacher extracts original-RGB layer-4 features
  -> trainable YOLO clone extracts decoded-RGB layer-4 features
  -> mean[R_t + lambda(q) * w_t * MSE(F_hat_t, F_t)]
  -> update DMC and cloned YOLO frontend
```

## Important files

- `train_vcm_final.py`: exact trainer used by the 30-epoch U-final run.
- `evaluate_vcm.py`: actual-bitstream BPP and YOLO mAP evaluation.
- `evaluate_hevc.py`: HEVC/x265 anchor evaluation.
- `compare_codecs_bd_rate.py`: Pareto filtering and BD comparison.
- `src/`: DCVC-RT codec, entropy coder, transforms, detector and metrics.
- `tests/`: protocol and bitstream regression checks.

Checkpoints, datasets, bitstreams and result archives are intentionally not
stored in Git.

## Data and pretrained weights

Expected Vimeo layout:

```text
vimeo_septuplet/
|-- sep_trainlist.txt
|-- sep_testlist.txt
`-- sequences/00001/0001/im1.png ... im7.png
```

Required pretrained files:

```text
cvpr2025_image.pth.tar
cvpr2025_video.pth.tar
yolov5s.pt
```

Use the official DCVC-RT CVPR 2025 image/video checkpoints and a local YOLOv5
v7.0 checkout.

## Installation

```bash
pip install -r requirements.txt

# Required only for actual-bitstream evaluation.
cd src/cpp
pip install .
cd ../..
```

## Two-GPU smoke test

```bash
torchrun --standalone --nproc_per_node=2 train_vcm_final.py \
  --vimeo_root /data/vimeo_septuplet \
  --image_ckpt /weights/cvpr2025_image.pth.tar \
  --video_ckpt /weights/cvpr2025_video.pth.tar \
  --yolo_repo /opt/yolov5 \
  --yolo_weights /weights/yolov5s.pt \
  --output_dir /tmp/dcvc_rt_vcm_smoke \
  --epochs 1 --max_train_samples 16 --max_steps 2
```

## Final 30-epoch training

```bash
torchrun --standalone --nproc_per_node=2 train_vcm_final.py \
  --vimeo_root /data/vimeo_septuplet \
  --image_ckpt /weights/cvpr2025_image.pth.tar \
  --video_ckpt /weights/cvpr2025_video.pth.tar \
  --yolo_repo /opt/yolov5 \
  --yolo_weights /weights/yolov5s.pt \
  --output_dir /output/u_final_uniform_lambda_1_64_30epoch \
  --epochs 30 \
  --lambda_min 1 --lambda_max 64 \
  --qp_min 0 --qp_max 63 \
  --p_frames 6 --crop_size 256 \
  --batch_per_gpu 2 --grad_accum 1 \
  --lr_video 1e-6 --lr_yolo 1e-6 \
  --early_stopping_patience 0 \
  --max_val_samples 100 \
  --val_qps 0,21,42,63
```

Every epoch runs the complete 100-sample validation subset independently at
each of the four fixed QPs (400 sequence evaluations). Per-QP `R`, feature
distortion, `lambda*wD`, and `lambda*wD/R` are saved in `qp_diagnostics.csv`.

Optional Comet logging:

```bash
pip install comet_ml
export COMET_API_KEY=...
# Add: --comet 1 --comet_project dcvc-rt-vcm-uniform-1-64-30epoch
```

Resume only from a complete-epoch `last.pth.tar` produced by the same setup:

```bash
torchrun --standalone --nproc_per_node=2 train_vcm_final.py \
  ...same arguments... \
  --resume /output/u_final_uniform_lambda_1_64_30epoch/last.pth.tar
```

## Outputs and checkpoint selection

The trainer writes `last.pth.tar`, proxy `best.pth.tar`, `history.jsonl`,
`history.csv`, per-epoch JSON metrics and per-epoch loss/BPP/feature-MSE plots.

`best.pth.tar` is selected by fixed-protocol validation loss. It is a
**proxy-best checkpoint**, not proof of the best rate-mAP point. Final model
selection must use a held-out annotated VCM validation set, actual bitstreams,
the same YOLO evaluator and a fixed QP grid. Do not select an epoch on the
SFU-HW Class-D final test set.

## Actual-bitstream evaluation

```bash
python evaluate_vcm.py --mode codec \
  --data-dir /data/vcm_eval \
  --dataset-manifest /data/vcm_eval/manifest.json \
  --image-ckpt /weights/cvpr2025_image.pth.tar \
  --video-ckpt /output/u_final_uniform_lambda_1_64_30epoch/best.pth.tar \
  --qps 0 12 24 36 48 63 \
  --reset-interval 32 --minimum-sequence-frames 65 \
  --force-zero-thres 0.12 --codec-precision fp16 \
  --yolov5-repo /opt/yolov5 --yolov5-weights /weights/yolov5s.pt \
  --detector-size 640 --confidence-threshold 0.001 \
  --nms-iou-threshold 0.6 --max-detections 300 \
  --method-name proposed_u_final_uniform_1_64 \
  --output-dir /output/proposed_u_final \
  --bitstream-dir /output/bitstreams
```

The primary report is `mAP@[0.5:0.95]` versus actual BPP. BD-rate must be
computed only over the common quality interval without extrapolation.

## L experiment: ultra-low-rate coverage

The L ablation starts clean from the same official DCVC-RT pretrained weights;
it does not resume a U/S/epoch-14 checkpoint. It keeps the codec and evaluation
protocol unchanged, lowers only the lambda endpoint to `0.5`, and uses static
three-band base-QP sampling. This is an experiment, not a claim that low-rate
coverage improves until actual `BPP@QP0` is below the U reference.

```bash
torchrun --standalone --nproc_per_node=2 train_vcm_final.py \
  --vimeo_root /data/vimeo_septuplet \
  --image_ckpt /weights/cvpr2025_image.pth.tar \
  --video_ckpt /weights/cvpr2025_video.pth.tar \
  --yolo_repo /opt/yolov5 --yolo_weights /weights/yolov5s.pt \
  --output_dir /output/l_clean_three_band_lambda_0_5_64_30epoch \
  --epochs 30 --early_stopping_patience 0 --save_every 1 \
  --lambda_min 0.5 --lambda_max 64 \
  --qp_min 0 --qp_max 63 --qp_sampling three_band \
  --p_frames 6 --crop_size 256 \
  --batch_per_gpu 2 --grad_accum 1 \
  --lr_video 1e-6 --lr_yolo 1e-6 \
  --max_val_samples 100 --val_qps 0,8,48,63
```

`three_band` samples `[0,8]`, `[9,32]`, and `[33,63]` with probabilities
`0.25`, `0.40`, and `0.35`. Rank 0 samples one base QP and broadcasts it to all
DDP ranks. `sampler_10000_check.json` verifies the distribution before train.
Every complete epoch is saved under `checkpoints/` with optimizer, AMP scaler,
RNG state, histograms, lambda metadata, and global/optimizer steps.
