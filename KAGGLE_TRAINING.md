# Kaggle run: U-final, uniform QP 0-63, lambda 1-64

Use a Kaggle notebook with two T4 GPUs. Add Vimeo-90K Septuplet, the official
DCVC-RT image/video checkpoints and a YOLOv5 v7.0 checkout as input datasets.

## 1. Clone and verify inputs

```python
from pathlib import Path
import subprocess

PROJECT = Path('/kaggle/working/DCVC-RT')
if not PROJECT.exists():
    subprocess.run([
        'git', 'clone', 'https://github.com/uetot1/DCVC-RT.git', str(PROJECT)
    ], check=True)

VIMEO = Path('/kaggle/input/vimeo-90k/vimeo_septuplet')
IMAGE_CKPT = Path('/kaggle/input/pre-trained-model/cvpr2025_image.pth.tar')
VIDEO_CKPT = Path('/kaggle/input/pre-trained-model/cvpr2025_video.pth.tar')
YOLO_REPO = Path('/kaggle/input/yolov5-v7/yolov5')
YOLO_WEIGHTS = Path('/kaggle/input/yolov5-v7/yolov5s.pt')

required = [
    VIMEO / 'sequences', VIMEO / 'sep_trainlist.txt',
    VIMEO / 'sep_testlist.txt', IMAGE_CKPT, VIDEO_CKPT,
    YOLO_REPO / 'hubconf.py', YOLO_WEIGHTS,
]
assert not [str(path) for path in required if not path.exists()]
```

```python
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
print([torch.cuda.get_device_name(i) for i in range(2)])
```

## 2. Optional Comet setup

Create and enable the Kaggle secret `COMET_API_KEY`:

```python
import os
from kaggle_secrets import UserSecretsClient

os.environ['COMET_API_KEY'] = UserSecretsClient().get_secret('COMET_API_KEY')
```

Install Comet only when it is used:

```python
!pip install -q comet_ml
```

## 3. Smoke test

```python
import subprocess

smoke = [
    'torchrun', '--standalone', '--nproc_per_node=2', str(PROJECT / 'train_vcm_final.py'),
    '--dcvc_rt', str(PROJECT),
    '--vimeo_root', str(VIMEO),
    '--image_ckpt', str(IMAGE_CKPT), '--video_ckpt', str(VIDEO_CKPT),
    '--yolo_repo', str(YOLO_REPO), '--yolo_weights', str(YOLO_WEIGHTS),
    '--output_dir', '/kaggle/working/u_final_smoke',
    '--epochs', '1', '--max_train_samples', '16', '--max_val_samples', '8',
    '--max_steps', '2',
]
subprocess.run(smoke, check=True)
```

## 4. Final 30-epoch run

```python
OUTPUT = Path('/kaggle/working/u_final_uniform_lambda_1_64_30epoch')
last = OUTPUT / 'last.pth.tar'

command = [
    'torchrun', '--standalone', '--nproc_per_node=2', str(PROJECT / 'train_vcm_final.py'),
    '--dcvc_rt', str(PROJECT),
    '--vimeo_root', str(VIMEO),
    '--image_ckpt', str(IMAGE_CKPT), '--video_ckpt', str(VIDEO_CKPT),
    '--yolo_repo', str(YOLO_REPO), '--yolo_weights', str(YOLO_WEIGHTS),
    '--output_dir', str(OUTPUT),
    '--epochs', '30', '--early_stopping_patience', '0',
    '--lambda_min', '1', '--lambda_max', '64',
    '--qp_min', '0', '--qp_max', '63',
    '--p_frames', '6', '--crop_size', '256',
    '--batch_per_gpu', '2', '--grad_accum', '1',
    '--lr_video', '1e-6', '--lr_yolo', '1e-6',
    '--max_val_samples', '100',
    '--val_qps', '0,21,42,63',
    '--comet', '1', '--comet_project', 'dcvc-rt-vcm-uniform-1-64-30epoch',
]
if last.exists():
    command += ['--resume', str(last)]

subprocess.run(command, check=True)
```

The training QP is sampled uniformly by rank 0 and broadcast to both GPUs.
Every epoch validates all 100 held-out samples separately at each fixed QP,
so `0,21,42,63` means four complete passes (400 sequence evaluations). Setting
`early_stopping_patience=0` disables early stopping, so a complete run reaches
exactly 30 epochs.

## 5. Files to save

```python
import shutil

archive = shutil.make_archive(
    '/kaggle/working/u_final_uniform_lambda_1_64_30epoch',
    'zip', root_dir=OUTPUT,
)
print(archive)
```

Keep `last.pth.tar`, `best.pth.tar`, `history.csv`, `history.jsonl`,
`qp_diagnostics.csv`,
`epoch_metrics/`, and `epoch_plots/`. `best.pth.tar` is proxy-best by validation
loss; run actual-bitstream validation before calling it the final RD checkpoint.
