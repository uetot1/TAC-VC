"""Run Detection and Segmentation on the frames already checked by the tracker."""
import hashlib
import json
from pathlib import Path
import sys
import argparse
import subprocess

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
from multitask_exp.evaluate_mask_proxy import SegPredictor
from utils.segment.general import scale_image

CLASSES = {0: "person", 2: "car"}
SEG_SHA256 = "78558867515e9d9654c52ed87c40c22d90a983bea63450c611cbd8c2b13e3aa2"


def draw_box(axis, box, label, color):
    from matplotlib.patches import Rectangle

    x0, y0, x1, y1 = box
    axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color, linewidth=1.6))
    axis.text(x0, max(12, y0 - 2), label, size=8, color="white", clip_on=True,
              bbox={"facecolor": "#17202b", "edgecolor": "none", "pad": 1.5})


def preview(run, frame, boxes, masks, tracks, index):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(16, 6), layout="constrained")
    titles = ("Khung hình đầu vào", "Detection · Hộp và lớp",
              "Instance Segmentation · Mặt nạ", "Tracking · Hộp và ID")
    for axis, title in zip(axes.flat, titles):
        axis.imshow(frame)
        axis.set_title(title, fontsize=16)
        axis.set_axis_off()
    for x0, y0, x1, y1, score, cls in boxes:
        draw_box(axes[0, 1], (x0, y0, x1, y1), f"{CLASSES[int(cls)]} {score:.2f}", "#65ff85")
    if len(masks):
        resized = scale_image(masks.shape[1:], np.moveaxis(masks, 0, -1).astype(np.uint8), frame.shape)
        overlay = np.zeros((*frame.shape[:2], 4), dtype=np.float32)
        palette = ("#3ee6be", "#ffd968", "#ff74bd", "#61b5ff")
        for i, mask in enumerate(np.moveaxis(resized, -1, 0)):
            rgb = matplotlib.colors.to_rgb(palette[i % len(palette)])
            overlay[mask.astype(bool)] = (*rgb, 0.58)
        axes[1, 0].imshow(overlay)
    for track in tracks:
        draw_box(axes[1, 1], track["box"], f"ID {track['id']}", "#58e3ff")
    figure.suptitle(f"KIỂM THỬ BA TÁC VỤ · KHUNG {index:02d}", fontsize=18, fontweight="bold")
    figure.savefig(run / "ket_qua_ba_tac_vu.png", dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="Directory of zero-padded PNG frames")
    parser.add_argument("--weights", type=Path, default=Path("weights"))
    parser.add_argument("--fps", type=float, required=True)
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("outputs/demo"))
    args = parser.parse_args()
    frames = sorted(args.frames.glob("*.png"))[:args.limit]
    if not frames or args.limit < 1 or not 0 < args.fps < float("inf"):
        parser.error("Provide PNG frames, a positive limit and the source frame rate")
    seg_weights = args.weights / "yolov5s-seg.pt"
    if hashlib.sha256(seg_weights.read_bytes()).hexdigest() != SEG_SHA256:
        parser.error("Expected YOLOv5s-seg v7.0 weights")
    with Image.open(frames[0]) as first:
        width, height = first.size
    run = args.out
    run.mkdir(parents=True, exist_ok=False)
    job = dict(detector_weights=str((args.weights / "yolov5s.pt").resolve()),
               sequence=args.frames.resolve().name, codec="input-PNG", rate_index=0,
               frames=[str(p.resolve()) for p in frames], width=width, height=height,
               fps=args.fps, device="cpu")
    job_path = run / "inference_job.json"
    job_path.write_text(json.dumps(job, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(ROOT / "01_code" / "test_video.py"), "track",
                    "--job", str(job_path), "--out", str(run / "inference")], check=True)
    predictions = run / "inference" / "tracks.jsonl"
    tracked = [json.loads(line) for line in predictions.read_text(encoding="utf-8").splitlines()]
    if len(tracked) != len(job["frames"]):
        raise ValueError("Tracking and decoded frame counts differ.")

    torch.set_num_threads(1)
    segmenter = SegPredictor(str(seg_weights), torch.device("cpu"), 640, 0.25, 0.45, 300)
    results = []
    representative = None
    with torch.inference_mode():
        for index, (path, track_frame) in enumerate(zip(job["frames"], tracked)):
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            if track_frame["frame"] != index or track_frame["input_png_sha256"] != digest:
                raise ValueError(f"Decoded frame differs from tracker input: {path}")
            with Image.open(path) as input_image:
                rgb = np.asarray(input_image.convert("RGB"))
            boxes = [box for box in track_frame["detections"] if box[4] >= 0.25]
            masks, scores, classes = segmenter(rgb)
            selected = (classes == 0) | (classes == 2)
            masks = masks[selected].cpu().numpy()
            tracks = track_frame["tracks"]
            results.append({"frame": index, "input_png_sha256": digest, "boxes": boxes,
                            "mask_scores": scores[selected].tolist(), "mask_classes": classes[selected].tolist(),
                            "track_ids": [track["id"] for track in tracks]})
            if representative is None or (index == 4 and len(boxes) and len(masks) and tracks):
                representative = (rgb, boxes, masks, tracks, index)
    del segmenter
    preview(run, *representative)
    print("Preview:", run / "ket_qua_ba_tac_vu.png")
    (run / "det_seg_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"DETECTION | {len(results)} frames | {sum(len(r['boxes']) for r in results)} person/car boxes")
    print(f"SEGMENTATION | {len(results)} frames | {sum(len(r['mask_classes']) for r in results)} person/car masks")


if __name__ == "__main__":
    main()
