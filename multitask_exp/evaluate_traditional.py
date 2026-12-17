"""Traditional-codec anchors on both task axes, so the RD figure has more than two curves.

The paper compares four methods and only one of them is a standard codec (HEVC/x265).
A reader of a codec paper expects the standard ladder -- AVC, HEVC, and ideally VVC -- so
the gain is read against the progression of the field, not against a single point. This
script produces those anchors on the SAME evaluation protocol as everything else:

* the coding path (RGB -> YUV -> encode -> decode -> RGB) is the one in ``evaluate_hevc.py``,
  imported unchanged, so the x265 curve reproduces the existing anchor exactly;
* x264 mirrors those settings one for one (Low-Delay-P: one leading I-frame, no B-frames,
  fixed GOP, scenecut off), so AVC and HEVC differ by the codec and nothing else;
* the detection scoring is ``evaluate_hevc.evaluate_reconstructions`` and the segmentation
  scoring is ``multitask_exp.evaluate_mask_proxy``, so both axes carry metadata identical to
  the neural results and BD-rate accepts every pair.

VVenC uses GOP 1 with no future references; VVdeC decodes the elementary stream.
"""

import argparse
import time
import os
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from dcvc_rt.src.models.yolov5_extractor import load_yolov5
from dcvc_rt.src.utils.detection_map import DetectionMAP
from dcvc_rt.src.utils.evaluation_protocol import (ALL_FRAMES_PROTOCOL, dataset_summary,
                                                   detector_config, evaluation_id)
from dcvc_rt.src.utils.vcm_eval_dataset import AnnotatedVideoDataset
from evaluate_hevc import (evaluate_reconstructions, raw_frame_bytes, resolve_executable,
                           rgb_to_yuv, run_command, safe_name, write_concat_file, x265_decode,
                           x265_encode, x265_profile, x265_version, yuv_to_rgb_frames)
from multitask_exp.evaluate_mask_proxy import (COMPARISON_SCOPE, SegPredictor,
                                               make_reference, score_decoded_frame,
                                               segmentation_config)
from multitask_exp.mask_map import MaskMAP

MIN_RATE_POINT_COUNT = 4


def x264_encode(encoder, sequence, input_yuv, bitstream_path, qp, bit_depth, chroma_format,
                preset, extra_arguments):
    """Same coding structure as x265_encode, so AVC and HEVC differ only by the standard."""
    rounded_fps = int(round(sequence.fps))
    if abs(sequence.fps - rounded_fps) > 1e-6:
        raise ValueError(f"x264 requires an integer frame rate; {sequence.name} uses {sequence.fps}")
    if chroma_format != "420" or bit_depth != 8:
        raise ValueError("This x264 path is built for the project's 8-bit 4:2:0 anchors")
    bitstream_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        encoder,
        "--input-res", f"{sequence.width}x{sequence.height}",
        "--fps", str(rounded_fps),
        "--frames", str(sequence.frame_count),
        "--input-csp", "i420",
        "--input-depth", str(bit_depth),
        "--profile", "high",
        "--qp", str(qp),
        "--preset", preset,
        # Low-Delay P, mirroring the HEVC anchor.
        "--bframes", "0",
        "--keyint", str(sequence.frame_count),
        "--min-keyint", str(sequence.frame_count),
        "--no-scenecut",
        # No --repeat-headers: that is an x265 option. x264 writes SPS/PPS with every IDR,
        # and this structure has exactly one, so the stream is self-contained anyway.
        "--log-level", "warning",
        *extra_arguments,
        "--output", str(bitstream_path),
        str(input_yuv),
    ]
    return run_command(command, f"x264 encode for {sequence.name} at QP {qp}")


def vvenc_encode(encoder, sequence, input_yuv, bitstream_path, qp, bit_depth, chroma_format,
                 preset, extra_arguments):
    if chroma_format != "420":
        raise ValueError("vvencapp codes 4:2:0")
    bitstream_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        encoder,
        "--input", str(input_yuv),
        "--size", f"{sequence.width}x{sequence.height}",
        "--framerate", str(int(round(sequence.fps))),
        "--frames", str(sequence.frame_count),
        "--format", f"yuv420{'_10' if bit_depth == 10 else ''}",
        "--internal-bitdepth", str(bit_depth),
        "--qp", str(qp),
        "--preset", preset,
        "--additional", "IntraPeriod=32:GOPSize=32:PerceptQPA=0",
        *extra_arguments,
        "--output", str(bitstream_path),
    ]
    return run_command(command, f"vvenc encode for {sequence.name} at QP {qp}")


def ffmpeg_decode(ffmpeg, sequence, bitstream_path, reconstructed_yuv, bit_depth, chroma_format):
    """Decode any elementary stream FFmpeg understands into the shared raw-YUV path."""
    pixel_format = {("420", 8): "yuv420p", ("420", 10): "yuv420p10le"}[(chroma_format, bit_depth)]
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(bitstream_path),
        "-frames:v", str(sequence.frame_count), "-pix_fmt", pixel_format,
        "-f", "rawvideo", "-y", str(reconstructed_yuv),
    ]
    errors = run_command(command, f"FFmpeg decode for {sequence.name}")
    # FFmpeg can conceal damaged pictures and still exit zero with a full output file.
    if errors.strip():
        raise RuntimeError(f"{sequence.name}: FFmpeg reported decode errors:\n{errors[-4000:]}")
    expected = raw_frame_bytes(sequence.width, sequence.height, bit_depth,
                               chroma_format) * sequence.frame_count
    if reconstructed_yuv.stat().st_size != expected:
        raise RuntimeError(f"{sequence.name}: decoded {reconstructed_yuv.stat().st_size} bytes, "
                           f"expected {expected}")


def vvdec_decode(ffmpeg, sequence, bitstream_path, reconstructed_yuv, bit_depth, chroma_format):
    decoder = resolve_executable(os.environ.get("VVDEC_BIN", "vvdecapp"), "VVdeC")
    run_command([decoder, "-b", str(bitstream_path), "-o", str(reconstructed_yuv), "-t", "2"],
                f"vvdec decode for {sequence.name}")
    expected = raw_frame_bytes(sequence.width, sequence.height, bit_depth,
                               chroma_format) * sequence.frame_count
    if reconstructed_yuv.stat().st_size != expected:
        raise RuntimeError(f"{sequence.name}: vvdec output size {reconstructed_yuv.stat().st_size}, expected {expected}")


def reference_encode(encoder, sequence, input_yuv, bitstream_path, qp, bit_depth,
                     chroma_format, preset, extra_arguments):
    """Official reference applications share raw YUV input and emit real bitstreams."""
    if (bit_depth, chroma_format) != (8, "420"):
        raise ValueError("Reference benchmark is configured for 8-bit YUV420")
    config = os.environ.get("REFERENCE_ENCODER_CONFIG")
    if not config or not Path(config).is_file():
        raise FileNotFoundError("Set REFERENCE_ENCODER_CONFIG to the matching official cfg")
    cached=os.environ.get('REFERENCE_PREENCODED_MANIFEST')
    if cached:
        if not Path(encoder).name.lower().startswith('encoderapp') or extra_arguments:
            raise ValueError('Cached bitstream requires the unchanged VTM reference configuration')
        from multitask_exp.reference_bitstream_cache import restore
        return restore(cached,sequence,qp,input_yuv,config,
                       os.environ.get('REFERENCE_CODEC_VERSION'),bitstream_path)
    bitstream_path.parent.mkdir(parents=True, exist_ok=True)
    name = Path(encoder).name.lower()
    if name.startswith("lencod"):
        recon = bitstream_path.with_suffix(".recon.yuv")
        parameters = {
            "InputFile": input_yuv, "OutputFile": bitstream_path, "ReconFile": recon,
            "SourceWidth": sequence.width, "SourceHeight": sequence.height,
            "FrameRate": sequence.fps, "FramesToBeEncoded": sequence.frame_count,
            "NumberBFrames": 0, "QPISlice": qp, "QPPSlice": qp, "QPBSlice": qp,
            "Log2MaxFNumMinus4": -1,
        }
        command = [encoder, "-d", config]
        for key, value in parameters.items():
            command.extend(["-p", f"{key}={value}"])
    else:
        recon = bitstream_path.with_suffix(".recon.yuv")
        command = [encoder, "-c", config, "-i", input_yuv, "-b", bitstream_path,
                   "-o", recon, "-wdt", sequence.width, "-hgt", sequence.height,
                   "-fr", int(round(sequence.fps)), "-f", sequence.frame_count,
                   "-q", qp, "--InputBitDepth=8", "--InternalBitDepth=8",
                   "--OutputBitDepth=8", "--ConformanceWindowMode=1"]
    run_command(list(map(str, command)) + extra_arguments,
                f"reference encode for {sequence.name} at QP {qp}")
    if not bitstream_path.is_file() or bitstream_path.stat().st_size == 0:
        raise RuntimeError(f"{sequence.name}: reference encoder emitted no bitstream")


def vtm_decode(ffmpeg, sequence, bitstream_path, reconstructed_yuv, bit_depth, chroma_format):
    decoder = resolve_executable(os.environ.get("REFERENCE_DECODER_BIN", "DecoderAppStatic"),
                                 "VTM DecoderAppStatic")
    run_command([decoder, "-b", str(bitstream_path), "-o", str(reconstructed_yuv)],
                f"VTM decode for {sequence.name}")
    expected = raw_frame_bytes(sequence.width, sequence.height, bit_depth,
                               chroma_format) * sequence.frame_count
    if reconstructed_yuv.stat().st_size != expected:
        raise RuntimeError(f"{sequence.name}: VTM decode size mismatch")


ENCODERS = {
    # name: (default binary, encode function, decode function, default preset, label)
    "x265": ("x265", x265_encode, x265_decode, "medium", "HEVC (x265)"),
    "x264": ("x264", x264_encode, ffmpeg_decode, "medium", "AVC (x264)"),
    "vvenc": ("vvencapp", vvenc_encode, vvdec_decode, "medium", "VVC (vvenc)"),
    "jm": ("lencod", reference_encode, ffmpeg_decode, "reference", "AVC (JM-19.0)"),
    "hm": ("TAppEncoderStatic", reference_encode, ffmpeg_decode, "reference",
           "HEVC (HM-16.25)"),
    "vtm": ("EncoderAppStatic", reference_encode, vtm_decode, "reference",
            "VVC (VTM-17.0)"),
}


def box_scoring_arguments(detector, evaluator, dataset, sequence, frames, args, first_image_id,
                          qp):
    """Positional arguments for evaluate_hevc.evaluate_reconstructions, in its order.

    Built in one place so the self-check can bind them against the real signature: a call
    that missed three required parameters once passed every paper check and only failed on
    Kaggle, after the encodes.
    """
    return (detector, evaluator, dataset, sequence, frames, args.detector_size, first_image_id,
            "all-frames", f"{args.method_name}: QP {qp} YOLO {sequence.name}",
            args.detector_batch_size)


def load_png(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def score_masks(predictor, reference, dataset, sequence, frames, evaluator, first_image_id,
                sequence_evaluator, task_timing):
    image_id = first_image_id
    for frame_index, decoded_path in enumerate(frames):
        decoded_uint8 = load_png(decoded_path)
        predicted_masks, scores, classes, target_masks, target_classes = score_decoded_frame(
            predictor, reference, dataset, sequence, frame_index, decoded_uint8, task_timing)
        for metric in (evaluator, sequence_evaluator):
            metric.add(image_id=image_id, predicted_masks=predicted_masks,
                       predicted_scores=scores, predicted_classes=classes,
                       target_masks=target_masks, target_classes=target_classes)
        image_id += 1
    return image_id


def evaluate(args):
    if len(args.qps) < MIN_RATE_POINT_COUNT or len(set(args.qps)) != len(args.qps):
        raise ValueError("At least four distinct QPs are required")
    axes = ("box", "mask") if args.axis == "both" else (args.axis,)
    if "mask" in axes and not torch.cuda.is_available():
        raise RuntimeError("The task models need CUDA for a run of this size")

    binary, encode, decode, default_preset, label = ENCODERS[args.encoder]
    encoder = resolve_executable(args.encoder_binary or binary, args.encoder)
    ffmpeg = resolve_executable(args.ffmpeg, "FFmpeg")
    preset = args.preset or default_preset
    device = torch.device(f"cuda:{args.cuda_index}")
    dataset = AnnotatedVideoDataset(args.data_dir, args.dataset_manifest)
    sequences = list(dataset)
    parent_evaluation_id = evaluation_id(dataset, sequences)
    if args.sequence_name:
        sequences = [sequence for sequence in sequences if sequence.name == args.sequence_name]
        if len(sequences) != 1:
            raise ValueError(f"Unknown or ambiguous sequence: {args.sequence_name}")
    if args.max_sequences is not None:
        sequences = sequences[: args.max_sequences]

    detector = seg_predictor = reference = None
    ground_truth = None
    if "box" in axes:
        detector = load_yolov5(args.task_model, repository=args.yolov5_repo,
                               weights=args.yolov5_weights).to(device).eval()
        for parameter in detector.parameters():
            parameter.requires_grad_(False)
        detector.conf = args.confidence_threshold
        detector.iou = args.nms_iou_threshold
        detector.max_det = args.max_detections
    if "mask" in axes:
        seg_predictor = SegPredictor(args.seg_weights, device, args.seg_detector_size,
                                     args.seg_confidence, args.seg_nms_iou, args.max_detections)
        reference, ground_truth = make_reference(argparse.Namespace(
            ground_truth=args.ground_truth, gt_masks_dir=args.gt_masks_dir,
            detector_size=args.seg_detector_size), device)

    work = Path(args.work_dir) / safe_name(args.method_name)
    points = {axis: [] for axis in axes}
    progress_path = Path(args.output_dir) / f"{safe_name(args.method_name)}_progress.json"
    progress_identity = {
        "evaluation_id": evaluation_id(dataset, sequences),
        "encoder": args.encoder, "reference_version": os.environ.get("REFERENCE_CODEC_VERSION"),
        "axes": axes, "qps": tuple(args.qps),
    }
    if args.encoder == "jm":
        progress_identity["jm_frame_num_auto"] = True
    if progress_path.is_file():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if any(progress.get(key) != list(value) if isinstance(value, tuple)
               else progress.get(key) != value for key, value in progress_identity.items()):
            raise ValueError(f"Progress belongs to another evaluation: {progress_path}")
        for axis in axes:
            points[axis] = progress["points"][axis]
            if len({p["qp"] for p in points[axis]}) != len(points[axis]):
                raise ValueError(f"Repeated QP in {progress_path}")
            for point in points[axis]:
                records = point.get("sequences", [])
                if (point["qp"] not in args.qps or
                        {r.get("name") for r in records} != {s.name for s in sequences}):
                    raise ValueError(f"Invalid QP or sequence set in {progress_path}")
                for record in records:
                    pixels = record["coded_frames"] * record["width"] * record["height"]
                    if (record.get("evaluated_images") != record["coded_frames"] or
                            not np.isclose(record["actual_bpp"],
                                           record["actual_bits"] / pixels, rtol=1e-8)):
                        raise ValueError(f"Invalid rate or frame count in {progress_path}")
    for qp in (reversed(args.qps) if args.encoder == "vtm" else args.qps):
        if all(any(point["qp"] == qp for point in points[axis]) for axis in axes):
            print(f"Resume skip QP {qp}", flush=True)
            continue
        evaluators = {"box": DetectionMAP() if "box" in axes else None,
                      "mask": MaskMAP() if "mask" in axes else None}
        records = {axis: [] for axis in axes}
        image_ids = {axis: 0 for axis in axes}
        for sequence in sequences:
            folder = work / f"qp_{qp:02d}" / safe_name(sequence.name)
            folder.mkdir(parents=True, exist_ok=True)
            source_yuv, bitstream = folder / "source.yuv", folder / "stream.bin"
            decoded_yuv, decoded_dir = folder / "decoded.yuv", folder / "decoded"

            write_concat_file(sequence, folder / "frames.ffconcat")
            rgb_to_yuv(ffmpeg, sequence, folder / "frames.ffconcat", source_yuv,
                       args.bit_depth, args.chroma_format)
            encode_start = time.perf_counter()
            cached_timing=encode(encoder, sequence, source_yuv, bitstream, qp, args.bit_depth,
                   args.chroma_format, preset, [])
            encode_seconds = cached_timing['encode_seconds'] if isinstance(cached_timing,dict) else time.perf_counter() - encode_start
            decode_start = time.perf_counter()
            decode(ffmpeg, sequence, bitstream, decoded_yuv, args.bit_depth, args.chroma_format)
            decode_seconds = time.perf_counter() - decode_start
            if isinstance(cached_timing,dict):
                from multitask_exp.reference_bitstream_cache import verify_reconstruction
                cached_timing['decoded_yuv_sha256']=verify_reconstruction(cached_timing,decoded_yuv)
            frames = yuv_to_rgb_frames(ffmpeg, sequence, decoded_yuv, decoded_dir,
                                       args.bit_depth, args.chroma_format)

            actual_bits = bitstream.stat().st_size * 8
            rate = {
                "name": sequence.name, "actual_bits": int(actual_bits),
                "actual_bpp": actual_bits / (sequence.frame_count * sequence.width * sequence.height),
                "kbps": actual_bits * sequence.fps / (1000.0 * sequence.frame_count),
                "fps": sequence.fps, "width": sequence.width, "height": sequence.height,
                "coded_frames": sequence.frame_count,
                "encode_seconds": encode_seconds, "decode_seconds": decode_seconds,
                "encode_seconds_per_frame": encode_seconds / sequence.frame_count,
                "decode_seconds_per_frame": decode_seconds / sequence.frame_count,
            }
            if isinstance(cached_timing,dict):rate.update(cached_timing)
            if "box" in axes:
                per_sequence = DetectionMAP()
                task_timing = {"task_seconds": 0.0}
                image_ids["box"] = evaluate_reconstructions(
                    *box_scoring_arguments(detector, evaluators["box"], dataset, sequence,
                                           frames, args, image_ids["box"], qp),
                    sequence_evaluator=per_sequence, task_timing=task_timing)
                records["box"].append({**rate, **task_timing,
                                       "task_seconds_per_frame": task_timing["task_seconds"] / sequence.frame_count,
                                       **per_sequence.compute()})
            if "mask" in axes:
                per_sequence = MaskMAP()
                task_timing = {"task_seconds": 0.0}
                image_ids["mask"] = score_masks(seg_predictor, reference, dataset, sequence, frames,
                                                evaluators["mask"], image_ids["mask"], per_sequence,
                                                task_timing)
                records["mask"].append({**rate, **task_timing,
                                        "task_seconds_per_frame": task_timing["task_seconds"] / sequence.frame_count,
                                        **per_sequence.compute()})
            print(f"  qp {qp:2d} {sequence.name:<20} bpp {rate['actual_bpp']:.5f}" +
                  "".join(f"  {axis} map50 {records[axis][-1]['map50']:.4f}" for axis in axes),
                  flush=True)
            source_yuv.unlink(missing_ok=True)
            decoded_yuv.unlink(missing_ok=True)
            shutil.rmtree(decoded_dir, ignore_errors=True)

        for axis in axes:
            group = records[axis]
            total_bits = sum(r["actual_bits"] for r in group)
            total_pixels = sum(r["coded_frames"] * r["width"] * r["height"] for r in group)
            total_duration = sum(r["coded_frames"] / r["fps"] for r in group)
            points[axis].append({
                "qp": qp, "actual_bits": int(total_bits),
                "actual_bpp": float(total_bits / total_pixels),
                "kbps": float(total_bits / total_duration / 1000.0),
                "coded_frames": int(sum(r["coded_frames"] for r in group)),
                **evaluators[axis].compute(), "sequences": group,
            })
            print(f"qp {qp:2d} TOTAL {axis}  bpp {points[axis][-1]['actual_bpp']:.5f}  "
                  f"map50 {points[axis][-1]['map50']:.4f}", flush=True)
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = progress_path.with_suffix(".part")
        temporary.write_text(json.dumps({**progress_identity, "points": points},
                                        allow_nan=False), encoding="utf-8")
        temporary.replace(progress_path)

    codec_config = {
        "encoder": args.encoder, "encoder_version": (x265_version(encoder)
            if args.encoder == "x265" else os.environ.get("REFERENCE_CODEC_VERSION", "n/a")),
        "qps": list(args.qps), "preset": preset, "bit_depth": args.bit_depth,
        "chroma_format": args.chroma_format,
        "coding_structure": ("official lowdelay_P configuration"
                             if args.encoder in ("jm", "hm", "vtm") else
                             "GOP 1 low-delay, one leading I-frame"
                             if args.encoder == "vvenc" else
                             "Low-Delay-P: one leading I-frame, no B-frames, scenecut disabled"),
        "color_pipeline": "RGB -> BT.709 YUV -> encode -> decode -> RGB",
    }
    if args.encoder == "jm":
        codec_config["jm_frame_num_auto"] = True
    for axis in axes:
        if axis == "box":
            task_metadata = {
                "task": "object_detection", "task_model": args.task_model,
                "ground_truth": "normalized YOLO labels from evaluation manifest",
                "comparison_scope": "end-to-end VCM system",
                "detector_config": detector_config(args.task_model, args.detector_size,
                                                   args.confidence_threshold,
                                                   args.nms_iou_threshold, args.max_detections,
                                                   args.yolov5_weights),
                "machine_frontend": {"type": "pretrained_yolov5_frontend"},
            }
            suffix = "results"
        else:
            seg_config = segmentation_config(seg_predictor, argparse.Namespace(
                detector_size=args.seg_detector_size, confidence_threshold=args.seg_confidence,
                nms_iou_threshold=args.seg_nms_iou, max_detections=args.max_detections))
            task_metadata = {
                "task": "instance_segmentation", "task_model": "yolov5s-seg",
                "ground_truth": ground_truth, "comparison_scope": COMPARISON_SCOPE,
                "detector_config": seg_config,
                "machine_frontend": {"type": "frozen_pretrained_yolov5_seg",
                                     "task_backend_weights_id": seg_config["weights_id"]},
            }
            suffix = "mask_results"
        output = {
            "schema_version": 7, "method": args.method_name, "codec": label,
            "codec_config": codec_config, "protocol": ALL_FRAMES_PROTOCOL,
            "rate_source": f"complete {label} elementary stream bytes including headers",
            "rate_points": len(points[axis]),
            "evaluation_id": evaluation_id(dataset, sequences),
            "parent_evaluation_id": parent_evaluation_id,
            "dataset": dataset_summary(dataset, sequences),
            **task_metadata, "points": points[axis],
        }
        path = Path(args.output_dir) / f"{safe_name(args.method_name)}_{suffix}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"Saved {axis} results to {path}")


def self_check(args):
    """The x264 command must mirror the HEVC anchor's coding structure, flag for flag."""
    from types import SimpleNamespace

    sequence = SimpleNamespace(name="test", width=416, height=240, fps=30.0, frame_count=50)
    captured = {}

    def fake_run(command, label):
        captured["command"] = command
        return ""

    import evaluate_hevc
    import multitask_exp.evaluate_traditional as module

    original = evaluate_hevc.run_command
    module_original = module.run_command
    try:
        evaluate_hevc.run_command = fake_run
        module.run_command = fake_run
        module.x264_encode("x264", sequence, Path("in.yuv"), Path("out/stream.bin"), 32, 8,
                           "420", "medium", [])
        avc = captured["command"]
        evaluate_hevc.x265_encode("x265", sequence, Path("in.yuv"), Path("out/stream.bin"), 32,
                                  8, "420", "medium", [])
        hevc = captured["command"]
        module.vvenc_encode("vvencapp", sequence, Path("in.yuv"), Path("out/stream.bin"), 32,
                            8, "420", "medium", [])
        vvc = captured["command"]
    finally:
        evaluate_hevc.run_command = original
        module.run_command = module_original
        shutil.rmtree("out", ignore_errors=True)

    for flag, value in (("--qp", "32"), ("--preset", "medium"), ("--bframes", "0"),
                        ("--keyint", "50"), ("--min-keyint", "50")):
        for name, command in (("x264", avc), ("x265", hevc)):
            assert flag in command and command[command.index(flag) + 1] == value, (name, flag)
    assert "--no-scenecut" in avc and "--scenecut" in hevc, "scenecut must be off in both"
    assert set(ENCODERS) == {"x264", "x265", "vvenc", "jm", "hm", "vtm"}, ENCODERS.keys()
    assert "--additional" in vvc and "GOPSize=32" in vvc[vvc.index("--additional") + 1]
    assert "--intraperiod" not in vvc

    # The box-scoring call must bind to the real function signature.
    import inspect

    fake_args = SimpleNamespace(detector_size=640, method_name="AVC_x264", detector_batch_size=16)
    bound = inspect.signature(evaluate_reconstructions).bind(
        *box_scoring_arguments(None, None, None, sequence, [], fake_args, 0, 32),
        sequence_evaluator=None)
    assert bound.arguments["protocol_key"] == "all-frames", bound.arguments
    print("evaluate_traditional self-check passed: x264 mirrors the HEVC anchor's coding "
          f"structure (qp, preset, bframes 0, fixed GOP {sequence.frame_count}, scenecut off), "
          "and the box-scoring call binds to evaluate_reconstructions' real signature")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--encoder", choices=tuple(ENCODERS), default="x264")
    parser.add_argument("--encoder-binary")
    parser.add_argument("--axis", choices=("box", "mask", "both"), default="both")
    parser.add_argument("--data-dir")
    parser.add_argument("--dataset-manifest")
    parser.add_argument("--qps", type=int, nargs="+", default=[22, 27, 32, 37, 42, 47])
    parser.add_argument("--preset")
    parser.add_argument("--bit-depth", type=int, choices=(8, 10), default=8)
    parser.add_argument("--chroma-format", choices=("420", "444"), default="420")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--task-model", default="yolov5s")
    parser.add_argument("--yolov5-repo")
    parser.add_argument("--yolov5-weights")
    parser.add_argument("--detector-size", type=int, default=640)
    parser.add_argument("--confidence-threshold", type=float, default=0.001)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.6)
    parser.add_argument("--detector-batch-size", type=int, default=16,
                        help="same default as evaluate_hevc.py; changes speed only")
    parser.add_argument("--seg-weights", default="multitask_exp/weights/yolov5s-seg.pt")
    parser.add_argument("--ground-truth", choices=("proxy", "kitti-mots"), default="proxy")
    parser.add_argument("--gt-masks-dir")
    parser.add_argument("--seg-detector-size", type=int, default=640)
    parser.add_argument("--seg-confidence", type=float, default=0.25)
    parser.add_argument("--seg-nms-iou", type=float, default=0.45)
    parser.add_argument("--max-detections", type=int, default=300)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--sequence-name")
    parser.add_argument("--work-dir", default="multitask_exp/output/traditional_work")
    parser.add_argument("--output-dir", default="multitask_exp/output/traditional")
    parser.add_argument("--method-name", default="AVC_x264")
    parser.add_argument("--cuda-index", type=int, default=0)
    parser.add_argument("--self_check", action="store_true")
    parser.add_argument("--probe", action="store_true",
                        help="check real encode/decode, including JM frame-counter wrap, then exit")
    return parser.parse_args()


def probe(args):
    """Check the REAL binary and decoder before a long run.

    The self-check compares command lines on paper; it cannot know which options a given
    build accepts. A flag copied from x265 cost a whole Kaggle start-up once. This fails in
    seconds instead, with the encoder's own error message.
    """
    import os
    from types import SimpleNamespace

    binary, encode, decode, default_preset, label = ENCODERS[args.encoder]
    encoder = resolve_executable(args.encoder_binary or binary, args.encoder)
    ffmpeg = resolve_executable(args.ffmpeg, "FFmpeg")
    count = 32 if args.encoder == "jm" else 4
    sequence = SimpleNamespace(name="probe", width=70, height=66, fps=30.0, frame_count=count)
    folder = Path(args.work_dir) / "_probe" / args.encoder
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "source.yuv"
    source.write_bytes(os.urandom(raw_frame_bytes(sequence.width, sequence.height,
                                                args.bit_depth, args.chroma_format) * count))
    bitstream, decoded = folder / "stream.bin", folder / "decoded.yuv"
    encode(encoder, sequence, source, bitstream, 0 if args.encoder == "jm" else 32,
           args.bit_depth, args.chroma_format,
           args.preset or default_preset, [])
    decode(ffmpeg, sequence, bitstream, decoded, args.bit_depth, args.chroma_format)
    if args.encoder == "jm" and decoded.read_bytes() != bitstream.with_suffix(".recon.yuv").read_bytes():
        raise RuntimeError("JM probe: FFmpeg pictures differ from the encoder reconstruction")
    size = bitstream.stat().st_size
    shutil.rmtree(folder, ignore_errors=True)
    print(f"probe passed: {label} encoded and decoded {count} frames ({size} bytes) with {encoder}")


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_check:
        self_check(arguments)
    elif arguments.probe:
        probe(arguments)
    else:
        evaluate(arguments)
