"""Native, closed-loop video coding timers; task inference is deliberately separate."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time
import traceback

MODELS = ("DCVC-RT", "VNVC", "TAC-VC")
QPS = (0, 21, 42, 63)
OFFSETS = (0, 8, 0, 4, 0, 4, 0, 4)
MAGIC = b"CTB1"
U32 = struct.Struct(">I")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError("Truncated timing container")
    return data


def write_json_block(f, value):
    data = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if len(data) > 65536:
        raise ValueError("Oversized container metadata")
    f.write(U32.pack(len(data)) + data)


def read_json_block(f):
    size = U32.unpack(exact(f, 4))[0]
    if size > 65536:
        raise ValueError("Oversized container metadata")
    return json.loads(exact(f, size))


def write_packet(f, packet):
    blobs = packet["streams"]
    write_json_block(f, {k: v for k, v in packet.items() if k != "streams"})
    f.write(U32.pack(len(blobs)))
    for blob in blobs:
        if not isinstance(blob, bytes) or not 0 < len(blob) <= 256 * 1024 * 1024:
            raise ValueError("Invalid native entropy payload")
        f.write(U32.pack(len(blob)) + blob)


def read_packets(path, expected_header):
    packets = []
    with Path(path).open("rb") as f:
        if exact(f, 4) != MAGIC or read_json_block(f) != expected_header:
            raise ValueError("Container identity mismatch")
        for i in range(expected_header["frames"]):
            row = read_json_block(f)
            if row["index"] != i or row["kind"] != ("I" if i % expected_header["gop"] == 0 else "P"):
                raise ValueError("Frame index or GOP mismatch")
            count = U32.unpack(exact(f, 4))[0]
            if not 1 <= count <= 4:
                raise ValueError("Invalid stream count")
            row["streams"] = []
            for _ in range(count):
                size = U32.unpack(exact(f, 4))[0]
                if not 0 < size <= 256 * 1024 * 1024:
                    raise ValueError("Invalid stream size")
                row["streams"].append(exact(f, size))
            packets.append(row)
        if f.read(1):
            raise ValueError("Unexpected trailing container bytes")
    return packets


def validate_config(cfg):
    p = cfg["protocol"]
    for k in ("frames", "warmup", "repeats", "gop", "threads"):
        if type(p[k]) is not int or p[k] <= 0:
            raise ValueError("Invalid protocol " + k)
    gop_segment = cfg.get("study_scope") == "NATIVE_GOP_SEGMENT" and 2 <= p["frames"] <= 32 and p["gop"] == 32
    if (p["frames"] < p["gop"] + 1 and not gop_segment) or p["warmup"] < 2 or p["repeats"] < 1:
        raise ValueError("Protocol must exercise I/P frames and an intra boundary")
    if len(cfg["checkpoints"]["vnvc"]) != 4:
        raise ValueError("Four released VNVC checkpoint pairs required")
    names = [s["name"] for s in cfg["sequences"]]
    if len(set(names)) != len(names) or not names:
        raise ValueError("Duplicate or missing input sequences")
    for seq in cfg["sequences"]:
        if len(seq["frame_paths"]) != p["frames"] or min(seq["width"], seq["height"], seq["fps"]) <= 0:
            raise ValueError("Invalid sequence geometry/frame scope")
    return cfg


def validate_rate_index(cfg, model, rate):
    limit = 4 if model == "VNVC" else len(cfg["qps"])
    if type(rate) is not int or not 0 <= rate < limit:
        raise ValueError("Rate index outside the released VNVC pairs or configured native QPs")


def checkpoint_identity(cfg, model, rate):
    validate_rate_index(cfg, model, rate)
    c = cfg["checkpoints"]
    if model == "VNVC":
        return c["vnvc"][rate]
    return {"I": c["dcvc_i"], "P": c["tac_p" if model == "TAC-VC" else "dcvc_p"]}


def setup(cfg):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, cfg["project_root"])
    import torch
    torch.set_num_threads(cfg["protocol"]["threads"])
    torch.manual_seed(cfg["protocol"].get("seed", 0))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise RuntimeError("Native timing protocol requires CUDA; CPU results cannot substitute")
    torch.cuda.set_device(0)
    if not any(n in torch.cuda.get_device_name(0) for n in ("T4","P100")):
        raise RuntimeError("This run requires Kaggle T4 or P100; actual GPU is recorded")
    return torch


def environment(torch, cfg):
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True).splitlines()[0]
    return {"gpu": torch.cuda.get_device_name(0), "gpu_index": 0,
            "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "driver": driver,
            "python": platform.python_version(), "platform": platform.platform(),
            "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
            "precision": "fp32", "batch_size": 1, "tf32": False,
            "cudnn_benchmark": False, "deterministic": True,
            "protocol_sha256": digest(cfg["protocol"])}


def load_state(torch, record):
    if sha(record["path"]) != record["sha256"]:
        raise ValueError("Checkpoint SHA mismatch: " + str(record["path"]))
    value = torch.load(record["path"], map_location="cpu", weights_only=True)
    for key in ("state_dict", "net"):
        if key in value:
            value = value[key]
    return {k.removeprefix("module."): v for k, v in value.items()}


class DCVC:
    def __init__(self, torch, cfg, model, rate, seq):
        from dcvc_rt.src.models.image_model import DMCI
        from dcvc_rt.src.models.video_model import DMC
        from dcvc_rt.src.layers.cuda_inference import CUSTOMIZED_CUDA_INFERENCE
        from dcvc_rt.src.utils.transforms import rgb2ycbcr, ycbcr2rgb
        self.torch, self.rgb2ycbcr, self.ycbcr2rgb = torch, rgb2ycbcr, ycbcr2rgb
        pair = checkpoint_identity(cfg, model, rate)
        self.intra, self.inter = DMCI().eval().cuda(), DMC().eval().cuda()
        self.intra.load_state_dict(load_state(torch, pair["I"]), strict=True)
        self.inter.load_state_dict(load_state(torch, pair["P"]), strict=True)
        threshold = cfg["protocol"].get("dcvc_force_zero_thres", 0.12)
        self.intra.update(force_zero_thres=threshold)
        self.inter.update(force_zero_thres=threshold)
        self.two = seq["width"] * seq["height"] > 1280 * 720
        self.intra.set_use_two_entropy_coders(self.two)
        self.inter.set_use_two_entropy_coders(self.two)
        self.sps = {"height": (seq["height"] + 63) // 64 * 64,
                    "width": (seq["width"] + 63) // 64 * 64,
                    "ec_part": int(self.two), "use_ada_i": 0}
        self.qp, self.gop = cfg["qps"][rate], cfg["protocol"]["gop"]
        self.backend = {"customized_cuda_inference": CUSTOMIZED_CUDA_INFERENCE,
                        "entropy": "MLCodec_extensions_cpp", "force_zero_thres": threshold}

    def reset(self):
        self.inter.clear_dpb(); self.inter.set_curr_poc(0)

    def encode(self, x, i):
        is_i = i % self.gop == 0
        qp = self.qp if is_i else self.qp + OFFSETS[i % len(OFFSETS)]
        if is_i:
            self.reset()
            coded = self.intra.compress(self.rgb2ycbcr(x), qp)
            self.inter.add_ref_frame(feature=None, frame=coded["x_hat"])
        else:
            coded = self.inter.compress(self.rgb2ycbcr(x), qp)
        return {"index": i, "kind": "I" if is_i else "P", "qp": qp,
                "streams": [coded["bit_stream"]]}, self.ycbcr2rgb(coded["x_hat"])

    def decode(self, packet):
        if packet["kind"] == "I":
            self.reset()
            result = self.intra.decompress(packet["streams"][0], self.sps, packet["qp"])
            self.inter.add_ref_frame(feature=None, frame=result["x_hat"])
        else:
            result = self.inter.decompress(packet["streams"][0], self.sps, packet["qp"])
        return self.ycbcr2rgb(result["x_hat"])


class VNVC:
    def __init__(self, torch, cfg, model, rate, seq):
        sys.path.insert(0, cfg["vnvc_root"])
        from src.models.priors import IntraNoAR
        from src.models.video_net_dmc import DMC
        from vnvc_entropy import encode_p, decode_p
        pair = checkpoint_identity(cfg, model, rate)
        self.intra = IntraNoAR.from_state_dict(load_state(torch, pair["I"])).eval().cuda()
        self.inter = DMC().eval().cuda()
        self.inter.load_dict(load_state(torch, pair["P"]), strict=True)
        self.intra.update(force=True); self.inter.update(force=True)
        self.encode_p, self.decode_p = encode_p, decode_p
        self.gop = cfg["protocol"]["gop"]
        self.backend = {"entropy": "VNVC native CXX/rANS plus validated P entropy adapter",
                        "residual_qstep": 1.0, "I_local_decode_required_for_encoder_reference": True}
        self.reset()

    def reset(self):
        self.ref, self.feature = None, None

    def encode(self, x, i):
        is_i = i % self.gop == 0
        if is_i:
            self.reset()
            result = self.intra.compress(x)
            streams = [s[0] for s in result["strings"]]
            shape = list(result["shape"])
            # Native I encoder returns only bytes; local reconstruction is needed for P prediction.
            self.ref = self.intra.decompress([[s] for s in streams], shape)["x_hat"]
        else:
            blob, shape, self.ref, self.feature = self.encode_p(
                self.inter, x, self.ref, self.feature)
            streams, shape = [blob], list(shape)
        self.ref = self.ref.clamp(0, 1)
        return {"index": i, "kind": "I" if is_i else "P", "shape": shape,
                "streams": streams}, self.ref

    def decode(self, packet):
        if packet["kind"] == "I":
            self.reset()
            self.ref = self.intra.decompress([[s] for s in packet["streams"]], packet["shape"])["x_hat"]
        else:
            self.ref, self.feature = self.decode_p(
                self.inter, packet["streams"][0], packet["shape"], self.ref, self.feature)
        self.ref = self.ref.clamp(0, 1)
        return self.ref


def timed(torch, function):
    torch.cuda.synchronize()
    begin = time.perf_counter()
    value = function()
    torch.cuda.synchronize()
    return value, time.perf_counter() - begin


def rgb(torch, path, seq):
    import numpy as np
    from PIL import Image
    arr = np.array(Image.open(path).convert("RGB"), copy=True)
    if arr.shape != (seq["height"], seq["width"], 3):
        raise ValueError("Frame geometry changed")
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255
    x = torch.nn.functional.pad(x, (0, (-seq["width"]) % 64, 0, (-seq["height"]) % 64), mode="replicate")
    return x, hashlib.sha256(arr.tobytes()).hexdigest()


def reconstruction(value, seq, sample=None):
    from PIL import Image
    arr = (value[0, :, :seq["height"], :seq["width"]].permute(1, 2, 0)
           .clamp(0, 1).mul(255).round().byte().cpu().numpy())
    if sample is not None:
        Image.fromarray(arr).save(sample)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def case(cfg, model, seq_index, rate, repeat, operation):
    torch = setup(cfg)
    seq, protocol = cfg["sequences"][seq_index], cfg["protocol"]
    folder = Path(cfg["output"]) / "cases" / f"s{seq_index}_{model}_r{rate}_repeat{repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{operation}.json"
    if target.exists():
        raise FileExistsError("Immutable phase evidence already exists")
    started_at = time.time()
    adapter = (VNVC if model == "VNVC" else DCVC)(torch, cfg, model, rate, seq)
    env = environment(torch, cfg)
    identity = {"config_sha256": digest(cfg), "model": model, "sequence": seq["name"],
                "sequence_index": seq_index, "rate_index": rate, "repeat": repeat,
                "checkpoint_sha256": {k: v["sha256"] for k, v in checkpoint_identity(cfg, model, rate).items()},
                "frames": protocol["frames"], "gop": protocol["gop"],
                "width": seq["width"], "height": seq["height"], "fps": seq["fps"],
                "input_paths_sha256": digest(seq["frame_paths"])}
    stream = folder / "stream.ctb"
    rows = []
    with torch.inference_mode():
        if operation == "encode":
            if stream.exists():
                raise RuntimeError("Partial encode is retained; cannot reset DPB and silently restart")
            for i in range(protocol["warmup"]):
                x, _ = rgb(torch, seq["frame_paths"][i % protocol["frames"]], seq)
                adapter.encode(x, i)
            torch.cuda.synchronize(); adapter.reset()
            torch.cuda.reset_peak_memory_stats()
            with stream.open("xb") as f:
                f.write(MAGIC)
                write_json_block(f, {k: v for k, v in identity.items() if k != "repeat"})
                for i, path in enumerate(seq["frame_paths"]):
                    x, source_sha = rgb(torch, path, seq)
                    (packet, rec), seconds = timed(torch, lambda: adapter.encode(x, i))
                    # Framing, validation hashes, samples and source I/O stay outside native codec timer.
                    write_packet(f, packet)
                    row = {"index": i, "kind": packet["kind"], "seconds": seconds,
                           "payload_bytes": sum(map(len, packet["streams"])),
                           "source_rgb_sha256": source_sha,
                           "decoded_rgb_sha256": reconstruction(rec, seq)}
                    rows.append(row)
                    if True:
                        reconstruction(rec, seq, folder / f"sample_{i:06d}.png")
        else:
            encoded = json.loads((folder / "encode.json").read_text(encoding="utf-8"))
            if encoded["identity"] != identity or sha(stream) != encoded["stream_sha256"]:
                raise ValueError("Encoded artifact identity mismatch")
            packets = read_packets(stream, {k: v for k, v in identity.items() if k != "repeat"})
            for packet in packets[:protocol["warmup"]]:
                adapter.decode(packet)
            torch.cuda.synchronize(); adapter.reset()
            torch.cuda.reset_peak_memory_stats()
            for packet, expected in zip(packets, encoded["rows"]):
                rec, seconds = timed(torch, lambda: adapter.decode(packet))
                decoded_sha = reconstruction(rec, seq)
                if decoded_sha != expected["decoded_rgb_sha256"]:
                    raise ValueError(f"Fresh-process RGB mismatch at frame {packet['index']}")
                rows.append({"index": packet["index"], "kind": packet["kind"], "seconds": seconds,
                             "payload_bytes": sum(map(len, packet["streams"])), "decoded_rgb_sha256": decoded_sha})
                reconstruction(rec, seq, folder / f"decoded_{packet['index']:06d}.png")
    if len(rows) != protocol["frames"] or any(not math.isfinite(r["seconds"]) or r["seconds"] <= 0 for r in rows):
        raise ValueError("Incomplete or invalid phase timing")
    save(target, {"status": "COMPLETE", "operation": operation, "identity": identity,
                  "environment": env, "environment_sha256": digest(env), "backend": adapter.backend,
                  "rows": rows, "seconds": sum(r["seconds"] for r in rows),
                  "actual_container_bits": stream.stat().st_size * 8, "stream_sha256": sha(stream),
                  "process_wall_seconds_including_setup": time.time() - started_at,
                  "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(),
                  "fresh_process_decode_verified": operation == "decode",
                  "task_metrics_measured": False})


def verify_case(folder, cfg):
    enc, dec = [json.loads((folder / f"{p}.json").read_text(encoding="utf-8")) for p in ("encode", "decode")]
    if enc["identity"] != dec["identity"] or enc["identity"]["config_sha256"] != digest(cfg):
        raise ValueError("Case/config identity mismatch")
    if enc["environment_sha256"] != dec["environment_sha256"]:
        raise ValueError("Environment differs between encoder and decoder")
    if any(digest(row["environment"]) != row["environment_sha256"] for row in (enc, dec)):
        raise ValueError("Environment fingerprint changed")
    if enc["backend"] != dec["backend"]:
        raise ValueError("Backend differs between encoder and decoder")
    if enc["stream_sha256"] != dec["stream_sha256"] or sha(folder / "stream.ctb") != enc["stream_sha256"]:
        raise ValueError("Stream changed")
    if not dec["fresh_process_decode_verified"]:
        raise ValueError("Missing fresh decoder verification")
    return enc, dec


def run(cfg, config_path):
    out = Path(cfg["output"]); out.mkdir(parents=True, exist_ok=True)
    if (out / "config.json").exists():
        previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if previous != cfg:
            raise ValueError("Output belongs to another config; preserve it and choose a new output folder")
    save(out / "config.json", cfg)
    jobs = []
    # Rotate execution order across repeat/rate/sequence; never overlap GPU workers.
    for repeat in range(cfg["protocol"]["repeats"]):
        for seq_index in range(len(cfg["sequences"])):
            for rate in range(4):
                start = (repeat + seq_index + rate) % 3
                for model in MODELS[start:] + MODELS[:start]:
                    jobs.append((model, seq_index, rate, repeat))
    save(out / "plan.json", {"config_sha256": digest(cfg), "jobs": jobs, "expected_cases": len(jobs)})
    try:
        for number, (model, seq_index, rate, repeat) in enumerate(jobs, 1):
            folder = out / "cases" / f"s{seq_index}_{model}_r{rate}_repeat{repeat}"
            print(f"CASE {number}/{len(jobs)} {folder.name}", flush=True)
            for operation in ("encode", "decode"):
                if (folder / f"{operation}.json").exists():
                    continue
                command = [sys.executable, str(Path(__file__).resolve()), "case", "--config", str(config_path),
                           "--model", model, "--sequence-index", str(seq_index), "--rate-index", str(rate),
                           "--repeat", str(repeat), "--operation", operation]
                folder.mkdir(parents=True, exist_ok=True)
                log = folder / f"{operation}.log"
                if log.exists():
                    raise RuntimeError("Prior unresolved phase retained; inspect it before any retry: " + str(log))
                with log.open("x", encoding="utf-8") as f:
                    subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, check=True)
            enc, dec = verify_case(folder, cfg)
            save(folder / "verified.json", {"status": "PASS", "frames": cfg["protocol"]["frames"],
                                           "identity": enc["identity"], "stream_sha256": enc["stream_sha256"]})
        save(out / "runtime_status.json", {"status": "COMPLETE", "verified_cases": len(jobs),
                                          "config_sha256": digest(cfg), "task_metrics_measured": False})
    except BaseException:
        save(out / "runtime_status.json", {"status": "ERROR", "traceback": traceback.format_exc(),
                                          "config_sha256": digest(cfg), "task_metrics_measured": False})
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "case", "audit"))
    p.add_argument("--config", required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--sequence-index", type=int)
    p.add_argument("--rate-index", type=int)
    p.add_argument("--repeat", type=int)
    p.add_argument("--operation", choices=("encode", "decode"))
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = validate_config(json.loads(config_path.read_text(encoding="utf-8-sig")))
    if a.action == "run":
        run(cfg, config_path)
    elif a.action == "case":
        if None in (a.model, a.sequence_index, a.rate_index, a.repeat, a.operation):
            p.error("case requires all identity arguments")
        try:
            validate_rate_index(cfg, a.model, a.rate_index)
        except ValueError as error:
            p.error(str(error))
        case(cfg, a.model, a.sequence_index, a.rate_index, a.repeat, a.operation)
    else:
        missing = []
        for model in MODELS:
            for rate in range(4):
                for record in checkpoint_identity(cfg, model, rate).values():
                    if not Path(record["path"]).is_file(): missing.append(record["path"])
                    elif sha(record["path"]) != record["sha256"]: raise ValueError("Wrong checkpoint SHA")
        print(json.dumps({"config_valid": True, "missing_checkpoints": sorted(set(missing)),
                          "gpu_benchmark_executed": False}, ensure_ascii=False, indent=2))
        if missing:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
