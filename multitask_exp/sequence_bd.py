"""Sequence-first SFU BD-rate analysis, shared with the standalone Kaggle notebook."""

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from dcvc_rt.src.utils.bd_rate import compute_bd_rate, pareto_front


SEQUENCES = {
    "Class C": {"BasketballDrill": (832, 480, 500), "BQMall": (832, 480, 600),
                "PartyScene": (832, 480, 500), "RaceHorses": (832, 480, 300)},
    "Class D": {"BasketballPass": (416, 240, 500), "BQSquare": (416, 240, 600),
                "BlowingBubbles": (416, 240, 500), "RaceHorses": (416, 240, 300)},
}
MODELS = ("HEVC", "AVC", "DCVC-RT", "RIVF", "R3f", "R1f", "R4f")
DETECTOR_FIELDS = ("model", "task_model", "input_size", "confidence_threshold",
                   "nms_iou_threshold", "max_detections", "class_count", "mask_space",
                   "weights_id")


def sequence_curves(data, class_name):
    """Read only sequence records; pooled point-level bpp/mAP is never used."""
    expected = SEQUENCES[class_name]
    curves = {name: [] for name in expected}
    if not data.get("evaluation_id"):
        raise ValueError("Missing evaluation_id; cannot verify the evaluation dataset")
    if not data.get("points"):
        raise ValueError("Missing rate points")
    seen_qps = set()
    for point in data["points"]:
        qp = point.get("base_qp", point.get("qp"))
        if qp is None or qp in seen_qps:
            raise ValueError("Missing or repeated QP in one results file")
        seen_qps.add(qp)
        records = point.get("sequences", [])
        names = [r.get("name") for r in records]
        if len(names) != len(set(names)) or set(names) != set(expected):
            raise ValueError("Each QP must contain exactly the four expected sequences")
        for record in records:
            name = record["name"]
            dimensions = tuple(record.get(k) for k in ("width", "height", "coded_frames"))
            if dimensions != expected[name]:
                raise ValueError(f"{name}: expected width/height/frames {expected[name]}, got {dimensions}")
            if record.get("evaluated_images") != dimensions[2]:
                raise ValueError(f"{name}: mAP does not cover all frames")
            pixels = math.prod(dimensions)
            bpp = record.get("actual_bpp")
            bits = record.get("actual_bits")
            if not isinstance(bpp, (int, float)) or not math.isfinite(bpp) or bpp <= 0:
                raise ValueError(f"{name}: invalid actual_bpp")
            if not isinstance(bits, (int, float)) or not math.isclose(bpp, bits / pixels, rel_tol=1e-8):
                raise ValueError(f"{name}: actual_bpp differs from actual_bits/(frames*width*height)")
            curves[name].append({**record, "qp": qp})
    return curves


def compatibility(anchor, candidate, axis):
    if anchor["evaluation_id"] != candidate["evaluation_id"]:
        return "evaluation_id mismatch: different evaluation datasets"
    expected_task = "object_detection" if axis == "box" else "instance_segmentation"
    if any(d.get("task", "object_detection") != expected_task for d in (anchor, candidate)):
        return "task mismatch"
    if anchor.get("ground_truth") != candidate.get("ground_truth"):
        return "ground_truth mismatch"
    a, c = anchor.get("detector_config", {}), candidate.get("detector_config", {})
    differing = [key for key in DETECTOR_FIELDS if a.get(key) != c.get(key)]
    return "detector_config mismatch: " + ", ".join(differing) if differing else None


def sequence_bd(anchor_records, candidate_records, metric):
    detail = {"bd_rate_percent": None, "status": "invalid_curve", "reason": "",
              "anchor_points": len(anchor_records), "candidate_points": len(candidate_records),
              "anchor_pareto_points": None, "candidate_pareto_points": None,
              "quality_low": None, "quality_high": None}
    try:
        for label, records in (("anchor", anchor_records), ("candidate", candidate_records)):
            qualities = [r.get(metric) for r in records]
            if any(not isinstance(q, (int, float)) or not math.isfinite(q) for q in qualities):
                raise ValueError(f"{label}: missing or non-finite {metric}")
        ar, aq = pareto_front([r["actual_bpp"] for r in anchor_records],
                              [r[metric] for r in anchor_records])
        detail["anchor_pareto_points"] = len(ar)
        cr, cq = pareto_front([r["actual_bpp"] for r in candidate_records],
                              [r[metric] for r in candidate_records])
        detail["candidate_pareto_points"] = len(cr)
        detail["quality_low"] = float(max(aq.min(), cq.min()))
        detail["quality_high"] = float(min(aq.max(), cq.max()))
        value = compute_bd_rate(ar, aq, cr, cq)
        if not math.isfinite(value):
            raise ValueError("Non-finite BD-rate")
        detail.update(bd_rate_percent=value, status="ok")
    except ValueError as error:
        detail["reason"] = str(error)
    return detail


def analyse(bundle, anchors=("HEVC", "RIVF", "R3f", "R1f"), metrics=("map50", "map5095"),
            comparison_models=("RIVF", "R3f", "R1f", "R4f"), models=MODELS):
    rows, rd_points, provenance, timing_audit = [], [], [], []
    for group in bundle["groups"]:
        class_name, axis, group_models = group["class"], group["axis"], group["models"]
        prepared, errors = {}, {}
        for model in models:
            entry = group_models.get(model)
            if entry is None:
                errors[model] = "No compatible results file supplied"
                continue
            data = entry["data"]
            provenance.append({"class": class_name, "axis": axis, "model": model,
                               "source": entry["source"], "sha256": entry["sha256"],
                               "evaluation_id": data.get("evaluation_id"),
                               "codec_precision": data.get("codec_config", {}).get("codec_precision", "n/a")})
            try:
                prepared[model] = sequence_curves(data, class_name)
            except ValueError as error:
                errors[model] = str(error)
                continue
            for name, records in prepared[model].items():
                for record in records:
                    rd_points.append({"class": class_name, "axis": axis, "model": model,
                                      "sequence": name, "qp": record["qp"],
                                      "actual_bpp": record["actual_bpp"],
                                      "map50": record.get("map50"), "map5095": record.get("map5095"),
                                      "coded_frames": record["coded_frames"]})
                    encode, decode, task = (record.get("encode_seconds"),
                                            record.get("decode_seconds"),
                                            record.get("task_seconds"))
                    valid_time = all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0
                                     for v in (encode, decode, task))
                    timing_audit.append({"class": class_name, "axis": axis, "model": model,
                                         "sequence": name, "qp": record["qp"],
                                         "status": "ok" if valid_time else "requires_codec_benchmark",
                                         "encode_seconds": encode, "decode_seconds": decode,
                                         "task_seconds": task,
                                         "actual_bits": record["actual_bits"],
                                         "coded_frames": record["coded_frames"],
                                         "encode_seconds_per_frame": encode / record["coded_frames"] if valid_time else None,
                                         "decode_seconds_per_frame": decode / record["coded_frames"] if valid_time else None,
                                         "task_seconds_per_frame": task / record["coded_frames"] if valid_time else None})
        for anchor in anchors:
            for model in models:
                for metric in metrics:
                    reason = errors.get(anchor) or errors.get(model)
                    if reason is None:
                        reason = compatibility(group_models[anchor]["data"], group_models[model]["data"], axis)
                    for name in SEQUENCES[class_name]:
                        result = {"class": class_name, "axis": axis, "anchor": anchor,
                                  "model": model, "metric": metric, "sequence": name}
                        if reason:
                            status = "missing_anchor" if anchor not in prepared else (
                                "missing_or_invalid_model" if model not in prepared else "incompatible")
                            result.update(bd_rate_percent=None, status=status, reason=reason)
                        else:
                            result.update(sequence_bd(prepared[anchor][name], prepared[model][name], metric))
                        rows.append(result)
    summaries, common_means = [], []
    keys = sorted({tuple(r[k] for k in ("class", "axis", "anchor", "metric")) for r in rows})
    for class_name, axis, anchor, metric in keys:
        selected = [r for r in rows if (r["class"], r["axis"], r["anchor"], r["metric"]) ==
                    (class_name, axis, anchor, metric)]
        valid = {m: {r["sequence"]: r["bd_rate_percent"] for r in selected
                     if r["model"] == m and r["status"] == "ok"} for m in models}
        common = set(SEQUENCES[class_name]).intersection(*(set(valid[m]) for m in comparison_models))
        for model in models:
            values = list(valid[model].values())
            summaries.append({"class": class_name, "axis": axis, "anchor": anchor, "metric": metric,
                              "model": model, "valid_sequences": len(values), "expected_sequences": 4,
                              "mean_all_sequences": sum(values) / 4 if len(values) == 4 else None,
                              "mean_valid_sequences": sum(values) / len(values) if values else None,
                              "excluded_sequences": ";".join(sorted(set(SEQUENCES[class_name]) - set(valid[model])))})
            if model in comparison_models:
                common_means.append({"class": class_name, "axis": axis, "anchor": anchor, "metric": metric,
                                     "model": model, "common_count": len(common),
                                     "common_sequences": ";".join(sorted(common)),
                                     "comparison_models": ";".join(comparison_models),
                                     "mean_common_sequences": sum(valid[model][s] for s in common) / len(common)
                                     if common else None})
    return {"method": "per-sequence PCHIP BD-rate, then unweighted arithmetic mean; no pooled metrics",
            "models": list(models),
            "per_sequence": rows, "class_means": summaries, "common_sequence_means": common_means,
            "rd_points": rd_points, "provenance": provenance, "coding_time_audit": timing_audit,
            "excluded_sources": bundle.get("excluded_sources", [])}


def completeness_errors(result, models=None, metrics=("map50", "map5095")):
    """Require every model/metric/sequence against HEVC before publishing class means."""
    indexed = {(r["class"], r["axis"], r["anchor"], r["model"], r["metric"], r["sequence"]): r
               for r in result["per_sequence"]}
    models = result.get("models", MODELS) if models is None else models
    problems = []
    for class_name, sequences in SEQUENCES.items():
        for axis in ("box", "mask"):
            for metric in metrics:
                for model in models:
                    for sequence in sequences:
                        key = (class_name, axis, "HEVC", model, metric, sequence)
                        row = indexed.get(key)
                        if row is None or row["status"] != "ok":
                            problems.append({"class": class_name, "axis": axis, "metric": metric,
                                             "model": model, "sequence": sequence,
                                             "status": "missing" if row is None else row["status"],
                                             "reason": "No output row" if row is None else row["reason"]})
    return problems


def save_analysis(result, output_dir):
    problems = completeness_errors(result)
    if problems:
        raise ValueError(f"Incomplete BD-rate: {len(problems)} missing/invalid sequence comparisons; "
                         f"first: {problems[0]}. Save diagnostics and provide matching results before publishing.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for key in ("per_sequence", "class_means", "common_sequence_means", "rd_points", "provenance", "coding_time_audit"):
        records = result[key]
        columns = list(dict.fromkeys(k for record in records for k in record))
        with (output_dir / f"{key}.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(records)
    (output_dir / "summary_sequence_bd.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output_dir / "Bao_cao_BD_rate_theo_sequence.md").write_text(format_report(result), encoding="utf-8")
    save_visualizations(result, output_dir)


def save_visualizations(result, output_dir):
    """Save sequence-level RD curves and a class/task bitrate-efficiency radar."""
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    models = tuple(result.get("models", MODELS))
    colors = dict(zip(models, plt.get_cmap("tab10").colors))
    task_names = {"box": "Phát hiện", "mask": "Phân đoạn"}
    metric_names = {"map50": "mAP50", "map5095": "mAP50:95"}

    for class_name, sequences in SEQUENCES.items():
        for axis in ("box", "mask"):
            fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=False, sharey="row")
            for row_index, metric in enumerate(("map50", "map5095")):
                for column_index, sequence in enumerate(sequences):
                    chart = axes[row_index, column_index]
                    for model in models:
                        points = sorted(
                            (point for point in result["rd_points"]
                             if (point["class"], point["axis"], point["sequence"], point["model"])
                             == (class_name, axis, sequence, model)),
                            key=lambda point: point["actual_bpp"],
                        )
                        if points:
                            chart.plot([point["actual_bpp"] for point in points],
                                       [point[metric] for point in points], marker="o",
                                       linewidth=1.8, markersize=3.5, label=model,
                                       color=colors[model])
                    chart.set_xscale("log")
                    chart.grid(True, which="both", alpha=0.25)
                    chart.set_title(sequence)
                    chart.set_xlabel("BPP")
                    if column_index == 0:
                        chart.set_ylabel(metric_names[metric])
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="lower center", ncol=max(1, len(labels)), frameon=False)
            fig.suptitle(f"Đường cong RD — {class_name} — {task_names[axis]}",
                         fontsize=16, fontweight="bold")
            fig.tight_layout(rect=(0, 0.07, 1, 0.94))
            filename = f"rd_curves_{class_name.lower().replace(' ', '_')}_{axis}.png"
            fig.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
            plt.close(fig)

    dimensions = [(class_name, axis) for class_name in SEQUENCES for axis in ("box", "mask")]
    labels = [f"{class_name}\n{task_names[axis]}" for class_name, axis in dimensions]
    angles = np.linspace(0, 2 * np.pi, len(dimensions), endpoint=False).tolist()
    angles += angles[:1]
    fig, chart = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    plotted = 0
    for model in models:
        values = []
        for class_name, axis in dimensions:
            rows = [row for row in result["class_means"]
                    if (row["class"], row["axis"], row["anchor"], row["metric"], row["model"])
                    == (class_name, axis, "HEVC", "map50", model)]
            bd_rate = 0.0 if model == "HEVC" else (rows[0].get("mean_all_sequences") if rows else None)
            if bd_rate is None or not math.isfinite(float(bd_rate)) or float(bd_rate) <= -100:
                values = []
                break
            values.append(100.0 / (1.0 + float(bd_rate) / 100.0))
        if values:
            values += values[:1]
            chart.plot(angles, values, linewidth=2, label=model, color=colors[model])
            chart.fill(angles, values, alpha=0.05, color=colors[model])
            plotted += 1
    if plotted:
        chart.set_xticks(angles[:-1], labels)
        fig.suptitle("Hiệu quả bitrate từ BD-rate trung bình (mAP50)", y=0.98,
                     fontsize=15, fontweight="bold")
        fig.text(0.5, 0.94, "HEVC = 100; lớn hơn là tốt hơn", ha="center", fontsize=11)
        fig.subplots_adjust(top=0.82)
        chart.grid(alpha=0.3)
        chart.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12))
        fig.savefig(output_dir / "bd_rate_radar_map50.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def format_report(result):
    def fmt(value):
        return "N/A" if value is None else f"{value:+.2f}"

    models = result.get("models", MODELS)
    if tuple(models) != MODELS:
        lines = ["# SFU Class C/D: BD-rate tung sequence", "",
                 "PCHIP tren tung sequence, roi lay trung binh 4 sequence; moc HEVC.",
                 "Rate la bitstream that. Mask SFU dung pseudo-label tu anh goc.", ""]
        rows = result["per_sequence"]
        means = result["class_means"]
        for class_name in SEQUENCES:
            for axis in ("box", "mask"):
                for metric in ("map50", "map5095"):
                    lines.extend([f"## {class_name} / {axis} / {metric}", "",
                                  "| Sequence | " + " | ".join(models) + " |",
                                  "|---|" + "---:|" * len(models)])
                    lookup = {(r["sequence"], r["model"]): r["bd_rate_percent"]
                              for r in rows if (r["class"], r["axis"], r["metric"], r["anchor"]) ==
                              (class_name, axis, metric, "HEVC")}
                    for sequence in SEQUENCES[class_name]:
                        lines.append("| " + sequence + " | " + " | ".join(
                            fmt(lookup[(sequence, model)]) for model in models) + " |")
                    average = {r["model"]: r["mean_all_sequences"] for r in means
                               if (r["class"], r["axis"], r["metric"], r["anchor"]) ==
                               (class_name, axis, metric, "HEVC")}
                    lines.append("| Mean 4 sequences | " + " | ".join(
                        fmt(average[model]) for model in models) + " |")
                    lines.append("")
        lines.extend(["SVC Base: estimated BPP only; no actual-bitstream BD-rate.",
                      "Encode/decode seconds per sequence and QP: coding_time_audit.csv."])
        return "\n".join(lines)
    lines = ["# BD-rate theo sequence — SFU Class C/D",
             "", "Tính PCHIP trên từng sequence, sau đó lấy trung bình cộng không trọng số.",
             "Không dùng bpp hoặc mAP pooled. Đơn vị: %; âm là tiết kiệm bitrate so với mốc.",
             "", "TB đủ 4 chỉ có khi cả 4 sequence hợp lệ. TB hợp lệ phải đi cùng n/4;",
             "không so trực tiếp hai TB nếu chúng dùng các tập sequence khác nhau.",
             "Mask SFU dùng nhãn proxy YOLO trên ảnh gốc, không phải mask người gán nhãn."]
    for class_name, axis in sorted({(r["class"], r["axis"]) for r in result["per_sequence"]}):
        for metric in ("map50", "map5095"):
            lines += ["", f"## {class_name} · {axis} · {metric} · mốc HEVC", "",
                      "| Sequence | " + " | ".join(models) + " |",
                      "|---|" + "---:|" * len(models)]
            selected = [r for r in result["per_sequence"] if
                        (r["class"], r["axis"], r["metric"], r["anchor"]) == (class_name, axis, metric, "HEVC")]
            lookup = {(r["sequence"], r["model"]): r["bd_rate_percent"] for r in selected}
            for sequence in SEQUENCES[class_name]:
                lines.append("| " + sequence + " | " + " | ".join(fmt(lookup[(sequence, m)]) for m in models) + " |")
            means = {r["model"]: r for r in result["class_means"] if
                     (r["class"], r["axis"], r["metric"], r["anchor"]) == (class_name, axis, metric, "HEVC")}
            for label, field in (("TB đủ 4 sequence", "mean_all_sequences"),
                                 ("TB sequence hợp lệ", "mean_valid_sequences")):
                lines.append("| " + label + " | " + " | ".join(fmt(means[m][field]) for m in models) + " |")
            lines.append("| Số sequence hợp lệ | " + " | ".join(f"{means[m]['valid_sequences']}/4" for m in models) + " |")
    lines += ["", "## So sánh trên cùng tập sequence hợp lệ", "",
              "Tập chung của RIVF/R3f/R1f/R4f, được xác định riêng cho từng class, tác vụ, metric và mốc.",
              "Các số dưới đây đều so với HEVC; CSV còn có phép tính trực tiếp với mốc RIVF, R3f và R1f.", "",
              "| Class | Tác vụ | Metric | Model | TB tập chung (%) | n | Sequence |",
              "|---|---|---|---|---:|---:|---|"]
    for row in result["common_sequence_means"]:
        if row["anchor"] == "HEVC":
            lines.append(f"| {row['class']} | {row['axis']} | {row['metric']} | {row['model']} | "
                         f"{fmt(row['mean_common_sequences'])} | {row['common_count']}/4 | {row['common_sequences']} |")
    issues = [r for r in result["per_sequence"] if r["status"] != "ok"]
    lines += ["", "## Dữ liệu thiếu và phép tính không hợp lệ", "",
              f"Có {len(issues)} phép tính không hợp lệ/thiếu dữ liệu; xem status và reason trong per_sequence.csv."]
    for source in result["excluded_sources"]:
        lines.append(f"- {source['source']}: {source['reason']}")
    lines += ["", "## Coding time", "",
              "Bước này chỉ tính lại BD-rate từ kết quả đã lưu. Coding time chưa được đo.",
              "Không dùng thời gian YOLO, thời gian notebook hoặc FPS video nguồn làm thời gian codec.",
              "Cần benchmark encode/decode riêng theo sequence/QP trên cùng máy; xem coding_time_audit.csv.", ""]
    return "\n".join(lines)


def self_check():
    """Checks unequal sequence gains, missing overlap, and incomparable datasets."""
    import copy

    def fake(scale):
        points = []
        for qp, rate in enumerate([.01, .02, .04, .08, .16, .32]):
            records = []
            for i, (name, (w, h, frames)) in enumerate(SEQUENCES["Class D"].items()):
                bpp = rate * (scale[i] if isinstance(scale, list) else scale)
                records.append(dict(name=name, width=w, height=h, coded_frames=frames,
                                    evaluated_images=frames, actual_bpp=bpp, actual_bits=bpp*w*h*frames,
                                    map50=.1*(qp+1), map5095=.08*(qp+1)))
            # Deliberately wrong pooled values must not affect the result.
            points.append(dict(qp=qp, actual_bpp=999, map50=-999, sequences=records))
        return dict(evaluation_id="self-check", task="object_detection", points=points)

    models = {m: {"data": fake([.5, .6, .7, .8] if m == "R4f" else 1),
                  "source": "synthetic", "sha256": hashlib.sha256(m.encode()).hexdigest()} for m in MODELS}
    bundle = {"groups": [{"class": "Class D", "axis": "box", "models": models}]}
    result = analyse(bundle, anchors=("HEVC",))
    identity = [r for r in result["per_sequence"] if r["model"] == "HEVC"]
    assert all(r["status"] == "ok" and abs(r["bd_rate_percent"]) < 1e-9 for r in identity)
    r4 = [r for r in result["per_sequence"] if r["model"] == "R4f" and r["metric"] == "map50"]
    assert all(abs(r["bd_rate_percent"] - expected) < 1e-7 for r, expected in zip(r4, [-50, -40, -30, -20]))
    average = next(r for r in result["class_means"] if r["model"] == "R4f" and r["metric"] == "map50")
    assert abs(average["mean_all_sequences"] + 35) < 1e-7
    broken = copy.deepcopy(bundle)
    for point in broken["groups"][0]["models"]["R4f"]["data"]["points"]:
        point["sequences"][-1]["map50"] = 5 + point["qp"]
    result = analyse(broken, anchors=("HEVC",))
    average = next(r for r in result["class_means"] if r["model"] == "R4f" and r["metric"] == "map50")
    assert average["mean_all_sequences"] is None and average["valid_sequences"] == 3
    assert abs(average["mean_valid_sequences"] + 40) < 1e-7
    common = [r for r in result["common_sequence_means"] if r["metric"] == "map50"]
    assert all(r["common_count"] == 3 and "RaceHorses" not in r["common_sequences"] for r in common)
    broken["groups"][0]["models"]["R4f"]["data"]["evaluation_id"] = "different-data"
    result = analyse(broken, anchors=("HEVC",))
    assert all(r["status"] == "incompatible" for r in result["per_sequence"] if r["model"] == "R4f")
    curves = sequence_curves(fake(1), "Class D")
    assert sequence_bd(curves["BQSquare"][:3], curves["BQSquare"], "map50")["bd_rate_percent"] is None
    full = {"groups": [{"class": cl, "axis": axis, "models": {
        m: {"data": {**fake(1), "points": [
            {**p, "sequences": [{**s, "name": name, "width": w, "height": h,
                                  "coded_frames": frames, "evaluated_images": frames,
                                  "actual_bits": s["actual_bpp"]*w*h*frames}
                                 for s, (name, (w, h, frames)) in zip(p["sequences"], SEQUENCES[cl].items())]}
            for p in fake(1)["points"]]},
            "source": "synthetic", "sha256": "synthetic"} for m in MODELS}}
                      for cl in SEQUENCES for axis in ("box", "mask")]}
    for group in full["groups"]:
        for entry in group["models"].values():
            entry["data"]["task"] = "object_detection" if group["axis"] == "box" else "instance_segmentation"
    complete = analyse(full, anchors=("HEVC",))
    assert completeness_errors(complete) == []
    full["groups"][0]["models"]["R4f"] = None
    assert len(completeness_errors(analyse(full, anchors=("HEVC",)))) == 8
    print("PASS: sequence-first means, invalid overlap, common subsets, fingerprint guard, minimum points")


if __name__ == "__main__":
    self_check()
