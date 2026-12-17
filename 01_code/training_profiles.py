"""Explicit objective profiles for existing trainers; contains no model/loss implementation."""
import argparse
from pathlib import Path

PROFILES = {
    "det-exact": ("det-seg", ["--alpha_det", "1.0", "--rate_mode", "exact"]),
    "det-seg-exact": ("det-seg", ["--rate_mode", "exact"]),
}


def prepare(argv):
    if not argv or argv[0] not in PROFILES:
        return argv
    name, native = argv[0], argv[1:]
    route, fixed = PROFILES[name]
    flags = {arg.split("=", 1)[0] for arg in native}
    protected = {"--rate_mode"} | ({"--alpha_det"} if name == "det-exact" else set())
    if any(any(key.startswith(flag) for key in protected) for flag in flags if flag.startswith('--')):
        raise ValueError("Profile fixes " + ", ".join(sorted(protected)) + "; use the legacy route for another recipe")
    diagnostics = {"--random_init", "--diagnose_rates", "--save_warm_start"}
    if any(any(key.startswith(flag) for key in diagnostics) for flag in flags if flag.startswith("--")):
        raise ValueError("Use the original det-seg route for diagnostic/random-init/export operations")
    # The native parser accepts abbreviations; do not let --self_c bypass input checks.
    if any(flag.startswith("--") and "--self_check".startswith(flag) and flag != "--self_check" for flag in flags):
        raise ValueError("Use the full --self_check flag")
    if flags & {"--help", "-h", "--self_check"}:
        return [route, *fixed, *native]
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("dataset", "model_path_i", "model_path_p", "det_weights", "seg_weights",
                 "init_checkpoint", "task_scale_file"):
        parser.add_argument("--" + flag)
    parser.add_argument("--save_dir")
    parser.add_argument("--run_name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seg_scale", type=float)
    parser.add_argument("--alpha_det", type=float, default=1.0 if name == "det-exact" else 0.5)
    known, _ = parser.parse_known_args(native)
    required = ["dataset", "model_path_i", "model_path_p", "det_weights"]
    if known.alpha_det < 1:
        required.append("seg_weights")
        if known.seg_scale is None and not known.task_scale_file:
            raise ValueError("Active segmentation needs --task_scale_file or a calibrated --seg_scale")
    missing = [flag for flag in required if not getattr(known, flag)]
    missing += [flag for flag in ("save_dir", "run_name") if not getattr(known, flag)]
    if missing:
        raise ValueError("Pass explicit verified inputs: " + ", ".join("--" + flag for flag in missing))
    root = Path(__file__).resolve().parents[1]
    for flag in required + ["init_checkpoint", "task_scale_file"]:
        value = getattr(known, flag)
        if not value:
            continue
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root / path
        valid = path.is_dir() if flag == "dataset" else path.is_file()
        if not valid:
            raise FileNotFoundError("--" + flag + ": " + str(path))
    if Path(known.run_name).name != known.run_name or known.run_name in (".", ".."):
        raise ValueError("run_name must be one folder name")
    destination = Path(known.save_dir) / known.run_name
    if not destination.is_absolute():
        destination = root / destination
    if destination.exists() and not known.resume:
        raise FileExistsError("Existing run retained; choose a NEW run_name or explicit compatible --resume")
    # Forward exactly the paths checked above even when called from another working directory.
    path_flags = {"--" + key for key in ("dataset", "model_path_i", "model_path_p", "det_weights",
                  "seg_weights", "init_checkpoint", "task_scale_file", "save_dir")}
    normalized = []
    index = 0
    while index < len(native):
        token = native[index]
        flag, equals, value = token.partition("=")
        if flag not in path_flags:
            normalized.append(token); index += 1; continue
        if not equals:
            value = native[index + 1]
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = root / path
        if equals:
            normalized.append(flag + "=" + str(path.resolve()))
        else:
            normalized.extend((flag, str(path.resolve())))
        index += 1 if equals else 2
    return [route, *fixed, *normalized]
