"""YOLOv5 loading and cloned-front-end installation for VCM evaluation."""

from contextlib import contextmanager
from pathlib import Path

import torch
from torch import nn


DEFAULT_CLONED_FRONTEND_LAST_LAYER = 4


@contextmanager
def _allow_legacy_yolov5_checkpoint_loading():
    """Support YOLOv5 v7 model-object checkpoints with PyTorch >= 2.6."""
    original_load = torch.load

    def compatible_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = compatible_load
    try:
        yield
    finally:
        torch.load = original_load


def load_yolov5(
    model_name: str = "yolov5s",
    repository: str | Path | None = None,
    weights: str | Path | None = None,
    autoshape: bool = True,
):
    """Load pinned YOLOv5 v7 online or from local files."""
    repository_path = Path(repository).expanduser() if repository else None
    weights_path = Path(weights).expanduser() if weights else None
    if repository_path is not None and not repository_path.is_dir():
        raise FileNotFoundError(f"YOLOv5 repository not found: {repository_path}")
    if weights_path is not None and not weights_path.is_file():
        raise FileNotFoundError(f"YOLOv5 weights not found: {weights_path}")

    repo_or_dir = (
        str(repository_path) if repository_path else "ultralytics/yolov5:v7.0"
    )
    load_kwargs = {
        "source": "local" if repository_path is not None else "github",
        "trust_repo": True,
    }
    if weights_path is not None:
        entrypoint = "custom"
        load_kwargs.update(path=str(weights_path), autoshape=bool(autoshape))
    else:
        entrypoint = model_name
        load_kwargs["pretrained"] = True

    with _allow_legacy_yolov5_checkpoint_loading():
        return torch.hub.load(repo_or_dir, entrypoint, **load_kwargs)


def install_cloned_frontend(
    detector,
    cloned_state_dict: dict[str, torch.Tensor],
    last_frontend_layer: int = DEFAULT_CLONED_FRONTEND_LAST_LAYER,
):
    """Install trained layers 0..4 before YOLOv5 is fused for inference."""
    last_frontend_layer = int(last_frontend_layer)
    if last_frontend_layer != DEFAULT_CLONED_FRONTEND_LAST_LAYER:
        raise ValueError("last_frontend_layer must be 4")

    detection_model = detector
    while not isinstance(getattr(detection_model, "model", None), nn.Sequential):
        detection_model = detection_model.model
    layers = list(detection_model.model.children())
    if last_frontend_layer >= len(layers):
        raise ValueError(
            f"YOLOv5 has {len(layers)} layers; requested layer {last_frontend_layer}"
        )

    prefix = nn.ModuleList(layers[: last_frontend_layer + 1])
    prefix.load_state_dict(cloned_state_dict, strict=True)
    prefix.eval()
    for parameter in prefix.parameters():
        parameter.requires_grad_(False)

    return detector if hasattr(detector, "conf") else detection_model.autoshape()


install_cloned_backbone = install_cloned_frontend
