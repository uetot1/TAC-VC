import math

import torch
from torch import nn

from dcvc_rt.src.utils.transforms import ycbcr2rgb
from svc_machine.feature_loss import feature_mse_loss

from multitask_exp.exact_rate import forward_train_exact
from multitask_exp.tracking import instance_embeddings, temporal_association_loss


def freeze_batchnorm(module):
    """Keep every BatchNorm in eval mode with frozen affine parameters.

    Mirrors freeze_bn() in the script that trained the paper checkpoint
    (kaggle_train_random_qp_lambda_1_64.ipynb). In train mode, BatchNorm
    normalises with the statistics of a 2-clip batch, which makes the feature
    loss nearly blind to brightness, contrast and colour shifts that the frozen
    evaluation detector does see.
    """
    for layer in module.modules():
        if isinstance(layer, nn.modules.batchnorm._BatchNorm):
            layer.eval()
            for parameter in layer.parameters():
                parameter.requires_grad_(False)


class MultiTaskMachineSystem(nn.Module):
    """DCVC-RT DMC with detection, segmentation and optional tracking supervision.

    L = mean_t[R_t + lambda(q) * w_t * (alpha_det * D_det +
        alpha_seg * seg_scale * D_seg)] + lambda(q) * alpha_track * track_scale *
        mean_t[(w_t + w_(t-1))/2 * D_trk(t-1,t)].
    Tracking reuses segmentation features and a separately pretrained, frozen head.
    With alpha_track=0 the original four-value return and objective are preserved.

    Detection can be supervised two ways, mutually exclusive:
    - det_clone: a trainable copy of the frontend (BatchNorm frozen in eval mode,
      convolutions trainable), the recipe of the paper's training script.
    - det_frozen: a FrozenYoloFeature, identical in kind to the segmentation
      branch -- no trainable parameters at all.

    Measured on SFU Class C/D with real bitstreams, the two are indistinguishable
    in detection quality (R0b ~ R3, R2b ~ R4): a drifting clone is NOT what breaks
    detection in the continued-training runs. What predicts the damage is the
    weight on the detection feature loss, and the most concrete recipe difference
    left from the paper's script is the rate term -- see rate_mode below and
    multitask_exp/exact_rate.py.
    """

    def __init__(self, video_model, det_clone, seg_branch,
                 alpha_det, alpha_seg, seg_scale, det_frozen=None, rate_mode="surrogate",
                 tracking_head=None, alpha_track=0., track_scale=1., force_zero_thres=None):
        super().__init__()
        if rate_mode not in ("surrogate", "exact"):
            raise ValueError(f"unknown rate_mode {rate_mode!r}")
        if any(not math.isfinite(value) or value < 0
               for value in (alpha_det, alpha_seg, alpha_track)):
            raise ValueError("Task weights must be finite and nonnegative")
        if any(not math.isfinite(value) or value <= 0 for value in (seg_scale, track_scale)):
            raise ValueError("Task scales must be finite and positive")
        if det_clone is not None and det_frozen is not None:
            raise ValueError("det_clone and det_frozen are mutually exclusive")
        if (alpha_det > 0) != (det_clone is not None or det_frozen is not None):
            raise ValueError("exactly one of det_clone/det_frozen must be given when alpha_det > 0")
        if (alpha_seg > 0 or alpha_track > 0) != (seg_branch is not None):
            raise ValueError("seg_branch must be given when segmentation or tracking is active")
        if alpha_track > 0 and tracking_head is None:
            raise ValueError("Tracking requires a pretrained tracking_head")
        self.video_model = video_model
        self.det_clone = det_clone
        self.det_frozen = det_frozen
        self.seg_branch = seg_branch
        self.alpha_det = float(alpha_det)
        self.alpha_seg = float(alpha_seg)
        self.seg_scale = float(seg_scale)
        self.tracking_head = tracking_head
        self.alpha_track = float(alpha_track)
        self.track_scale = float(track_scale)
        self.force_zero_thres = force_zero_thres
        if self.tracking_head is not None:
            self.tracking_head.requires_grad_(False)
            self.tracking_head.eval()
        # "surrogate": DMC.forward_train prices the unrounded latents (what train_base.py and
        # R0-R4 used). "exact": prices the rounded symbols like the paper's training script.
        self.rate_mode = rate_mode
        if self.det_clone is not None:
            freeze_batchnorm(self.det_clone)

    def train(self, mode=True):
        # nn.Module.train() would flip the clone's BatchNorm back to batch statistics.
        super().train(mode)
        if self.det_clone is not None:
            freeze_batchnorm(self.det_clone)
        if self.tracking_head is not None:
            self.tracking_head.eval()
        return self

    def forward(self, ycbcr_frames, det_targets, seg_targets, qps, lambda_task,
                distortion_weights, instance_ids=None):
        if self.alpha_track > 0:
            if instance_ids is None:
                raise ValueError("Tracking requires instance_ids for the P frames")
            if (ycbcr_frames.ndim != 5 or instance_ids.ndim != 4 or
                    tuple(instance_ids.shape) != (ycbcr_frames.shape[0], len(qps),
                                                   *ycbcr_frames.shape[-2:]) or
                    ycbcr_frames.shape[1] != len(qps)):
                raise ValueError("instance_ids must match P-frame batch, time and spatial geometry")
            if instance_ids.dtype.is_floating_point or instance_ids.dtype.is_complex:
                raise ValueError("instance_ids must have an integer dtype")
            if len(distortion_weights) != len(qps):
                raise ValueError("Distortion weights must match the P frames")
        terms, rates, det_distortions, seg_distortions = [], [], [], []
        track_distortions, weighted_track_distortions = [], []
        previous_instances = None
        for index, qp in enumerate(qps):
            if self.rate_mode == "exact":
                reconstructed_ycbcr, rate = forward_train_exact(
                    self.video_model, ycbcr_frames[:, index], qp, self.force_zero_thres)
            else:
                reconstructed_ycbcr, rate = self.video_model.forward_train(
                    ycbcr_frames[:, index], qp)
            reconstructed = ycbcr2rgb(reconstructed_ycbcr)
            task_term = reconstructed.new_zeros(())
            det_module = self.det_clone if self.det_clone is not None else self.det_frozen
            if det_module is not None:
                det_distortion = feature_mse_loss(
                    det_module(reconstructed), det_targets[:, index])
                det_distortions.append(det_distortion)
                task_term = task_term + self.alpha_det * det_distortion
            if self.seg_branch is not None:
                seg_features = self.seg_branch(reconstructed)
                if self.alpha_seg > 0:
                    seg_distortion = feature_mse_loss(seg_features, seg_targets[:, index])
                    seg_distortions.append(seg_distortion)
                    task_term = task_term + self.alpha_seg * self.seg_scale * seg_distortion
                if self.alpha_track > 0:
                    current_instances = instance_embeddings(
                        seg_features, instance_ids[:, index], self.tracking_head)
                    if previous_instances is not None:
                        track_distortion = temporal_association_loss(previous_instances, current_instances)
                        track_distortions.append(track_distortion)
                        pair_weight = (distortion_weights[index - 1] + distortion_weights[index]) / 2
                        weighted_track_distortions.append(pair_weight * track_distortion)
                    previous_instances = current_instances
            terms.append(rate + lambda_task * distortion_weights[index] * task_term)
            rates.append(rate)

        def mean_or_nan(values):
            return torch.stack(values).mean() if values else torch.tensor(float("nan"))

        result = (
            torch.stack(terms).mean(),
            torch.stack(rates).mean(),
            mean_or_nan(det_distortions),
            mean_or_nan(seg_distortions),
        )
        if self.alpha_track == 0:
            return result
        track_distortion = (torch.stack(track_distortions).mean() if track_distortions
                            else result[0] * 0)
        weighted_tracking = (torch.stack(weighted_track_distortions).mean()
                             if weighted_track_distortions else result[0] * 0)
        loss = result[0] + lambda_task * self.alpha_track * self.track_scale * weighted_tracking
        return (loss, *result[1:], track_distortion)
