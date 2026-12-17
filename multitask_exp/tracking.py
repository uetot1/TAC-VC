"""Mask-pooled appearance features for the codec training loss."""

import torch
from torch import nn
from torch.nn import functional as F


class TrackAssociationHead(nn.Module):
    def __init__(self, feature_channels, embedding_dim=64):
        super().__init__()
        self.projection = nn.Linear(feature_channels, embedding_dim, bias=False)

    def forward(self, features):
        return F.normalize(self.projection(features).float(), dim=-1)


def mask_embeddings(feature_map, masks, head):
    """C,h,w features and N,H,W masks -> N,D normalized appearance vectors.

    Area pooling keeps small source masks that a nearest-neighbor resize can erase.
    Freezing ``head`` preserves gradients from these vectors to ``feature_map``.
    """
    if feature_map.ndim != 3 or masks.ndim != 3:
        raise ValueError("Expected C,h,w features and N,H,W masks")
    if not len(masks):
        return head(feature_map.float().mean(dim=(1, 2))[None][:0])
    weights = F.adaptive_avg_pool2d(
        masks.to(device=feature_map.device, dtype=torch.float32), feature_map.shape[-2:])
    pooled = torch.einsum("nhw,chw->nc", weights, feature_map.float())
    pooled = pooled / weights.sum(dim=(1, 2))[:, None].clamp_min(1e-8)
    return head(pooled)


def instance_embeddings(feature_maps, instance_ids, head):
    """KITTI-MOTS full IDs and features -> one {ids, embeddings} dict per clip.

    Select at most 64 instances with >=16 source pixels, largest first then ID.
    Class 1/2 IDs are retained in full; background and ignore value 10000 are absent.
    """
    if feature_maps.ndim != 4 or instance_ids.ndim != 3:
        raise ValueError("Expected B,C,h,w features and B,H,W instance IDs")
    if len(feature_maps) != len(instance_ids):
        raise ValueError("Feature and instance-ID batch sizes differ")
    result = []
    for features, id_map in zip(feature_maps, instance_ids):
        id_map = id_map.to(device=features.device, dtype=torch.long)
        values, counts = torch.unique(id_map, sorted=True, return_counts=True)
        keep = ((values // 1000 == 1) | (values // 1000 == 2)) & (counts >= 16)
        values, counts = values[keep], counts[keep]
        order = torch.argsort(counts, descending=True, stable=True)[:64]
        values = values[order]
        masks = id_map[None] == values[:, None, None]
        result.append({"ids": values, "embeddings": mask_embeddings(features, masks, head)})
    return result


def association_pair_count(previous, current):
    """Number of matched IDs in clips that have at least two positive pairs."""
    if len(previous) != len(current):
        raise ValueError("Association batch sizes differ")
    count = 0
    for before, after in zip(previous, current):
        matches = before["ids"][:, None] == after["ids"][None]
        paired = int(matches.any(dim=1).sum())
        if paired >= 2:
            count += paired
    return count


def temporal_association_loss(previous, current, temperature=0.1):
    """Bidirectional InfoNCE within each clip; unmatched IDs remain negatives.

    Clips with fewer than two matching IDs contribute a connected zero, so no
    singleton pseudo-task or cross-sequence identity matching enters training.
    """
    if len(previous) != len(current):
        raise ValueError("Association batch sizes differ")
    if temperature <= 0:
        raise ValueError("Association temperature must be positive")
    embeddings = [item["embeddings"] for item in (*previous, *current)]
    zero = sum((value.sum() * 0 for value in embeddings),
               embeddings[0].new_zeros(()) if embeddings else torch.tensor(0., requires_grad=True))
    losses = []
    for before, after in zip(previous, current):
        matches = before["ids"][:, None] == after["ids"][None]
        left, right = torch.where(matches)
        if len(left) < 2:
            continue
        logits = (F.normalize(before["embeddings"].float(), dim=-1) @
                  F.normalize(after["embeddings"].float(), dim=-1).T) / temperature
        losses.append(F.cross_entropy(logits[left], right))
        losses.append(F.cross_entropy(logits.T[right], left))
    return torch.stack(losses).mean() + zero if losses else zero
