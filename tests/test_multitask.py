"""Exercise TAC-VC on CPU with synthetic tensors, no model or dataset downloads."""
import unittest
from functools import partial

import torch
from torch import nn

from dcvc_rt.src.models.image_model import DMCI
from dcvc_rt.src.models.video_model import DMC
from multitask_exp.multitask_system import MultiTaskMachineSystem
from multitask_exp.tracking import TrackAssociationHead, temporal_association_loss
from multitask_exp.train_multitask import forward_group


class FeatureStub(nn.Sequential):
    @torch.no_grad()
    def target(self, x):
        return self(x)


class MultiTaskTests(unittest.TestCase):
    def test_codec_multitask_backward(self):
        # Real codec layers, lightweight fixed feature maps in place of YOLO.
        torch.manual_seed(17)
        torch.set_num_threads(1)
        det = FeatureStub(nn.AvgPool2d(4)).requires_grad_(False)
        seg = FeatureStub(nn.Conv2d(3, 8, 3, padding=1), nn.AvgPool2d(4)).requires_grad_(False)
        system = MultiTaskMachineSystem(
            DMC(), None, seg, 0.4, 0.4, 0.05349, det_frozen=det, rate_mode="exact",
            tracking_head=TrackAssociationHead(8), alpha_track=0.2, track_scale=0.50860,
        )
        clip = torch.rand(1, 3, 3, 64, 64)
        ids = torch.full((1, 2, 64, 64), 1001, dtype=torch.long)
        ids[:, :, :, 32:] = 2002
        loss, rate, det_loss, seg_loss, trk_loss = forward_group(
            partial(system, instance_ids=ids), system, DMCI().eval(), None, clip, 42, 16., 2)
        self.assertTrue(torch.isfinite(torch.stack([loss, rate, det_loss, seg_loss, trk_loss])).all())
        self.assertGreater(loss.item(), rate.item())
        self.assertGreater(trk_loss.item(), 0)
        loss.backward()
        grads = [p.grad for p in system.video_model.parameters() if p.grad is not None]
        self.assertTrue(grads and all(torch.isfinite(g).all() for g in grads))
        self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        for module in (seg, system.tracking_head):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_tracking_uses_id_not_object_order(self):
        a = {"ids": torch.tensor([1001, 1002]), "embeddings": torch.eye(2)}
        b = {k: v.flip(0) for k, v in a.items()}
        swapped = {**b, "ids": a["ids"]}
        self.assertLess(temporal_association_loss([a], [b]),
                        temporal_association_loss([a], [swapped]))
        one = {k: v[:1] for k, v in a.items()}
        self.assertEqual(temporal_association_loss([a], [one]).item(), 0)
