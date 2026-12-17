from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as error:
    raise unittest.SkipTest("PyTorch is required for model protocol tests") from error

from evaluate_hevc import raw_frame_bytes, x265_profile
from evaluate_vcm import (
    container_bits_by_frame,
    load_codec_checkpoint,
    temporal_bin_name,
    use_two_entropy_coders,
)
from dcvc_rt.src.utils.evaluation_protocol import state_dict_sha256
from dcvc_rt.src.utils.transforms import rgb2ycbcr, ycbcr2rgb
from dcvc_rt.src.utils.vcm_bitstream import VCMSequenceReader, VCMSequenceWriter
from train_base import QP_OFFSETS, get_state_dict, qp_schedule
from multitask_exp.lambda_schedule import lambda_for_qp


class ProtocolTests(unittest.TestCase):
    def test_bt709_round_trip(self):
        torch.manual_seed(7)
        rgb = torch.rand(2, 3, 16, 16)
        self.assertTrue(
            torch.allclose(rgb, ycbcr2rgb(rgb2ycbcr(rgb)), atol=2e-6, rtol=0.0)
        )
        with self.assertRaises(ValueError):
            rgb2ycbcr(torch.rand(1, 1, 4, 4))

    def test_x265_profiles_and_raw_sizes(self):
        self.assertEqual(x265_profile(8, "420"), "main")
        self.assertEqual(x265_profile(10, "420"), "main10")
        self.assertEqual(x265_profile(8, "444"), "main444-8")
        self.assertEqual(x265_profile(10, "444"), "main444-10")
        self.assertEqual(raw_frame_bytes(16, 16, 8, "420"), 384)
        self.assertEqual(raw_frame_bytes(16, 16, 10, "444"), 1536)

    def test_qp_offsets_and_lambda_endpoints(self):
        self.assertEqual(QP_OFFSETS, (0, 8, 0, 4, 0, 4, 0, 4))
        for qp, expected in ((0, 1.0), (21, 4.0), (42, 16.0), (63, 64.0)):
            self.assertAlmostEqual(lambda_for_qp(qp), expected)
        for qp in (-1, 64):
            with self.assertRaises(ValueError):
                lambda_for_qp(qp)

    def test_training_qp_schedule(self):
        self.assertEqual(qp_schedule('variable', 42), ('uniform', 0, 63))
        self.assertEqual(qp_schedule('fixed', 42), ('fixed', 42))

    def test_trainer_loads_wrapped_prefixed_pretrained_state_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pretrained.pth.tar'
            torch.save({'state_dict': {'module.weight': torch.ones(1)}}, path)
            state = get_state_dict(path)
        self.assertEqual(list(state), ['weight'])
        self.assertTrue(torch.equal(state['weight'], torch.ones(1)))

    def test_evaluator_loads_trainer_checkpoint_schema(self):
        model = torch.nn.Linear(2, 1)
        expected = {key: value.clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pth.tar"
            torch.save({"p_net": expected, "student_front": {}}, path)
            for parameter in model.parameters():
                parameter.data.zero_()
            metadata = load_codec_checkpoint(model, path)
        self.assertIn("student_front", metadata)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]))

    def test_temporal_bins_and_entropy_coder_threshold(self):
        expected = {
            0: "frame_0",
            1: "frames_1_7",
            8: "frames_8_31",
            32: "frames_32_63",
            64: "frames_64_plus",
        }
        for frame_index, name in expected.items():
            self.assertEqual(temporal_bin_name(frame_index), name)
        self.assertFalse(use_two_entropy_coders(1280, 720))
        self.assertTrue(use_two_entropy_coders(1920, 1080))

    def test_frontend_fingerprint_and_all_frame_container(self):
        first = {"0.weight": torch.zeros(2, 2)}
        second = {"0.weight": torch.ones(2, 2)}
        self.assertEqual(state_dict_sha256(first), state_dict_sha256(first))
        self.assertNotEqual(state_dict_sha256(first), state_dict_sha256(second))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sequence.vcm"
            with VCMSequenceWriter(
                path,
                width=64,
                height=32,
                fps=30.0,
                coded_frames=2,
                external_seed=False,
                two_entropy_coders=True,
                reset_interval=32,
            ) as writer:
                writer.write_frame(21, b"intra")
                writer.write_frame(29, b"predicted")
            with VCMSequenceReader(path) as reader:
                packets = list(reader.frames())
                self.assertFalse(reader.header.external_seed)
                self.assertTrue(reader.header.two_entropy_coders)
            self.assertEqual([packet.qp for packet in packets], [21, 29])
            self.assertEqual(sum(container_bits_by_frame(path)), path.stat().st_size * 8)


if __name__ == "__main__":
    unittest.main()
