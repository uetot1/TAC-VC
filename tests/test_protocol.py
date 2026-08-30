from __future__ import annotations

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
from src.models.entropy_models import BitEstimator, GaussianEncoder
from src.utils.evaluation_protocol import state_dict_sha256
from src.utils.transforms import rgb2ycbcr, ycbcr2rgb
from src.utils.vcm_bitstream import VCMSequenceReader, VCMSequenceWriter
from train_vcm_final import (
    METRIC_KEYS,
    QP_OFFSETS,
    get_state_dict,
    lambda_for_qp,
    sampler_check,
    validate_qp_grid,
)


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
        args = Namespace(qp_min=0, qp_max=63, lambda_min=1.0, lambda_max=64.0)
        for qp, expected in ((0, 1.0), (21, 4.0), (42, 16.0), (63, 64.0)):
            self.assertAlmostEqual(lambda_for_qp(qp, args), expected)

    def test_three_band_sampler_matches_requested_probabilities(self):
        args = Namespace(
            qp_min=0, qp_max=63, qp_sampling='three_band', seed=1234,
            lambda_min=0.5, lambda_max=64.0,
        )
        check = sampler_check(args, sample_count=10000)
        self.assertEqual(sum(check['base_qp_counts']), 10000)
        for band in check['observed_bands']:
            self.assertLess(abs(band['observed'] - band['expected']), 0.03)
        self.assertAlmostEqual(lambda_for_qp(0, args), 0.5)
        self.assertAlmostEqual(lambda_for_qp(63, args), 64.0)

    def test_trainer_loads_wrapped_prefixed_pretrained_state_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'pretrained.pth.tar'
            torch.save({'state_dict': {'module.weight': torch.ones(1)}}, path)
            state = get_state_dict(path)
        self.assertEqual(list(state), ['weight'])
        self.assertTrue(torch.equal(state['weight'], torch.ones(1)))

    @patch('train_vcm_final.is_main', return_value=False)
    @patch('train_vcm_final.validate')
    def test_fixed_qp_validation_runs_full_loader_four_times(self, validate, _is_main):
        validate.return_value = {
            **{key: 1.0 for key in METRIC_KEYS},
            'lambda_distortion_over_rate': 1.0,
            'sample_count': 100,
        }
        args = Namespace(qp_min=0, qp_max=63, lambda_min=1.0, lambda_max=64.0)
        loader = SimpleNamespace(dataset=range(100))
        qps = [0, 21, 42, 63]
        macro, by_qp = validate_qp_grid(None, None, None, loader, None, args, qps)

        self.assertEqual([call.kwargs['fixed_qp'] for call in validate.call_args_list], qps)
        self.assertEqual(set(by_qp), {'0', '21', '42', '63'})
        self.assertEqual(macro['sample_count'], 400)
        self.assertTrue(all(row['validation_dataset_samples'] == 100 for row in by_qp.values()))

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

    def test_rate_surrogates_stay_in_supported_range(self):
        encoder = GaussianEncoder()
        symbols = torch.zeros(1, 1, 1, 1)
        low = encoder.forward_rate(symbols, torch.full_like(symbols, 1e-9))
        lower_bound = encoder.forward_rate(
            symbols, torch.full_like(symbols, encoder.scale_min)
        )
        high = encoder.forward_rate(symbols, torch.full_like(symbols, 100.0))
        upper_bound = encoder.forward_rate(
            symbols, torch.full_like(symbols, encoder.scale_max)
        )
        self.assertTrue(torch.equal(low, lower_bound))
        self.assertTrue(torch.equal(high, upper_bound))
        self.assertEqual(
            encoder.forward_rate(symbols.half(), torch.ones_like(symbols).half()).dtype,
            torch.float32,
        )
        estimator = BitEstimator(qp_num=72, channel=2).half()
        rate = estimator.forward_rate(torch.zeros(1, 2, 1, 1).half(), qp=21)
        self.assertEqual(rate.dtype, torch.float32)
        self.assertTrue(torch.isfinite(rate).all())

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
