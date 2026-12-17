"""CPU routing/input fixtures, not checkpoint loading or GPU training."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import training_profiles

from training_profiles import prepare


class ProfileTests(unittest.TestCase):
    def test_legacy_routes_unchanged(self):
        for name in ("det", "det-seg", "three-task"):
            args = [name, "--help"]
            self.assertEqual(prepare(args), args)

    def test_help_needs_no_model_files(self):
        self.assertEqual(prepare(["det-exact", "--help"]),
                         ["det-seg", "--alpha_det", "1.0", "--rate_mode", "exact", "--help"])

    def test_objective_overrides_and_diagnostics_refused(self):
        for args in (["det-exact","--alpha_det=0.5"],["det-seg-exact","--rate_mode","surrogate"],
                     ["det-exact","--random_init"],["det-exact","--random_i"],["det-exact","--self_c"]):
            with self.assertRaises(ValueError):
                prepare(args)

    def test_explicit_paths_required(self):
        with self.assertRaisesRegex(ValueError, "explicit verified inputs"):
            prepare(["det-exact"])

    def test_paths_and_calibrated_seg_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); dataset=root/"dataset";dataset.mkdir()
            weights=root/"fixture_only.pth";weights.write_text("No model data; input-routing fixture only")
            args=["--dataset",str(dataset),"--model_path_i",str(weights),
                  "--model_path_p",str(weights),"--det_weights",str(weights),
                  "--save_dir",str(root/"runs"),"--run_name","new_fixture"]
            self.assertEqual(prepare(["det-exact",*args])[:5],
                             ["det-seg","--alpha_det","1.0","--rate_mode","exact"])
            with self.assertRaisesRegex(ValueError, "segmentation needs"):
                prepare(["det-seg-exact",*args,"--seg_weights",str(weights)])
            self.assertEqual(prepare(["det-seg-exact",*args,"--seg_weights",str(weights),
                                     "--seg_scale","1.2"])[:3],["det-seg","--rate_mode","exact"])
            (root/"runs/new_fixture").mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                prepare(["det-exact",*args])
            # Compatible resume is still validated by the native trainer.
            self.assertIn("--resume",prepare(["det-exact",*args,"--resume"]))
            weights.unlink()
            with self.assertRaises(FileNotFoundError):
                prepare(["det-exact",*args])


    def test_relative_paths_are_forwarded_as_checked_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"dataset").mkdir()
            (root/"fixture.pth").write_text("CPU fixture, not weights")
            fake_file=root/"01_code/training_profiles.py"
            args=["det-exact","--dataset","dataset","--model_path_i=fixture.pth",
                  "--model_path_p","fixture.pth","--det_weights","fixture.pth",
                  "--save_dir","new_runs","--run_name","new"]
            with patch.object(training_profiles,"__file__",str(fake_file)):
                forwarded=prepare(args)
            self.assertEqual(forwarded[forwarded.index("--dataset")+1],str((root/"dataset").resolve()))
            self.assertIn("--model_path_i="+str((root/"fixture.pth").resolve()),forwarded)
            self.assertEqual(forwarded[forwarded.index("--save_dir")+1],str((root/"new_runs").resolve()))

if __name__ == "__main__":
    unittest.main()
