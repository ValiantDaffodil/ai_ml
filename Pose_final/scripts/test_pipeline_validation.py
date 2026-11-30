"""Regression coverage for data boundaries, training failures and batched inference."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import torch

import p2_post_processing as p2
import p2_smooth_motion as smoothing
import p3_create_dataset as p3
import p4_train_mlp as p4
import p5_predict as p5
from pose_data import create_sequences, load_pose, validate_labels, validate_metadata
from test_pose_pipeline import write_pose


def write_training_data(root):
    (root / "labels.json").write_text(json.dumps({"a": 0, "b": 1}), encoding="utf-8")
    for split in ("train", "val"):
        np.save(root / f"x_{split}.npy", np.zeros((2, 30, 99), dtype=np.float32))
        np.save(root / f"y_{split}.npy", np.array([0, 1], dtype=np.int64))


class ValidationTests(unittest.TestCase):
    def test_csv_preserves_gaps_and_rejects_mismatched_visibility(self):
        motion = np.arange(2 * 33 * 3, dtype=np.float32).reshape(2, 33, 3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.csv"
            p2.export_unity_csv(motion, path, np.array([2, 9]))
            data = pd.read_csv(path)
            self.assertEqual(data.frame.unique().tolist(), [2, 9])
            np.testing.assert_array_equal(data[["x", "y", "z"]], motion.reshape(-1, 3))
            original = path.read_bytes()
            with self.assertRaisesRegex(ValueError, "Visibility"):
                p2.export_unity_csv(motion, path, visibility=np.ones((2, 32)))
            self.assertEqual(path.read_bytes(), original)

    def test_p2_rejects_output_inside_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for output in (root, root / "nested"):
                with self.subTest(output=output), patch("sys.argv", [
                    "p2", "--input-dir", str(root), "--output-dir", str(output)
                ]):
                    with self.assertRaises(SystemExit) as error:
                        p2.main()
                    self.assertEqual(error.exception.code, 2)

    def test_short_videos_do_not_occupy_validation_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, outputs = root / "processed", root / "dataset"
            for label in ("a", "b"):
                write_pose(inputs / label / "short_target.npz", range(10))
                for index in range(2):
                    write_pose(inputs / label / f"{index}_target.npz")
            with patch.object(p3, "INPUT_DIR", inputs), patch.object(p3, "OUTPUT_DIR", outputs):
                p3.build_dataset()
            for split in ("train", "val"):
                self.assertEqual(np.load(outputs / f"x_{split}.npy").shape, (4, 30, 99))
                self.assertEqual(set(np.load(outputs / f"y_{split}.npy").tolist()), {0, 1})

    def test_invalid_labels_and_metadata(self):
        for labels in ([], {}, {"a": 0}, {"a": 0, "b": 0},
                       {"a": False, "b": True}, {"": 0, "b": 1}):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                validate_labels(labels)
        for metadata in ([], {"fps": 0}, {"fps": "30"}, {"fps": np.inf},
                         {"seq_length": 15}, {"stride": 1}, {"height_correction": "unknown"}):
            with self.subTest(metadata=metadata), self.assertRaises(ValueError):
                validate_metadata(metadata)
        validate_metadata({})  # Legacy checkpoints are still supported.

    def test_invalid_training_arrays_and_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_training_data(root)
            splits, labels, metadata = p4.load_training_data(root)
            self.assertEqual(len(splits), 2)
            self.assertEqual(labels, {"a": 0, "b": 1})
            self.assertEqual(metadata, {})
            for inputs in (np.empty((0, 30, 99)), np.zeros((2, 10, 99)),
                           np.full((2, 30, 99), np.nan)):
                with self.subTest(shape=inputs.shape):
                    np.save(root / "x_train.npy", inputs)
                    with self.assertRaisesRegex(ValueError, "train:"):
                        p4.load_training_data(root)
            write_training_data(root)
            np.save(root / "y_val.npy", np.array([0, 2]))
            with self.assertRaisesRegex(ValueError, "val: invalid labels"):
                p4.load_training_data(root)
            write_training_data(root)
            (root / "metadata.json").write_text('{"height_correction": "unknown"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "height_correction"):
                p4.load_training_data(root)

    def test_checkpoint_failure_preserves_previous_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "best.pth"
            path.write_bytes(b"previous checkpoint")

            def failed_save(_checkpoint, output):
                output.write(b"partial checkpoint")
                raise OSError("disk full")

            model = p4.ActionMLP()
            with patch.dict(vars(torch), save=Mock(side_effect=failed_save)):
                with self.assertRaisesRegex(OSError, "disk full"):
                    p4.save_checkpoint(path, model, {"a": 0, "b": 1}, {})
            self.assertEqual(path.read_bytes(), b"previous checkpoint")
            self.assertEqual(list(root.iterdir()), [path])

    def test_batch_prediction_matches_full_window_average(self):
        torch.manual_seed(7)
        model = p4.ActionMLP(num_classes=3).eval()
        sequences = np.random.default_rng(7).normal(size=(5, 30, 99)).astype(np.float32)
        with torch.inference_mode():
            expected = torch.softmax(model(torch.from_numpy(sequences)), dim=1).double().mean(dim=0)
        batch_sizes = []
        hook = model.register_forward_pre_hook(lambda _model, args: batch_sizes.append(len(args[0])))
        try:
            actual = p5.predict_probabilities(model, sequences, torch.device("cpu"), batch_size=2)
        finally:
            hook.remove()
        self.assertEqual(batch_sizes, [2, 2, 1])
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)

    def test_nonfinite_model_outputs_are_rejected(self):
        class InvalidModel(torch.nn.Module):
            def forward(self, inputs):
                return torch.full((len(inputs), 2), float("nan"))

        inputs = np.zeros((2, 30, 99), dtype=np.float32)
        model = InvalidModel()
        with self.assertRaisesRegex(ValueError, "logits"):
            p5.predict_probabilities(model, inputs, torch.device("cpu"))
        loader = [(torch.from_numpy(inputs), torch.tensor([0, 1]))]
        with self.assertRaisesRegex(ValueError, "Non-finite loss"):
            p4.run_epoch(model, loader, torch.nn.CrossEntropyLoss(), torch.device("cpu"))

    def test_smoothing_does_not_cross_gaps_or_truncate_integer_input(self):
        motion = np.zeros((4, 33, 3), dtype=np.int32)
        motion[1] = 10
        motion[2:] = 100
        result = smoothing.smooth_motion(motion, np.array([0, 1, 5, 6]), 30)
        self.assertTrue(np.issubdtype(result.dtype, np.floating))
        self.assertTrue(((result[:2] > 0) & (result[:2] < 10)).all())
        np.testing.assert_array_equal(result[2:], 100)

    def test_invalid_frame_ids_and_visibility(self):
        motion = np.zeros((2, 33, 3), dtype=np.float32)
        for ids in ([0, 0], [-1, 1], [0.0, 1.5], [0.0, np.nan]):
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, "Frame IDs"):
                create_sequences(motion, ids)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.npz"
            write_pose(path)
            with np.load(path) as archive:
                rows = archive["data"].copy()
            rows[0, 5] = 1.1
            np.savez(path, data=rows)
            with self.assertRaisesRegex(ValueError, "Visibility"):
                load_pose(path)


if __name__ == "__main__":
    unittest.main()
