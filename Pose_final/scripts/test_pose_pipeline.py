"""Regression tests; all output stays in temporary directories."""
from types import SimpleNamespace
from collections.abc import Iterable
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

import p1_create_raw_keypoints as p1
import p2_post_processing as p2
import p3_create_dataset as p3
import p4_train_mlp as p4
import p5_predict as p5
from pose_data import create_sequences, load_pose


def write_pose(path, ids: Iterable[int] = range(45), fps=30):
    rows = [[t, j, t * 0.001, j * 0.01, 0.0, 0.7] for t in ids for j in range(33)]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=np.asarray(rows), fps=fps)


class PipelineTests(unittest.TestCase):
    def test_p2_class_folders_and_optional_viewer(self):
        import pandas as pd

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, processed = root / "raw", root / "processed"
            ids = list(range(20)) + list(range(21, 46))
            for label in ("a", "b"):
                write_pose(raw / label / "sample.npz", ids=ids, fps=60)
            arguments = ["p2", "--input-dir", str(raw), "--output-dir", str(processed)]
            viewer = Mock()
            viewer_module = {"utils.viser_test": SimpleNamespace(PoseViser=viewer)}
            with patch("sys.argv", arguments), patch.dict("sys.modules", viewer_module):
                p2.main()
                viewer.assert_not_called()
            for label in ("a", "b"):
                target = np.load(processed / label / "sample_target.npy")
                archived_target, frame_ids, _, fps = load_pose(processed / label / "sample_target.npz")
                np.testing.assert_array_equal(archived_target, target)
                np.testing.assert_array_equal(frame_ids, ids)
                self.assertEqual(fps, 60)
                self.assertEqual(target.shape, (45, 33, 3))
                self.assertTrue((target[:, :, 1] >= 0).all())
                csv = pd.read_csv(processed / label / "sample_target.csv")
                self.assertEqual(csv.frame.unique().tolist(), ids)
                self.assertAlmostEqual(csv.visibility.iloc[0], 0.7, places=5)
            with patch("sys.argv", arguments + ["--vis"]), patch.dict("sys.modules", viewer_module):
                p2.main()
                viewer.assert_called_once_with(fps=60)
                timeline = viewer.return_value.play_sequence.call_args.args[0]
                self.assertEqual(timeline.shape, (46, 33, 3))
                self.assertTrue(np.isnan(timeline[20]).all())

    def test_p1_tasks_output_and_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "한글 모델.task"
            model_path.write_bytes(b"test model contents")
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            landmarks = [SimpleNamespace(x=1., y=2., z=3., visibility=0.8) for _ in range(33)]
            result = SimpleNamespace(pose_world_landmarks=[landmarks])
            with patch.object(p1.cv2, "VideoCapture") as capture, patch.object(p1, "ensure_model", return_value=model_path), patch.object(p1.mp.tasks.vision.PoseLandmarker, "create_from_options") as create:
                capture.return_value.isOpened.return_value = True
                capture.return_value.get.return_value = 30
                capture.return_value.read.side_effect = [(True, frame), (True, frame), (False, None)]
                detector = create.return_value.__enter__.return_value
                detector.detect_for_video.return_value = result
                output = p1.extract_3d_keypoints("video.mp4", Path(directory) / "class", "sample")
                base_options = create.call_args.args[0].base_options
                self.assertEqual(base_options.model_asset_buffer, model_path.read_bytes())
                self.assertIsNone(base_options.model_asset_path)
                self.assertEqual([call.args[1] for call in detector.detect_for_video.call_args_list], [0, 33])
                motion, ids, visibility, fps = load_pose(output)
                self.assertEqual(motion.shape, (2, 33, 3))
                self.assertEqual(motion[0, 0, 1], -2)
                self.assertAlmostEqual(float(visibility[0, 0]), 0.8)
                self.assertEqual(fps, 30)
                capture.return_value.release.assert_called_once()

    def test_gaps_and_invalid_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.npz"
            write_pose(path, list(range(20)) + list(range(21, 41)))
            motion, ids, _, _ = load_pose(path)
            self.assertEqual(len(create_sequences(motion, ids)), 0)
            self.assertEqual(len(create_sequences(np.zeros((45, 33, 3)))), 2)
            np.savez(path, data=np.zeros((33, 6)))
            with self.assertRaises(ValueError):
                load_pose(path)

    def test_p1_failed_capture_and_filenames(self):
        self.assertEqual(p1.safe_name("CON"), "_CON")
        self.assertNotIn(":", p1.safe_name("a:b?c"))
        with patch.object(p1.cv2, "VideoCapture") as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaises(ValueError):
                p1.extract_3d_keypoints("missing.mp4")
            capture.return_value.release.assert_called_once()

    def test_dataset_train_predict_three_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, dataset, models = root / "raw", root / "dataset", root / "models"
            processed = root / "processed"
            p2_args = ["p2", "--input-dir", str(raw), "--output-dir", str(processed)]
            dataset.mkdir()
            for label in ("a", "b", "c"):
                for i in range(2):
                    write_pose(raw / label / f"{i}.npz")
            with patch("sys.argv", p2_args):
                p2.main()
            with patch.object(p3, "INPUT_DIR", processed), patch.object(p3, "OUTPUT_DIR", dataset):
                p3.build_dataset()
            x_train = np.load(dataset / "x_train.npy")
            self.assertEqual(x_train.shape, (6, 30, 99))
            self.assertTrue((x_train[:, :, 31 * 3 + 1] == 0).all())
            with patch.object(p4, "DATA_DIR", dataset), patch.object(p4, "MODEL_DIR", models), patch.object(p4, "EPOCHS", 1):
                p4.main()
            checkpoint = torch.load(models / "best_mlp.pth", weights_only=True)
            self.assertEqual(len(checkpoint["labels"]), 3)
            with patch.object(p5, "ROOT", root), patch.object(p5, "MODEL_PATH", models / "best_mlp.pth"), patch.object(p5, "LABEL_PATH", dataset / "labels.json"), patch("sys.argv", ["p5", "--input", str(raw / "a" / "0.npz"), "--no-vis"]):
                p5.main()
            csv = next((root / "data" / "output").glob("*.csv"))
            import pandas as pd
            self.assertAlmostEqual(pd.read_csv(csv).visibility.iloc[0], 0.7, places=5)
            write_pose(raw / "c" / "1.npz", fps=60)
            with patch("sys.argv", p2_args):
                p2.main()
            with patch.object(p3, "INPUT_DIR", processed), patch.object(p3, "OUTPUT_DIR", dataset):
                with self.assertRaisesRegex(ValueError, "Mixed FPS"):
                    p3.build_dataset()


if __name__ == "__main__":
    unittest.main()
