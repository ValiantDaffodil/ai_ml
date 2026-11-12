"""Regression tests; all output stays in temporary directories."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

import p1_create_raw_keypoints as p1
import p2_create_dataset as p2
import p3_train_mlp as p3
import p4_predict as p4
from pose_data import create_sequences, load_pose


def write_pose(path, ids=range(45), fps=30):
    rows = [[t, j, t * 0.001, j * 0.01, 0.0, 0.7] for t in ids for j in range(33)]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, data=np.asarray(rows), fps=fps)


class PipelineTests(unittest.TestCase):
    def test_p1_tasks_output_and_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            landmarks = [SimpleNamespace(x=1., y=2., z=3., visibility=0.8) for _ in range(33)]
            result = SimpleNamespace(pose_world_landmarks=[landmarks])
            with patch.object(p1.cv2, "VideoCapture") as capture, patch.object(p1, "ensure_model", return_value=Path("model.task")), patch.object(p1.mp.tasks.vision.PoseLandmarker, "create_from_options") as create:
                capture.return_value.isOpened.return_value = True
                capture.return_value.get.return_value = 30
                capture.return_value.read.side_effect = [(True, frame), (True, frame), (False, None)]
                detector = create.return_value.__enter__.return_value
                detector.detect_for_video.return_value = result
                output = p1.extract_3d_keypoints("video.mp4", Path(directory) / "class", "sample")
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
            dataset.mkdir()
            for label in ("a", "b", "c"):
                for i in range(2):
                    write_pose(raw / label / f"{i}.npz")
            with patch.object(p2, "INPUT_DIR", raw), patch.object(p2, "OUTPUT_DIR", dataset):
                p2.build_dataset()
            self.assertEqual(np.load(dataset / "X_train.npy").shape, (6, 30, 99))
            with patch.object(p3, "DATA_DIR", dataset), patch.object(p3, "MODEL_DIR", models), patch.object(p3, "EPOCHS", 1):
                p3.main()
            checkpoint = torch.load(models / "best_mlp.pth", weights_only=True)
            self.assertEqual(len(checkpoint["labels"]), 3)
            with patch.object(p4, "ROOT", root), patch.object(p4, "MODEL_PATH", models / "best_mlp.pth"), patch.object(p4, "LABEL_PATH", dataset / "labels.json"), patch("sys.argv", ["p4", "--input", str(raw / "a" / "0.npz"), "--no-vis"]):
                p4.main()
            csv = next((root / "data" / "output").glob("*.csv"))
            import pandas as pd
            self.assertAlmostEqual(pd.read_csv(csv).visibility.iloc[0], 0.7, places=5)
            write_pose(raw / "c" / "1.npz", fps=60)
            with patch.object(p2, "INPUT_DIR", raw), patch.object(p2, "OUTPUT_DIR", dataset):
                with self.assertRaisesRegex(ValueError, "Mixed FPS"):
                    p2.build_dataset()


if __name__ == "__main__":
    unittest.main()
