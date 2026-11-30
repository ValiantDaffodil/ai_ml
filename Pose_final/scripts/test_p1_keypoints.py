"""Extraction failure and input validation tests; no network or real model needed."""

from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from Pose_final.scripts import p1_create_raw_keypoints as p1


class ExtractionTests(unittest.TestCase):
    def test_invalid_pose_values(self):
        for changes in ({"x": None}, {"y": np.nan}, {"z": np.inf},
                        {"visibility": np.nan}, {"visibility": 1.1}):
            with self.subTest(changes=changes):
                values: dict[str, float | None] = dict(x=1.0, y=2.0, z=3.0, visibility=0.8)
                values.update(changes)
                landmarks = [SimpleNamespace(**values) for _ in range(33)]
                with self.assertRaisesRegex(ValueError, "frame 7, landmark 0"):
                    p1.landmark_rows(landmarks, 7)

    def test_pose_count_and_missing_visibility(self):
        with self.assertRaisesRegex(ValueError, "33 landmarks"):
            p1.landmark_rows([], 0)
        landmarks = [SimpleNamespace(x=1.0, y=2.0, z=3.0, visibility=None)
                     for _ in range(33)]
        rows = p1.landmark_rows(landmarks, 4)
        self.assertEqual(rows[0], [4, 0, 1.0, -2.0, 3.0, 0.0])

    def test_failed_save_preserves_existing_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose.npz"
            path.write_bytes(b"existing archive")

            def fail_save(output, **_metadata):
                output.write(b"partial archive")
                raise OSError("disk full")

            with patch.dict(vars(np), savez_compressed=Mock(side_effect=fail_save)):
                with self.assertRaisesRegex(OSError, "disk full"):
                    p1.save_keypoints(path, [[0, 0, 1, 2, 3, 0.8]], 30, 1)
            self.assertEqual(path.read_bytes(), b"existing archive")
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_failed_model_download_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.task"
            with patch.object(p1, "MODEL_PATH", path), patch.dict(
                vars(p1), urlopen=Mock(side_effect=OSError("download failed"))
            ):
                with self.assertRaisesRegex(OSError, "download failed"):
                    p1.ensure_model(path)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_empty_model_download_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.task"
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.read.return_value = b""
            with patch.object(p1, "MODEL_PATH", path), patch.dict(
                vars(p1), urlopen=Mock(return_value=response)
            ):
                with self.assertRaisesRegex(ValueError, "empty"):
                    p1.ensure_model(path)
            self.assertFalse(path.exists())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_invalid_fps_releases_capture(self):
        for fps in (0, -1, np.nan, np.inf):
            with self.subTest(fps=fps), patch.object(p1.cv2, "VideoCapture") as capture:
                capture.return_value.isOpened.return_value = True
                capture.return_value.get.return_value = fps
                with self.assertRaisesRegex(ValueError, "FPS"):
                    p1.extract_3d_keypoints("video.mp4")
                capture.return_value.release.assert_called_once()

    def test_missing_poses_preserve_frame_ids_and_release_on_failure(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            model = root / "model.task"
            model.write_bytes(b"mock model")
            capture = stack.enter_context(patch.object(p1.cv2, "VideoCapture")).return_value
            create = stack.enter_context(patch.object(
                p1.mp.tasks.vision.PoseLandmarker, "create_from_options"
            ))
            capture.isOpened.return_value = True
            capture.get.return_value = 30
            frame = np.zeros((8, 8, 3), dtype=np.uint8)
            landmarks = [SimpleNamespace(x=1.0, y=2.0, z=3.0, visibility=0.8)
                         for _ in range(33)]
            detector = create.return_value.__enter__.return_value
            for invalid in (False, True):
                with self.subTest(invalid=invalid):
                    capture.reset_mock()
                    capture.read.side_effect = [(True, frame)] * 3 + [(False, None)]
                    detector.detect_for_video.side_effect = [
                        SimpleNamespace(pose_world_landmarks=[landmarks]),
                        SimpleNamespace(pose_world_landmarks=[]),
                        ValueError("inference failed") if invalid else
                        SimpleNamespace(pose_world_landmarks=[landmarks]),
                    ]
                    path = root / "pose.npz"
                    if invalid:
                        original = path.read_bytes()
                        with self.assertRaisesRegex(ValueError, "inference failed"):
                            p1.extract_3d_keypoints("video.mp4", root, "pose", model)
                        self.assertEqual(path.read_bytes(), original)
                    else:
                        p1.extract_3d_keypoints("video.mp4", root, "pose", model)
                        with np.load(path) as archive:
                            np.testing.assert_array_equal(np.unique(archive["data"][:, 0]), [0, 2])
                            self.assertEqual(int(archive["total_frames"]), 3)
                    capture.release.assert_called_once()

    def test_duplicate_csv_destinations_fail_before_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "same.mp4").touch()
            (root / "same.avi").touch()
            csv_path = root / "videos.csv"
            csv_path.write_text("source,label\nsame.mp4,Class\nsame.avi,class\n", encoding="utf-8")
            arguments = ["p1", "--video-list", str(csv_path)]
            with patch("sys.argv", arguments), patch.object(p1, "extract_3d_keypoints") as extract:
                with self.assertRaises(SystemExit) as error:
                    p1.main()
                self.assertEqual(error.exception.code, 2)
                extract.assert_not_called()

    def test_filename_truncation_removes_trailing_dot(self):
        self.assertEqual(p1.safe_name("a" * 119 + ".tail"), "a" * 119)


if __name__ == "__main__":
    unittest.main()
