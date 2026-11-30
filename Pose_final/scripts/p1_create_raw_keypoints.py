"""Extract world landmarks with MediaPipe Tasks (VIDEO mode)."""
import argparse
import csv
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
import warnings

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
RAW_KEYPOINT_DIR = ROOT / "data" / "raw_keypoints"
RAW_TEST_DIR = ROOT / "data" / "test_keypoints"
MODEL_PATH = ROOT / "models" / "pose_landmarker_heavy.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
LANDMARK_COUNT = 33
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{prefix}{index}" for prefix in ("COM", "LPT") for index in range(1, 10)
}


def safe_name(value: str) -> str:
    """Return a bounded Windows-safe filename component, without an extension."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', value).strip(' .')[:120].rstrip(' .')
    if not name or name in {'.', '..'}:
        raise ValueError("A nonempty name is required")
    return '_' + name if name.split('.')[0].upper() in RESERVED_NAMES else name


def download_youtube(url: str) -> tuple[Path, str]:
    from pytubefix import YouTube
    yt = YouTube(url)
    name = safe_name(f"{yt.video_id}_{yt.title}")
    stream = yt.streams.filter(file_extension="mp4", only_video=True).order_by("resolution").desc().first()
    if stream is None:
        raise RuntimeError(f"No MP4 video stream: {url}")
    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    path = stream.download(output_path=str(RAW_VIDEO_DIR), filename=f"{name}.mp4")
    return Path(path), name


def ensure_model(path: str | Path) -> Path:
    """Download the default model atomically; custom models must already exist."""
    path = Path(path).resolve()
    if not path.is_file():
        if path != MODEL_PATH.resolve():
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as out:
                temporary = Path(out.name)
                with urlopen(MODEL_URL, timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            if temporary.stat().st_size == 0:
                raise ValueError("Downloaded model is empty")
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return path


def landmark_rows(landmarks, frame_index: int) -> list[list[float]]:
    """Validate one complete pose and flip Y for the downstream coordinate system."""
    if len(landmarks) != LANDMARK_COUNT:
        raise ValueError(f"Expected {LANDMARK_COUNT} landmarks at frame {frame_index}")
    rows = []
    for index, landmark in enumerate(landmarks):
        coordinates = (landmark.x, landmark.y, landmark.z)
        if any(value is None for value in coordinates) or not np.isfinite(coordinates).all():
            raise ValueError(f"Invalid coordinates at frame {frame_index}, landmark {index}")
        visibility = landmark.visibility if landmark.visibility is not None else 0.0
        if not np.isfinite(visibility) or not 0 <= visibility <= 1:
            raise ValueError(f"Invalid visibility at frame {frame_index}, landmark {index}")
        x, y, z = coordinates
        rows.append([frame_index, index, x, -y, z, visibility])
    return rows


def save_keypoints(path: Path, rows: list[list[float]], fps: float, total_frames: int) -> None:
    """Replace the destination only after a complete archive has been written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as output:
            temporary = Path(output.name)
            np.savez_compressed(
                output, data=np.asarray(rows, dtype=np.float64), fps=fps,
                total_frames=total_frames, extractor="tasks_pose_landmarker_heavy",
            )
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def extract_3d_keypoints(
    video_path: str | Path,
    dir_path: str | Path = RAW_KEYPOINT_DIR,
    name: str = "Data",
    model_path: str | Path = MODEL_PATH,
) -> Path:
    """Extract world poses, preserving source frame IDs, FPS and missing-pose gaps."""
    out_path = Path(dir_path) / f"{safe_name(name)}.npz"
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid FPS")
        if not np.isclose(fps, 30, atol=0.1):
            warnings.warn(
                f"Source FPS is {fps:g}. Use consistent FPS for training/test videos.",
                stacklevel=2,
            )
        # Python handles Unicode paths; avoid MediaPipe's native Windows file loader.
        model_data = ensure_model(model_path).read_bytes()
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=model_data),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        frame_idx, last_timestamp = 0, -1
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # VIDEO mode requires strictly increasing millisecond timestamps.
                timestamp = max(last_timestamp + 1, round(frame_idx * 1000 / fps))
                last_timestamp = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, timestamp)
                if result.pose_world_landmarks:
                    rows.extend(landmark_rows(result.pose_world_landmarks[0], frame_idx))
                frame_idx += 1
    finally:
        cap.release()
    if not rows:
        raise ValueError(f"No pose detected: {video_path}")
    save_keypoints(out_path, rows, fps, frame_idx)
    print(f"Saved {len(rows) // LANDMARK_COUNT}/{frame_idx} detected frames: {out_path}")
    return out_path


def load_video_list(list_path: str | Path) -> list[tuple[str | Path, str]]:
    """Read source/label pairs. Resolve local paths relative to the CSV file."""
    list_path = Path(list_path).resolve()
    entries = []
    with list_path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, strict=True)
        if reader.fieldnames != ["source", "label"]:
            raise ValueError(f"{list_path}: expected CSV header source,label")
        for row in reader:
            source = (row["source"] or "").strip()
            label = (row["label"] or "").strip()
            if None in row or not source or not label:
                raise ValueError(f"{list_path}:{reader.line_num}: expected a source and a label")
            try:
                label = safe_name(label)
            except ValueError as error:
                raise ValueError(f"{list_path}:{reader.line_num}: {error}") from error
            if not source.lower().startswith("https://"):
                source = (list_path.parent / Path(source).expanduser()).resolve()
                if not source.is_file():
                    raise ValueError(f"{list_path}:{reader.line_num}: video file not found: {source}")
            entries.append((source, label))
    if not entries:
        raise ValueError(f"{list_path}: no video entries")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", action="append", help="YouTube URL; repeat for multiple videos")
    source.add_argument("--video", type=Path, help="Local video")
    source.add_argument("--video-list", type=Path, help="UTF-8 CSV with source,label columns")
    parser.add_argument("--label", help="Class folder for --video or --url, e.g. forehand")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    output_root = RAW_KEYPOINT_DIR if args.split == "train" else RAW_TEST_DIR
    if args.video_list is not None:
        if args.label is not None:
            parser.error("--label is set per row with --video-list")
        try:
            entries = load_video_list(args.video_list)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(str(error))

    else:
        if args.label is None:
            parser.error("--label is required with --video or --url")
        try:
            label = safe_name(args.label or "")
        except ValueError as error:
            parser.error(str(error))
        sources = [args.video] if args.video is not None else args.url
        entries = [(video, label) for video in sources]

    # Resolve the entire batch before extraction so duplicate names cannot partly
    # overwrite results before an input error is reported. Match Windows casing.
    destinations = set()
    jobs = []
    for video, label in entries:
        path, name = (video, video.stem) if isinstance(video, Path) else download_youtube(video)
        directory = output_root / label
        destination = directory / f"{safe_name(name)}.npz"
        key = str(destination.resolve()).casefold()
        if key in destinations:
            parser.error(f"Multiple inputs map to the same output: {destination}")
        destinations.add(key)
        jobs.append((path, directory, name))

    for path, directory, name in jobs:
        extract_3d_keypoints(path, directory, name, args.model)


if __name__ == "__main__":
    main()
