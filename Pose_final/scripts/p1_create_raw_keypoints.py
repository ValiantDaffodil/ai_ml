"""Extract world landmarks with MediaPipe Tasks (VIDEO mode)."""
import argparse
from pathlib import Path
import re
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


def safe_name(value):
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', value).strip(' .')[:120]
    if not name or name in {'.', '..'}:
        raise ValueError("A nonempty name is required")
    reserved = {'CON', 'PRN', 'AUX', 'NUL'}
    reserved.update(f'{prefix}{i}' for prefix in ('COM', 'LPT') for i in range(1, 10))
    return '_' + name if name.split('.')[0].upper() in reserved else name


def download_youtube(url):
    from pytubefix import YouTube
    yt = YouTube(url)
    name = safe_name(f"{yt.video_id}_{yt.title}")
    stream = yt.streams.filter(file_extension="mp4", only_video=True).order_by("resolution").desc().first()
    if stream is None:
        raise RuntimeError(f"No MP4 video stream: {url}")
    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    path = stream.download(output_path=str(RAW_VIDEO_DIR), filename=f"{name}.mp4")
    return Path(path), name


def ensure_model(path):
    path = Path(path)
    if not path.is_file():
        if path != MODEL_PATH:
            raise FileNotFoundError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        try:
            with urlopen(MODEL_URL, timeout=120) as response, temporary.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return path


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data", model_path=MODEL_PATH):
    cap = cv2.VideoCapture(str(video_path))
    rows = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no valid FPS")
        if not np.isclose(fps, 30, atol=0.1):
            warnings.warn(f"Source FPS is {fps:g}. Use consistent FPS for training/test videos.")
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
                timestamp = max(last_timestamp + 1, round(frame_idx * 1000 / fps))
                last_timestamp = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, timestamp)
                if result.pose_world_landmarks:
                    for i, lm in enumerate(result.pose_world_landmarks[0]):
                        x, y, z = lm.x, lm.y, lm.z
                        if x is None or y is None or z is None:
                            raise ValueError(f"Missing landmark coordinates at frame {frame_idx}, landmark {i}")
                        rows.append([frame_idx, i, x, -y, z,
                                     lm.visibility if lm.visibility is not None else 0.0])
                frame_idx += 1
    finally:
        cap.release()
    if not rows:
        raise ValueError(f"No pose detected: {video_path}")
    output_dir = Path(dir_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{safe_name(name)}.npz"
    np.savez_compressed(out_path, data=np.asarray(rows, dtype=np.float64), fps=fps,
                        total_frames=frame_idx, extractor="tasks_pose_landmarker_heavy")
    print(f"Saved {len(rows) // 33}/{frame_idx} detected frames: {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--url", action="append", help="YouTube URL; repeat for multiple videos")
    source.add_argument("--video", type=Path, help="Local video")
    parser.add_argument("--label", required=True, help="Class folder, e.g. forehand")
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    directory = (RAW_KEYPOINT_DIR if args.split == "train" else RAW_TEST_DIR) / safe_name(args.label)
    if args.video:
        extract_3d_keypoints(args.video, directory, args.video.stem, args.model)
    else:
        for url in args.url:
            path, name = download_youtube(url)
            extract_3d_keypoints(path, directory, name, args.model)


if __name__ == "__main__":
    main()
