"""Correct pose height, optionally smooth motion, and export NPY, NPZ and Unity CSV."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pose_data import create_height_corrected_target, load_pose, pose_rows, validate_motion


ROOT = Path(__file__).resolve().parents[1]
RAW_KEYPOINTS_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed_smoothed"
DEFAULT_SIGMA_MS = 50.0


def export_unity_csv(motion, output_path, frame_ids=None, visibility=None):
    rows = pose_rows(motion, frame_ids, visibility)
    frame = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.astype({"frame": np.int64, "landmark": np.int64}).to_csv(path, index=False)


def smooth_motion(motion, frame_ids, fps, sigma_ms=DEFAULT_SIGMA_MS):
    """Apply a symmetric Gaussian filter independently to each continuous run."""
    motion, frame_ids = validate_motion(motion, frame_ids)
    if not np.isfinite(sigma_ms) or sigma_ms <= 0:
        raise ValueError("Smoothing sigma must be finite and positive")
    sigma_frames = (sigma_ms / 1000.0) * fps
    if not np.isfinite(sigma_frames) or sigma_frames <= 0:
        raise ValueError("Smoothing sigma in frames must be finite and positive")

    smoothed = motion.copy()
    if sigma_frames < 0.1:
        return smoothed

    boundaries = np.r_[0, np.flatnonzero(np.diff(frame_ids) != 1) + 1, len(motion)]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        length = end - start
        if length < 2:
            continue

        radius = int(np.ceil(min(3.0 * sigma_frames, length - 1)))
        offsets = np.arange(-radius, radius + 1)
        weights = np.exp(-0.5 * (offsets / sigma_frames) ** 2)
        weights /= weights.sum()
        segment = np.pad(
            motion[start:end].astype(np.float64),
            ((radius, radius), (0, 0), (0, 0)),
            mode="edge",
        )
        average = np.zeros((length, *motion.shape[1:]), dtype=np.float64)
        for index, weight in enumerate(weights):
            average += weight * segment[index:index + length]
        smoothed[start:end] = average

    return smoothed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RAW_KEYPOINTS_DIR)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--vis", action="store_true", help="Preview the last processed archive")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--height-only", action="store_true", help="Export raw and height-corrected poses")
    mode.add_argument("--sigma-ms", type=float, default=DEFAULT_SIGMA_MS,
                      help="Gaussian smoothing strength in milliseconds (default: %(default)s)")
    args = parser.parse_args()
    input_dir: Path = args.input_dir
    if not np.isfinite(args.sigma_ms) or args.sigma_ms <= 0:
        parser.error("--sigma-ms must be finite and positive")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Raw keypoint directory not found: {input_dir}")
    output_root = args.output_dir or (ROOT / "data" / "processed" if args.height_only else OUT_DIR)
    if output_root.resolve().is_relative_to(input_dir.resolve()):
        parser.error("--output-dir must be outside --input-dir")

    paths = sorted(input_dir.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No pose NPZ files found: {input_dir}")

    for path in paths:
        motion, frame_ids, visibility, fps = load_pose(path)
        output_dir = output_root / path.relative_to(input_dir).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {}
        if args.height_only:
            np.save(output_dir / f"{path.stem}_raw.npy", motion)
            stem = f"{path.stem}_target"
        else:
            motion = smooth_motion(motion, frame_ids, fps, args.sigma_ms)
            stem = f"{path.stem}_smoothed"
            metadata["smoothing_sigma_ms"] = args.sigma_ms
        target = create_height_corrected_target(motion)
        np.save(output_dir / f"{stem}.npy", target)
        export_unity_csv(target, output_dir / f"{stem}.csv", frame_ids, visibility)

        rows = pose_rows(target, frame_ids, visibility)
        archive = output_dir / f"{stem}.npz"
        with np.load(path, allow_pickle=False) as source:
            total_frames = int(source["total_frames"]) if "total_frames" in source else int(frame_ids[-1]) + 1
        np.savez_compressed(archive, data=rows, fps=fps, total_frames=total_frames, **metadata)
        print(f"Saved processed motion: {archive}")
        if args.vis and path == paths[-1]:
            from test_view_keypoints import view_pose
            view_pose(archive)


if __name__ == "__main__":
    main()
