"""Smooth pose jitter within continuous frame runs and export the corrected motion."""

import argparse
from pathlib import Path

import numpy as np

from p2_post_processing import RAW_KEYPOINTS_DIR, ROOT, export_unity_csv
from pose_data import create_height_corrected_target, load_pose, pose_rows, validate_motion


OUT_DIR = ROOT / "data" / "processed_smoothed"
DEFAULT_SIGMA_MS = 50.0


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
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--sigma-ms", type=float, default=DEFAULT_SIGMA_MS,
                        help="Gaussian smoothing strength in milliseconds (default: %(default)s)")
    args = parser.parse_args()
    input_dir: Path = args.input_dir
    if not np.isfinite(args.sigma_ms) or args.sigma_ms <= 0:
        parser.error("--sigma-ms must be finite and positive")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Raw keypoint directory not found: {input_dir}")
    if args.output_dir.resolve().is_relative_to(input_dir.resolve()):
        parser.error("--output-dir must be outside --input-dir")

    paths = sorted(input_dir.rglob("*.npz"))
    if not paths:
        raise ValueError(f"No pose NPZ files found: {input_dir}")

    for path in paths:
        motion, frame_ids, visibility, fps = load_pose(path)
        smoothed = smooth_motion(motion, frame_ids, fps, args.sigma_ms)
        target = create_height_corrected_target(smoothed)

        output_dir = args.output_dir / path.relative_to(input_dir).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{path.stem}_smoothed"
        np.save(output_dir / f"{stem}.npy", target)
        export_unity_csv(target, output_dir / f"{stem}.csv", frame_ids, visibility)

        rows = pose_rows(target, frame_ids, visibility)
        archive = output_dir / f"{stem}.npz"
        with np.load(path, allow_pickle=False) as source:
            total_frames = int(source["total_frames"]) if "total_frames" in source else int(frame_ids[-1]) + 1
        np.savez_compressed(archive, data=rows, fps=fps, total_frames=total_frames,
                            smoothing_sigma_ms=args.sigma_ms)
        print(f"Saved smoothed motion: {archive}")


if __name__ == "__main__":
    main()
