"""Correct pose ground height and export training archives and Unity CSV files."""

import argparse
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pose_data import create_height_corrected_target, load_pose, pose_rows

RAW_KEYPOINTS_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"

def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    return load_pose(npz_path)[0]


def export_unity_csv(motion, output_path: str | Path, frame_ids=None, visibility=None):
    """Export validated poses, preserving source frame IDs and visibility."""
    rows = pose_rows(motion, frame_ids, visibility)
    df = pd.DataFrame(
        rows, columns=["frame", "landmark", "x", "y", "z", "visibility"]
    )
    df = df.astype({"frame": np.int64, "landmark": np.int64})

    output_file = Path(output_path).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Correct pose ground height and export NPZ/NPY/CSV")
    parser.add_argument("--input-dir", type=Path, default=RAW_KEYPOINTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--vis", action="store_true", help="Preview the last processed sequence")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Raw keypoint directory not found: {args.input_dir}")
    if args.output_dir.resolve().is_relative_to(args.input_dir.resolve()):
        parser.error("--output-dir must be outside --input-dir")
    paths = sorted(args.input_dir.rglob("*.npz"))
    print(f"Found {len(paths)} raw keypoint files")
    if not paths:
        raise ValueError(f"No pose NPZ files found: {args.input_dir}")

    preview = None
    for path in paths:
        base = path.stem
        output_dir = args.output_dir / path.relative_to(args.input_dir).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        raw_seq, frame_ids, visibility, fps = load_pose(path)
        raw_out_path = output_dir / f"{base}_raw.npy"
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = output_dir / f"{base}_target.npy"
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        output_path = output_dir / f"{base}_target.csv"
        export_unity_csv(target_seq, output_path, frame_ids, visibility)

        target_rows = pose_rows(target_seq, frame_ids, visibility)
        target_archive = output_dir / f"{base}_target.npz"
        np.savez_compressed(target_archive, data=target_rows, fps=fps)
        print(f"Saved training target: {target_archive}")
        if args.vis:
            preview = (target_seq, frame_ids, fps)

    print("\nDone processing all keypoint files.")

    if preview is not None:
        from utils.viser_test import PoseViser
        target_seq, frame_ids, fps = preview
        timeline = np.full((int(frame_ids[-1]) + 1, 33, 3), np.nan, dtype=np.float32)
        timeline[frame_ids] = target_seq
        vis = PoseViser(fps=fps)
        vis.play_sequence(timeline)


if __name__ == "__main__":
    main()
