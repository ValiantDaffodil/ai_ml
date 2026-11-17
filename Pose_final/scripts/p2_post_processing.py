import argparse
import numpy as np
import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from pose_data import load_pose

RAW_KEYPOINTS_DIR = ROOT / "data" / "raw_keypoints"
OUT_DIR = ROOT / "data" / "processed"

def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    return load_pose(npz_path)[0]


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    left_foot = 31
    right_foot = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, left_foot, 1], seq[:, right_foot, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path: str | Path, frame_ids=None, visibility=None):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    t_pp, n_landmarks, _ = motion.shape

    rows = []

    for t in range(t_pp):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t if frame_ids is None else frame_ids[t],
                landmark,
                float(x),
                float(y),
                float(z),
                1.0 if visibility is None else visibility[t, landmark]
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    output_file = Path(output_path).resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_file}")
    print(f"Frames: {t_pp}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    parser = argparse.ArgumentParser(description="Correct pose ground height and export NPY/CSV")
    parser.add_argument("--input-dir", type=Path, default=RAW_KEYPOINTS_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--vis", action="store_true", help="Preview the last processed sequence")
    args = parser.parse_args()
    if not args.input_dir.is_dir():
        raise FileNotFoundError(f"Raw keypoint directory not found: {args.input_dir}")
    paths = sorted(args.input_dir.rglob("*.npz"))
    print(f"Found {len(paths)} raw keypoint files")
    if not paths:
        raise ValueError(f"No pose NPZ files found: {args.input_dir}")

    preview = None
    for path in paths:
        base = path.stem
        output_dir = args.output_dir / path.relative_to(args.input_dir).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq, frame_ids, visibility, fps = load_pose(path)
        raw_out_path = output_dir / f"{base}_raw.npy"
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = output_dir / f"{base}_target.npy"
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        output_path = output_dir / f"{base}_target.csv"
        export_unity_csv(target_seq, output_path, frame_ids, visibility)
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
