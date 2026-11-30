"""Build reproducible train/validation splits from eligible, separate videos."""
from pathlib import Path
import json
from pose_data import HEIGHT_CORRECTION, SEQ_LENGTH, STRIDE, load_pose, create_sequences
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"

VAL_RATIO = 0.2
SEED = 42


def split_video_paths(paths, rng):
    """Split by video to keep overlapping windows out of the other split."""
    if not 0 < VAL_RATIO < 1:
        raise ValueError("VAL_RATIO must be between 0 and 1")
    paths = list(paths)
    rng.shuffle(paths)

    if len(paths) < 2:
        raise ValueError(
            "Each class needs at least two videos "
            "for train/validation splitting."
        )

    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)

    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)

    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Processed pose directory not found: {INPUT_DIR}. Run p2 first.")

    class_dirs = sorted(
        p for p in INPUT_DIR.iterdir() if p.is_dir()
    )

    if not class_dirs:
        raise RuntimeError(f"No class folders found: {INPUT_DIR}")

    labels = {
        class_dir.name: i
        for i, class_dir in enumerate(class_dirs)
    }

    x_train, y_train = [], []
    x_val, y_val = [], []

    dataset_fps = None
    if len(class_dirs) < 2:
        raise ValueError("Action classification needs at least two class folders")
    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(class_dir.glob("*_target.npz"))
        if not paths:
            raise ValueError(f"No *_target.npz files in {class_dir}. Run p2 first.")

        # Filter before splitting: short/gapped videos must not occupy a split's
        # only slot when there are enough usable videos in the same class.
        sequences_by_path = {}
        for path in paths:
            motion, frame_ids, _, fps = load_pose(path)
            if dataset_fps is None:
                dataset_fps = fps
            elif not np.isclose(fps, dataset_fps, atol=0.1, rtol=0):
                raise ValueError(f"Mixed FPS: {path} has {fps}, expected {dataset_fps}. Resample source videos first.")
            sequences = create_sequences(motion, frame_ids)
            if len(sequences):
                sequences_by_path[path] = sequences
            else:
                print(f"  Skipped (no continuous {SEQ_LENGTH}-frame sequence): {path}")
        if len(sequences_by_path) < 2:
            raise ValueError(f"{class_dir.name}: need at least two videos with continuous {SEQ_LENGTH}-frame sequences")
        train_paths, val_paths = split_video_paths(sequences_by_path, rng)

        print(f"\nClass: {class_dir.name}")
        print(f"  Train videos: {len(train_paths)}")
        print(f"  Val videos:   {len(val_paths)}")

        for split, selected_paths in [
            ("train", train_paths),
            ("val", val_paths),
        ]:
            for path in selected_paths:
                sequences = sequences_by_path[path]
                if split == "train":
                    x_train.append(sequences)
                    y_train.extend([label] * len(sequences))
                else:
                    x_val.append(sequences)
                    y_val.extend([label] * len(sequences))

    if not x_train or not x_val:
        raise RuntimeError(
            "No valid training or validation sequences were created."
        )

    if set(y_train) != set(labels.values()) or set(y_val) != set(labels.values()):
        raise ValueError("Every class needs a continuous 30-frame sequence in both splits")

    x_train = np.concatenate(x_train)
    x_val = np.concatenate(x_val)
    y_train = np.asarray(y_train, dtype=np.int64)
    y_val = np.asarray(y_val, dtype=np.int64)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / "x_train.npy", x_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "x_val.npy", x_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)

    with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as f:
        json.dump({
            "fps": dataset_fps,
            "seq_length": SEQ_LENGTH,
            "stride": STRIDE,
            "height_correction": HEIGHT_CORRECTION,
        }, f)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("x_train:", x_train.shape)
    print("y_train:", y_train.shape)
    print("x_val:  ", x_val.shape)
    print("y_val:  ", y_val.shape)
    print("Labels: ", labels)


if __name__ == "__main__":
    build_dataset()
