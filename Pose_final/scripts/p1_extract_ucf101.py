"""Extract all four UCF101 classes, reusing completed pose archives."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from p1_create_raw_keypoints import ensure_model, extract_3d_keypoints, MODEL_PATH
from ucf101 import RAW, VIDEOS, video_splits


def extract(path: Path):
    source = VIDEOS / path
    output = RAW / path.with_suffix(".npz")
    marker = output.with_suffix(".no_pose")
    try:
        extract_3d_keypoints(source, output.parent, path.stem)
        marker.unlink(missing_ok=True)
    except ValueError as error:
        if not str(error).startswith("No pose detected:"):
            raise
        output.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(error), encoding="utf-8")
        print(error, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    ensure_model(MODEL_PATH)
    paths = video_splits()
    pending = []
    for path in paths:
        output = RAW / path.with_suffix(".npz")
        modified = (VIDEOS / path).stat().st_mtime_ns
        if not any(p.is_file() and p.stat().st_mtime_ns >= modified
                   for p in (output, output.with_suffix(".no_pose"))):
            pending.append(path)
    # Release native detector resources periodically during long extraction runs.
    chunk_size = max(1, args.workers * 4)
    for start in range(0, len(pending), chunk_size):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(extract, pending[start:start + chunk_size]))
