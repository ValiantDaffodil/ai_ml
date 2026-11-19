"""Shared pose validation and windowing for training and inference."""
import numpy as np

SEQ_LENGTH = 30
STRIDE = 15
HEIGHT_CORRECTION = "foot_ground_v1"


def load_pose(npz_path):
    with np.load(npz_path, allow_pickle=False) as archive:
        data = np.asarray(archive["data"], dtype=np.float64)
        fps = float(archive["fps"]) if "fps" in archive else 30.0
    if data.ndim != 2 or data.shape[1] != 6 or not len(data):
        raise ValueError(f"Expected nonempty (rows, 6) data: {npz_path}")
    if not np.isfinite(data).all() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Non-finite data or invalid FPS: {npz_path}")
    if (data[:, :2] < 0).any() or not np.equal(data[:, :2], np.floor(data[:, :2])).all():
        raise ValueError(f"Invalid frame/landmark IDs: {npz_path}")
    data = data[np.lexsort((data[:, 1], data[:, 0]))]
    ids, counts = np.unique(data[:, 0], return_counts=True)
    if not (counts == 33).all():
        raise ValueError(f"Each frame must have 33 landmarks: {npz_path}")
    grouped = data.reshape(-1, 33, 6)
    if not (grouped[:, :, 1] == np.arange(33)).all():
        raise ValueError(f"Duplicate or missing landmark IDs: {npz_path}")
    return grouped[:, :, 2:5].astype(np.float32), ids.astype(np.int64), grouped[:, :, 5].astype(np.float32), fps


def load_raw_keypoints(npz_path):
    return load_pose(npz_path)[0]


def create_height_corrected_target(raw_seq):
    """Set the lower foot to y=0 in each frame and clamp negative heights."""
    seq = raw_seq.copy()
    ground = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] = np.maximum(seq[:, :, 1] - ground[:, None], 0)
    return seq


def create_sequences(motion, frame_ids=None):
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1:] != (33, 3) or not np.isfinite(motion).all():
        raise ValueError(f"Invalid motion: {motion.shape}")
    ids = np.arange(len(motion)) if frame_ids is None else np.asarray(frame_ids)
    if ids.shape != (len(motion),) or (np.diff(ids) <= 0).any():
        raise ValueError("Frame IDs must match motion and increase strictly")
    boundaries = np.r_[0, np.flatnonzero(np.diff(ids) != 1) + 1, len(motion)]
    clips = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        for start in range(begin, end - SEQ_LENGTH + 1, STRIDE):
            clips.append(motion[start:start + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
    return np.asarray(clips, dtype=np.float32).reshape(-1, SEQ_LENGTH, 99)
