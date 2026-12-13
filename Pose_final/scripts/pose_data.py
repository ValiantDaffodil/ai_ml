"""Shared pose validation and windowing for training and inference."""
import numpy as np

SEQ_LENGTH = 30
STRIDE = 15
LANDMARK_COUNT = 33
FEATURE_COUNT = LANDMARK_COUNT * 3
HEIGHT_CORRECTION = "foot_ground_v1"


def validate_labels(labels):
    """Require nonempty class names and unique, contiguous integer class IDs."""
    if (not isinstance(labels, dict) or len(labels) < 2
            or any(not isinstance(name, str) or not name.strip() for name in labels)
            or any(type(value) is not int for value in labels.values())
            or sorted(labels.values()) != list(range(len(labels)))):
        raise ValueError("Need at least two named classes with contiguous integer label IDs")


def validate_metadata(metadata, supported_lengths=(SEQ_LENGTH,)):
    """Accept legacy missing metadata; reject incompatible declared preprocessing."""
    if not isinstance(metadata, dict):
        raise ValueError("Pose metadata must be an object")
    length = metadata.get("seq_length", SEQ_LENGTH)
    if type(length) is not int or length not in supported_lengths:
        raise ValueError(f"Unsupported seq_length: {length!r}")
    for key, expected in (("stride", STRIDE),
                          ("height_correction", HEIGHT_CORRECTION)):
        if key in metadata and metadata[key] != expected:
            raise ValueError(f"Unsupported {key}: {metadata[key]!r}; expected {expected!r}")
    for key in ("fps", "smoothing_sigma_ms"):
        if key in metadata:
            value = metadata[key]
            if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"Metadata {key} must be finite and positive")


def validate_motion(motion, frame_ids=None):
    """Normalize poses and ensure that frame IDs form a valid source timeline."""
    motion = np.asarray(motion, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1:] != (LANDMARK_COUNT, 3) or not np.isfinite(motion).all():
        raise ValueError(f"Invalid motion: {motion.shape}")
    ids = np.arange(len(motion)) if frame_ids is None else np.asarray(frame_ids)
    if (ids.shape != (len(motion),) or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any() or (ids[1:] <= ids[:-1]).any()):
        raise ValueError("Frame IDs must be nonnegative integers matching motion and increasing strictly")
    return motion, ids


def pose_rows(motion, frame_ids=None, visibility=None):
    """Flatten poses into the shared frame, landmark, x, y, z, visibility format."""
    motion, ids = validate_motion(motion, frame_ids)
    visible = np.ones(motion.shape[:2]) if visibility is None else np.asarray(visibility)
    if (visible.shape != motion.shape[:2] or not np.isfinite(visible).all()
            or ((visible < 0) | (visible > 1)).any()):
        raise ValueError("Visibility must match pose frames/landmarks and be within [0, 1]")
    return np.column_stack((
        np.repeat(ids, LANDMARK_COUNT),
        np.tile(np.arange(LANDMARK_COUNT), len(motion)),
        motion.reshape(-1, 3), visible.ravel(),
    ))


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
    if (data[:, 0] >= 2 ** 63).any():
        raise ValueError(f"Frame IDs exceed the supported integer range: {npz_path}")
    if ((data[:, 5] < 0) | (data[:, 5] > 1)).any():
        raise ValueError(f"Visibility must be within [0, 1]: {npz_path}")
    if (np.abs(data[:, 2:5]) > np.finfo(np.float32).max).any():
        raise ValueError(f"Coordinates exceed the supported float32 range: {npz_path}")
    data = data[np.lexsort((data[:, 1], data[:, 0]))]
    ids, counts = np.unique(data[:, 0], return_counts=True)
    if not (counts == 33).all():
        raise ValueError(f"Each frame must have 33 landmarks: {npz_path}")
    grouped = data.reshape(-1, 33, 6)
    if not (grouped[:, :, 1] == np.arange(33)).all():
        raise ValueError(f"Duplicate or missing landmark IDs: {npz_path}")
    return grouped[:, :, 2:5].astype(np.float32), ids.astype(np.int64), grouped[:, :, 5].astype(np.float32), fps


def create_height_corrected_target(raw_seq):
    """Set the lower foot to y=0 in each frame and clamp negative heights."""
    seq, _ = validate_motion(raw_seq)
    seq = seq.copy()
    ground = np.minimum(seq[:, 31, 1], seq[:, 32, 1])
    seq[:, :, 1] = np.maximum(seq[:, :, 1] - ground[:, None], 0)
    if not np.isfinite(seq).all():
        raise ValueError("Height correction produced non-finite coordinates")
    return seq


def create_sequences(motion, frame_ids=None, fps=30.0, target_fps=30.0, seq_length=SEQ_LENGTH):
    motion, ids = validate_motion(motion, frame_ids)
    if type(seq_length) is not int or seq_length < 1:
        raise ValueError("Window length must be a positive integer")
    boundaries = np.r_[0, np.flatnonzero(np.diff(ids) != 1) + 1, len(motion)]
    clips = []
    for begin, end in zip(boundaries[:-1], boundaries[1:]):
        segment = motion[begin:end]
        if len(segment) and not np.isclose(fps, target_fps, rtol=0, atol=1e-6):
            count = int(np.floor((len(segment) - 1) * target_fps / fps)) + 1
            positions = np.minimum(np.arange(count) * fps / target_fps, len(segment) - 1)
            left = positions.astype(np.int64)
            alpha = (positions - left)[:, None, None]
            segment = segment[left] * (1 - alpha) + segment[np.minimum(left + 1, len(segment) - 1)] * alpha
        for start in range(0, len(segment) - seq_length + 1, STRIDE):
            clips.append(segment[start:start + seq_length].reshape(seq_length, FEATURE_COUNT))
    return np.asarray(clips, dtype=np.float32).reshape(-1, seq_length, FEATURE_COUNT)
