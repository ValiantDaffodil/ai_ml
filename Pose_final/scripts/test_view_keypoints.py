"""Select a pose NPZ in the IDE Run console and play it in a viser browser tab."""

from pathlib import Path
import time
import webbrowser
from zipfile import BadZipFile

import numpy as np
import viser

from pose_data import load_pose


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
POSE_DIRS = ("raw_keypoints", "test_keypoints", "processed", "processed_smoothed")

# MediaPipe Pose's landmark connections, using the IDs stored in the NPZ.
POSE_CONNECTIONS = np.array([
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
])


def choose_pose_file() -> Path | None:
    paths = [
        path
        for directory in POSE_DIRS
        for path in sorted((DATA_DIR / directory).rglob("*.npz"))
        if path.is_file()
    ]
    if not paths:
        print(f"No pose NPZ files found under {DATA_DIR}")
        return None

    print("Pose NPZ files")
    for index, path in enumerate(paths, start=1):
        print(f"  {index}. {path.relative_to(DATA_DIR)}")

    while True:
        choice = input("File number (0 to quit): ").strip()
        try:
            index = int(choice)
        except ValueError:
            index = -1
        if index == 0:
            return None
        if 1 <= index <= len(paths):
            return paths[index - 1]
        print(f"Enter a number from 0 to {len(paths)}.")


def play_pose(server: viser.ViserServer, path: Path, motion, frame_ids, fps, total_frames):
    server.scene.set_up_direction("+y")
    center = np.median(motion.reshape(-1, 3), axis=0)
    server.initial_camera.look_at = center
    server.initial_camera.position = center + np.array([1.7, 0.8, -2.8])
    server.scene.add_grid("/y_zero", width=4.0, height=4.0, plane="xz", cell_size=0.25)

    joints = server.scene.add_point_cloud(
        "/pose/joints", motion[0], (72, 180, 255), point_size=0.018, point_shape="circle",
        precision="float32", visible=False,
    )
    bones = server.scene.add_line_segments(
        "/pose/bones", motion[0, POSE_CONNECTIONS], (255, 192, 72),
        thickness=3.0, thickness_units="screen", visible=False,
    )
    server.gui.add_text("File", initial_value=path.name, disabled=True)
    server.gui.add_text("FPS", initial_value=f"{fps:.3f}", disabled=True)
    playing = server.gui.add_checkbox("Play", initial_value=total_frames > 1)
    position = server.gui.add_slider(
        "Source frame", min=0, max=max(1, total_frames - 1), step=1,
        initial_value=0, disabled=True,
    )
    status = server.gui.add_text("Pose", initial_value="", disabled=True)

    url = f"http://127.0.0.1:{server.get_port()}"
    print(f"Viewer: {url}", flush=True)
    webbrowser.open(url)

    previous_frame = -1
    was_playing = False
    start_time = time.monotonic()
    start_frame = 0
    while True:
        now = time.monotonic()
        is_playing = playing.value and total_frames > 1
        frame = min(position.value, total_frames - 1)
        if is_playing != was_playing:
            position.disabled = is_playing
            start_time = now
            start_frame = frame
            was_playing = is_playing
        if is_playing:
            frame = (start_frame + int((now - start_time) * fps)) % total_frames
        if frame != previous_frame:
            index = int(np.searchsorted(frame_ids, frame))
            detected = index < len(frame_ids) and frame_ids[index] == frame
            with server.atomic():
                if is_playing:
                    position.value = frame
                if detected:
                    joints.points = motion[index]
                    bones.points = motion[index, POSE_CONNECTIONS]
                joints.visible = bones.visible = bool(detected)
                status.value = "Detected" if detected else "No detection"
            previous_frame = frame
        time.sleep(min(0.02, 0.5 / fps))


def view_pose(path: Path):
    try:
        motion, frame_ids, _, fps = load_pose(path)
        total_frames = int(frame_ids[-1]) + 1
        with np.load(path, allow_pickle=False) as archive:
            if "total_frames" in archive:
                source_frames = archive["total_frames"].item()
                if type(source_frames) is not int or source_frames < total_frames:
                    raise ValueError("Invalid total_frames for the saved frame IDs")
                total_frames = source_frames
    except (BadZipFile, OSError, KeyError, ValueError, TypeError) as error:
        print(f"Could not load {path.name}: {error}")
        return

    server = viser.ViserServer(host="127.0.0.1")
    try:
        play_pose(server, path, motion, frame_ids, fps, total_frames)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def main():
    try:
        path = choose_pose_file()
    except (EOFError, KeyboardInterrupt):
        return
    if path is None:
        return
    view_pose(path)


if __name__ == "__main__":
    main()
