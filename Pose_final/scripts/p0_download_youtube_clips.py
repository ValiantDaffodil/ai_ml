"""Download selected YouTube time ranges for p1 from the IDE Run console."""

from importlib.util import find_spec
from pathlib import Path
import re
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit


RAW_VIDEO_DIR = Path(__file__).resolve().parents[1] / "data" / "raw_videos"


def youtube_video_id(url: str) -> str:
    parsed = urlsplit(url)
    path = parsed.path.strip("/").split("/")
    video_id = ""
    if parsed.scheme in {"http", "https"}:
        if parsed.hostname == "youtu.be" and len(path) == 1:
            video_id = path[0]
        elif parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
            if path == ["watch"]:
                video_id = parse_qs(parsed.query).get("v", [""])[0]
            elif len(path) == 2 and path[0] in {"shorts", "live", "embed"}:
                video_id = path[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError("Enter a link to a single YouTube video.")
    return video_id


def parse_time(value: str) -> int:
    """Convert seconds, M:SS or H:MM:SS to integer milliseconds."""
    parts = value.strip().split(":")
    if len(parts) > 3 or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,3})?", parts[-1]):
        raise ValueError("Use seconds, M:SS or H:MM:SS with up to 3 decimal places.")
    if any(not re.fullmatch(r"[0-9]+", part) for part in parts[:-1]):
        raise ValueError("Minutes and hours must be whole numbers.")

    seconds, _, fraction = parts[-1].partition(".")
    fields = [int(part) for part in (*parts[:-1], seconds)]
    if any(field >= 60 for field in fields[1:]):
        raise ValueError("Fields after a colon must be below 60.")
    total_seconds = 0
    for field in fields:
        total_seconds = total_seconds * 60 + field
    return total_seconds * 1000 + int(fraction.ljust(3, "0"))


def download_clip(video_id: str, start: int, end: int, ffmpeg: str) -> Path:
    if end <= start:
        raise ValueError("End time must be later than start time.")

    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    destination = RAW_VIDEO_DIR / f"yt_{video_id}_{start}-{end}ms.mp4"
    if destination.is_file():
        print("This clip is already saved.")
        return destination

    # Keep incomplete downloads out of p1's input folder.
    with TemporaryDirectory(prefix="clip-", dir=RAW_VIDEO_DIR) as temporary:
        clip = Path(temporary) / "clip.mp4"
        command = [
            sys.executable, "-m", "yt_dlp",
            "--ignore-config", "--no-playlist", "--newline",
            "--ffmpeg-location", ffmpeg,
            "--download-sections", f"*{start // 1000}.{start % 1000:03d}-{end // 1000}.{end % 1000:03d}",
            "--force-keyframes-at-cuts",
            "--format", "bv[ext=mp4][vcodec^=avc1]/b[ext=mp4][vcodec^=avc1]",
            "--output", str(clip).replace("%", "%%"),
        ]
        if which("node"):
            command.extend(["--js-runtimes", "node"])
        command.extend(["--", f"https://www.youtube.com/watch?v={video_id}"])
        subprocess.run(command, check=True, stdin=subprocess.DEVNULL)
        if not clip.is_file() or clip.stat().st_size == 0:
            raise OSError("No MP4 clip was produced.")
        try:
            destination.hardlink_to(clip)
        except FileExistsError:
            print("This clip is already saved.")
    return destination


def main() -> int:
    if find_spec("yt_dlp") is None:
        print("Install yt-dlp with its default extras in the PyCharm interpreter.")
        return 1

    ffmpeg = which("ffmpeg") or which("ffmpeg", path=str(Path(sys.prefix) / "Library" / "bin"))
    if ffmpeg is None:
        print("Install FFmpeg and make ffmpeg and ffprobe available to PyCharm.")
        return 1

    print(f"Clips will be saved to {RAW_VIDEO_DIR}")
    try:
        while True:
            url = input("\nYouTube URL (Enter to quit): ").strip()
            if not url:
                break
            try:
                video_id = youtube_video_id(url)
                start = parse_time(input("Start (e.g. 1:15.500): "))
                end = parse_time(input("End (e.g. 1:45): "))
                saved = download_clip(video_id, start, end, ffmpeg)
            except (ValueError, OSError, subprocess.CalledProcessError) as error:
                print(f"Could not save clip: {error}")
                continue
            print(f"Saved {saved}")
            print(f'Use in p1 with --video "{saved}" --label CLASS_NAME')
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
