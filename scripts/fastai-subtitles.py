"""Save existing English YouTube captions alongside the fast.ai videos."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
import tempfile

VIDEO_ID = re.compile(r"\[([A-Za-z0-9_-]{11})\]\.(?:webm|mkv|mp4)$")
CUE = re.compile(r"(?m)^\s*(?:\d+:)?\d\d:\d\d\.\d{3}\s+-->\s+")


def valid_caption(path):
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return False
    return text.startswith("WEBVTT") and len(CUE.findall(text)) > 10


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder", type=Path, default=Path.home() / "Videos/fast.ai_course")
    cli.add_argument("--browser", default="brave", help="yt-dlp cookie source; use an empty value for anonymous access")
    cli.add_argument("--pilot", action="store_true", help="process only Lesson 09A")
    cli.add_argument("--verify-only", action="store_true", help="check local captions without contacting YouTube")
    args = cli.parse_args()
    folder = args.folder.expanduser().resolve()

    lessons = {}
    with (folder / "Video rename map.tsv").open(encoding="utf-8", newline="") as manifest:
        for row in csv.DictReader(manifest, delimiter="\t"):
            match = VIDEO_ID.search(row["Original filename"])
            video = (folder / row["New relative path"]).resolve()
            if not match or match[1] in lessons or not video.is_relative_to(folder) or not video.is_file():
                cli.error(f"Invalid or duplicate lesson: {row['New relative path']}")
            lessons[match[1]] = video.with_suffix(".en.vtt")
    if len(lessons) != 27:
        cli.error(f"Expected 27 lessons, found {len(lessons)}.")
    if args.pilot:
        lessons = {key: path for key, path in lessons.items() if path.name.startswith("Lesson 09A ")}

    if not args.verify_only:
        with tempfile.TemporaryDirectory(dir=folder, prefix=".captions-") as directory:
            stage = Path(directory)
            batch = stage / "urls.txt"
            for language in ("en", "en-orig"):
                pending = {key: path for key, path in lessons.items() if not os.path.lexists(path)}
                if not pending:
                    break
                batch.write_text("".join(f"https://www.youtube.com/watch?v={key}\n" for key in pending))
                cmd = [
                    "yt-dlp", "--ignore-config", "--skip-download", "--no-playlist",
                    "--ignore-no-formats-error", "--ignore-errors", "--write-subs", "--write-auto-subs",
                    "--sub-langs", language, "--sub-format", "vtt", "--sleep-subtitles", "4",
                    "--socket-timeout", "15", "--retries", "0", "--batch-file", str(batch),
                    "-o", str(stage / "%(id)s.%(ext)s"),
                ]
                if args.browser:
                    cmd += ["--cookies-from-browser", args.browser]
                subprocess.run(cmd, check=False)
                for key, target in pending.items():
                    source = stage / f"{key}.{language}.vtt"
                    if valid_caption(source) and not os.path.lexists(target):
                        os.link(source, target)
                        print(f"Saved {target.name}", flush=True)

    missing = [path.name for path in lessons.values() if not valid_caption(path)]
    print(f"Verified {len(lessons) - len(missing)}/{len(lessons)} English WebVTT files.")
    for name in missing:
        print(f"Missing or invalid: {name}")
    return int(bool(missing))


if __name__ == "__main__":
    raise SystemExit(main())
