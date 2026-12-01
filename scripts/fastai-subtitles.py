"""Generate and verify English WebVTT captions for local fast.ai lectures."""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

FOLDER = Path.home() / "Videos" / "fast.ai_course"
BONUS = "Bonus - Lesson 9A"
TIMECODE = r"(\d{2,}:[0-5]\d:[0-5]\d\.\d{3})"
CUE = re.compile(rf"{TIMECODE} --> {TIMECODE}(?:[ \t]+[^\n]+)?")


def timestamp(seconds):
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{millis // 1000:02}.{millis % 1000:03}"


def seconds(timecode):
    hours, minutes, tail = timecode.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(tail)


def duration(video):
    result = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(video),
    ], text=True)
    value = float(result)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid video duration: {result.strip()}")
    return value


def verify(path, length):
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    blocks = re.split(r"\n[ \t]*\n", content.strip())
    if not re.fullmatch(r"WEBVTT(?:[ \t][^\n]*)?(?:\n[^\n]+)*", blocks[0]):
        raise ValueError("Missing WEBVTT header")
    count = 0
    first = None
    previous = -1
    last = 0
    for block in blocks[1:]:
        lines = block.splitlines()
        if not lines or re.match(r"^(?:NOTE(?:\s|$)|STYLE$|REGION$)", lines[0]):
            continue
        if "-->" not in lines[0]:
            lines = lines[1:]
        match = CUE.fullmatch(lines[0]) if lines else None
        if not match or not any(line.strip() for line in lines[1:]):
            raise ValueError("Invalid or empty cue")
        start, end = map(seconds, match.groups())
        if start < previous or end <= start or end > length + 1:
            raise ValueError("Invalid cue timing")
        if first is None:
            first = start
        previous = start
        last = max(last, end)
        count += 1
    if first is None or first > min(300, length * 0.1) or last < length * 0.9:
        raise ValueError("Cues do not span the lecture")
    return f"{count} cues, {timestamp(first)} to {timestamp(last)} of {timestamp(length)}"


def transcribe(model, video, target, length):
    import numpy as np

    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-i", str(video),
        "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
    ])
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    del pcm
    audio /= 32768
    segments, _ = model.transcribe(audio, language="en", beam_size=1, vad_filter=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as staging:
        draft = Path(staging) / target.name
        milestone = -1
        with draft.open("w", encoding="utf-8") as output:
            output.write("WEBVTT\n\n")
            for segment in segments:
                start = timestamp(segment.start)
                end = timestamp(min(segment.end, length))
                caption = " ".join(segment.text.split())
                if caption and start < end:
                    output.write(f"{start} --> {end}\n{caption}\n\n")
                percent = min(100, int(100 * segment.end / length))
                if percent // 10 > milestone:
                    print(f"  Lecture transcription {percent}%", flush=True)
                    milestone = percent // 10
        summary = verify(draft, length)
        os.replace(draft, target)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="process bonus lesson 9A only")
    mode.add_argument("--verify-only", action="store_true", help="verify existing captions")
    args = parser.parse_args()
    videos = sorted(p for p in FOLDER.iterdir()
                    if p.is_file() and p.suffix.lower() in {".mkv", ".webm", ".mp4"})
    lessons = []
    for video in videos:
        match = re.search(r"\bLesson (\d+[AB]?)\b", video.name)
        lessons.append(match[1] if match else video.name)
    expected = {str(n) for n in range(1, 26)} | {"9A", "9B"}
    if len(videos) != len(expected) or set(lessons) != expected:
        parser.error(f"Expected lessons 1–25 and bonuses 9A/9B, found {lessons}")
    if args.pilot:
        videos = [video for video in videos if video.name.startswith(BONUS)]

    model = None
    verified = 0
    total = len(videos)
    for index, video in enumerate(videos, 1):
        target = video.with_suffix(".en.vtt")
        print(f"[{index}/{total}] {video.name}", flush=True)
        try:
            length = duration(video)
            try:
                summary = verify(target, length)
                outcome = "Verified existing"
            except (OSError, ValueError) as error:
                if args.verify_only:
                    raise
                if target.exists():
                    print(f"  Rebuilding invalid caption: {error}", flush=True)
                if model is None:
                    from faster_whisper import WhisperModel

                    model = WhisperModel("base.en", device="cpu", compute_type="int8",
                                         local_files_only=True, cpu_threads=4)
                summary = transcribe(model, video, target, length)
                outcome = "Generated and verified"
        except Exception as error:
            print(f"  FAILED: {type(error).__name__}: {error}", flush=True)
        else:
            verified += 1
            print(f"  {outcome}: {summary}", flush=True)
        print(f"  Queue processed {index}/{total} ({index / total:.0%}); "
              f"verified {verified}/{total} ({verified / total:.0%})", flush=True)
    print(f"Finished: {verified}/{total} verified ({verified / total:.0%})", flush=True)
    return 0 if verified == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
