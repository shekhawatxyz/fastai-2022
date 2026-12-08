#!/usr/bin/env bash
set -u

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
out="$repo_root/videos"
mkdir -p -- "$out" || exit 1

# Course lessons in the order listed at https://solve.it.com/tutorials#lessons.
lesson_ids=(
    7T83srD0Mu4
    uSkO1BDfcNM
    ZUu302-sNSY
    MBemRQkxcjs
    WrcLvdddQr8
    Ap4DmaB0gLY
    tgZ7QgvcEfg
    XR-u3HRPhBo
    D5LzneYh3DU
    hKysglwdjZU
    BitHasvJ1xc
)

first=${1:-1}
last=${2:-${#lesson_ids[@]}}
if [[ ! $first =~ ^[1-9][0-9]?$ || ! $last =~ ^[1-9][0-9]?$ ]] ||
    (($# > 2 || first > last || last > ${#lesson_ids[@]})); then
    echo "Usage: $0 [first-lesson [last-lesson]]" >&2
    exit 2
fi

# Prevent overlapping runs from sharing partial files or subtitle mux outputs.
exec 9<"$out" || exit 1
flock 9 || exit 1

status=0
for ((index = first - 1; index < last; index++)); do
    printf -v lesson '%02d' "$((index + 1))"
    yt-dlp --no-playlist --continue --newline --progress-delta 20 \
        --concurrent-fragments 12 --retries 10 --fragment-retries 10 \
        --abort-on-unavailable-fragments \
        -P "$out" -o "Solveit $lesson - %(title)s [%(id)s].%(ext)s" \
        -f 'bv*[height<=1080]+ba/b[height<=1080]' \
        --merge-output-format mkv --remux-video mkv \
        --write-subs --write-auto-subs --sub-langs 'en,en-orig' \
        --sub-format 'vtt/best' --embed-subs -- \
        "https://www.youtube.com/watch?v=${lesson_ids[index]}" || status=1
done

exit "$status"
