#!/usr/bin/env bash
set -u
out=/home/parakram/Videos/fast.ai_course
queue=/home/parakram/Videos/fastai_course_urls.txt
common=(--ignore-errors --retries 10 --fragment-retries 10 --continue --newline --progress --no-update -P "$out" -o '%(playlist_index)02d - %(title)s [%(id)s].%(ext)s')
yt-dlp "${common[@]}" --skip-download --write-subs --write-auto-subs --sub-langs 'en.*,en' --sub-format 'vtt/best' --batch-file "$queue"
yt-dlp "${common[@]}" --download-archive "$out/downloaded.txt" --no-overwrites -f 'bestvideo[height<=1080]+bestaudio/best[height<=1080]' --batch-file "$queue"
