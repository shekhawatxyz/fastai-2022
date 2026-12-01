#!/usr/bin/env bash
set -u
export PYTHONPATH=/tmp/fastai-ytdlp
out=/home/parakram/Videos/fast.ai_course
queue=/home/parakram/Videos/fastai_course_urls.txt
common=(--cookies-from-browser brave --ignore-errors --retries 10 --fragment-retries 10 --continue --newline --progress --no-update --sleep-requests 2 -P "$out" -o '%(playlist_index)02d - %(title)s [%(id)s].%(ext)s')
python3 -m yt_dlp "${common[@]}" --download-archive "$out/downloaded.txt" --no-overwrites -f 'bestvideo[height<=1080]+bestaudio/best[height<=1080]' --batch-file "$queue"
python3 -m yt_dlp "${common[@]}" --skip-download --write-subs --write-auto-subs --sub-langs 'en-orig,en' --sub-format 'vtt/best' --sleep-interval 5 --max-sleep-interval 10 --batch-file "$queue" 'https://www.youtube.com/watch?v=0_BBRNYInx8' 'https://www.youtube.com/watch?v=mYpjmM7O-30'
