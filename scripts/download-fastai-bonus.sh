#!/usr/bin/env bash
set -u
out=/home/parakram/Videos/fast.ai_course
yt-dlp --ignore-errors --retries 10 --fragment-retries 10 --continue --newline --progress --no-update --no-overwrites --download-archive "$out/downloaded.txt" --write-subs --write-auto-subs --sub-langs 'en.*,en' --sub-format 'vtt/best' -f 'bestvideo[height<=1080]+bestaudio/best[height<=1080]' -P "$out" -o 'Bonus - %(title)s [%(id)s].%(ext)s' 'https://www.youtube.com/watch?v=0_BBRNYInx8' 'https://www.youtube.com/watch?v=mYpjmM7O-30'
