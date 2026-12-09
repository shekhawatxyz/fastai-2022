#!/usr/bin/env bash
set -eu
exec python3 -u "$(dirname -- "$0")/fastai-subtitles.py" "$@"
