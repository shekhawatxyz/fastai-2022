#!/usr/bin/env bash
set -eu
export PYTHONPATH="/tmp/fastai-captions${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="${HF_HOME:-/tmp/fastai-caption-models}"
exec python3 -u "$(dirname "$0")/fastai-subtitles.py" "$@"
