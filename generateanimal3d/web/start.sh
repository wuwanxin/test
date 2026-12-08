#!/bin/sh
set -eu
root=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
python=${GANIMAL_WEB_PYTHON:-/opt/conda/bin/python3.11}
export PYTHONPATH="$root/src:$root/web${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
cd "$root"
exec "$python" -m uvicorn serve:app --host "${GANIMAL_WEB_HOST:-0.0.0.0}" --port "${GANIMAL_WEB_PORT:-18080}" --workers 1
