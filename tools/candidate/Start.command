#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
    printf '%s\n' "Install uv from https://docs.astral.sh/uv/ or open Racing.html to play offline."
    exit 1
fi
exec uv run --locked --no-dev --python 3.12 python -m playagents studio --runs runs --port 0 --open
