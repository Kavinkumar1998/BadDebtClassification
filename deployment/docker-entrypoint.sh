#!/bin/sh
set -eu

mkdir -p /app/private
chown -R app:app /app/private
exec gosu app uvicorn app:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --no-access-log
