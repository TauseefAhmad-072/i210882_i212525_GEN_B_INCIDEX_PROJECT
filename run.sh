#!/usr/bin/env bash
cd "$(dirname "$0")"; . .venv/bin/activate
cd apps/api && exec uvicorn app.main:app --host 127.0.0.1 --port 8000 "$@"
