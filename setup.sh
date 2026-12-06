#!/usr/bin/env bash
# Usage: ./setup.sh [--ml]   (--ml also installs CUDA PyTorch + fine-tuning dependencies)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
. .venv/bin/activate
pip install -U pip
pip install -r apps/api/requirements.txt
if [ "$1" = "--ml" ]; then
  pip install torch --index-url https://download.pytorch.org/whl/cu124
  pip install -r ml/requirements-ml.txt
fi
[ -f .env ] || cp .env.example .env
if command -v ollama >/dev/null; then ollama pull qwen2.5:3b-instruct; else echo "Install Ollama (https://ollama.com), then: ollama pull qwen2.5:3b-instruct"; fi
echo "Setup done. Start with ./run.sh"
