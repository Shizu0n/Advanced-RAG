#!/usr/bin/env bash
# Bootstrap Advanced-RAG in a Claude Code cloud session (no GPU, no API keys).
# Idempotent: safe to run on every session start.
set -euo pipefail

cd "$(dirname "$0")/.."

# Python version comes from .python-version (3.11); uv fetches it if missing.
[ -x .venv/bin/python ] || uv venv --quiet .venv
# CPU-only torch: the default PyPI wheel pulls several GB of CUDA libraries.
uv pip install --quiet --python .venv/bin/python --torch-backend cpu -r requirements.txt

# Offline .env: no provider keys, every network/cloud gate closed. Never overwrite an existing .env.
if [ ! -f .env ]; then
  sed -E \
    -e 's/^(ALLOW_CLOUD_CHAT|USE_CLOUD_FREE_TIER_RAGAS|ALLOW_CLOUD_FREE_TIER|ALLOW_HF_FETCH|ALLOW_GITHUB_FETCH|ALLOW_DOCS_DOWNLOAD|ALLOW_MODEL_DOWNLOADS|MAX_CLOUD_CALLS|MAX_REAL_RAGAS_ROWS)=.*/\1=0/' \
    -e 's/^# MAX_CLOUD_CHAT_CALLS=.*/MAX_CLOUD_CHAT_CALLS=0/' \
    .env.example > .env
  # Blocks the implicit Hugging Face download of the embedding model during index builds.
  printf '\n# Cloud session: no Hugging Face Hub calls.\nHF_HUB_OFFLINE=1\n' >> .env
fi

echo "cloud-setup: ok ($(.venv/bin/python --version))"
