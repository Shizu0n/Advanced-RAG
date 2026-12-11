# Advanced-RAG

## Cloud sessions

`scripts/cloud-setup.sh` runs at session start (SessionStart hook in `.claude/settings.json`, only when `CLAUDE_CODE_REMOTE=true`). It creates `.venv` (Python 3.11, CPU-only torch) and writes an offline `.env` (no keys, every cloud/fetch/download gate at 0, `HF_HUB_OFFLINE=1`). It never overwrites an existing `.env`.

```bash
bash scripts/cloud-setup.sh
.venv/bin/python -m unittest discover -s tests
.venv/bin/streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
curl -sf localhost:8501/_stcore/health
```

- Tests are fully mocked: no network, no models, about 25 s.
- Building an index needs the `BAAI/bge-small-en-v1.5` embedding model (about 130 MB from Hugging Face), which the offline `.env` blocks. Only when a task needs a real index: `HF_HUB_OFFLINE=0` for that one command.
- Never enable `ALLOW_CLOUD_CHAT`, `USE_CLOUD_FREE_TIER_RAGAS` or `ALLOW_CLOUD_FREE_TIER` here: they spend Gemini/Groq/GitHub Models quota.
