# KYC onboarding

Identity-document onboarding: applicants photograph documents in a phone web app,
local OCR and a local language model extract the fields, and staff review the
results in a dashboard. Developer notes are in `CLAUDE.md`.

## Docker Compose

Runs the API (with PP-OCR on CPU), the capture app, the reviewer dashboard and
Ollama with the structuring model.

### Start it

```
docker compose up -d                                         # Ollama on CPU
docker compose -f compose.yaml -f compose.gpu.yaml up -d     # Ollama on an NVIDIA GPU
```

The first start builds the API image and pulls the model (about 2.5 GB for
`qwen3:4b`), so it takes a while. Later starts take seconds. Then open:

- capture app: http://localhost:8765/capture/
- reviewer dashboard: http://localhost:8765/reviewer/

`docker compose ps` shows `healthy` once the API answers. `docker compose logs -f api`
follows the pipeline.

If Ollama is already installed natively with the model pulled, you can skip the
download by copying its models into the volume before the first start (Windows
path shown; on Linux and macOS it's `~/.ollama/models`):

```
docker compose up --no-start
docker run --rm --entrypoint sh -v kyc-onboarding_ollama-models:/root/.ollama -v "%USERPROFILE%/.ollama/models:/src:ro" ollama/ollama -c "mkdir -p /root/.ollama/models && cp -r /src/. /root/.ollama/models/"
```

The GPU file needs the NVIDIA driver plus Docker Desktop with WSL2 (Windows) or the
NVIDIA Container Toolkit (Linux). If Ollama also runs natively on the same machine,
quit it first: a small GPU can't hold the model twice.

### Settings

Compose reads these from the shell or from `.env` next to `compose.yaml` (never
committed):

| Variable | Default | |
|---|---|---|
| `STRUCTURING_MODEL` | `qwen3:4b` | Ollama model used for extraction |
| `SESSION_SECRET` | none | At least 32 characters. Without it the dashboard login is off (503) |
| `OLLAMA_CONTEXT_LENGTH` | `8192` | Must fit the prompt, schema and document |
| `API_PORT` | `8765` | Host port, bound to 127.0.0.1 only |

The API's `OLLAMA_BASE_URL` always points at the `ollama` service, whatever `.env`
says.

### Reviewer accounts

Accounts live in `secrets/reviewers.json` on the host, mounted read-only into the
container. Add one on the host:

```
uv run python scripts/add_reviewer.py USERNAME
```

The file is re-read on every request, so no restart is needed.

### Data

- `uploads` (named volume): uploaded images and results. Applications are deleted 7
  days after creation, at startup and hourly.
- `ollama-models` and `paddlex-models` (named volumes): downloaded models.

`docker compose down` keeps the volumes. `docker compose down -v` deletes them,
including every upload.

### Certificate errors during build or model pull

If something intercepts HTTPS on your network (some antivirus products do), see
`docker/certs/README.md`.
