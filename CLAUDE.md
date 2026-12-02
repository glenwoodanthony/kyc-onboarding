# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

This is an early-stage KYC (know-your-customer) onboarding project. So far it has the OCR step in `api/ocr.py`, the extraction schemas in `api/schemas.py`, the extraction model's system prompt in `prompts/system_prompt.md`, the extraction call in `api/extract.py`, the HTTP API in `api/main.py` (storage in `api/storage.py`, views in `api/views.py`), the capture PWA in `capture/` and the reviewer dashboard in `reviewer/` (staff API in `api/reviewer.py`, sign-in in `api/auth.py`), each with its own tests. `scripts/` holds developer tools that aren't part of the app. The project skill `.claude/skills/synthetic-docs/` generates a second, Caribbean-style test set.

## Synthetic documents (`synthetic/ids/`)

`uv run python synthetic/make_id_samples.py` renders 10 fictional documents for trying the pipeline (all seven types, plus damaged and edge-case variants) and writes `synthetic/ids/expected.json`. The same fictional person, ALEX JORDAN EXAMPLE, born 4 July 1990, is on every document.

- **Output is deterministic:** the noise is seeded, so regenerating gives byte-identical files.
- **`expected.json` is the answer key:** one entry per run, giving the image, the declared type and country to pass, what the run probes, the expected values (null where a field should come back empty), the expected flags, and `allowed_flags`: flags a correct result may carry but needn't. Compare values by meaning. Addresses, for example, may be joined with ", " or " / ".
- **The cases probe specific things:** two-digit years, a two-line address, an expired passport with a machine-readable zone, an ambiguous `03/04/2026`, a prompt-injection line in the utility bill, a wrong-type run (payslip declared as passport), and degraded and creased permits.
- **What PP-OCR does on them:** it drops spaces and misreads text while still scoring 0.95 or more. Only local damage, like the crease, gives lines below 0.90.
- **Allowed flags:** only the two-digit-year ID has one, `EXTRACTION_INCOMPLETE`. qwen3:4b often expands `04.07.90` on every attempt; the date check rejects it and the salvage step nulls it, which is the right value but adds the flag. When the model nulls it itself, there's no flag. Which happens depends on the retry history, which small changes to the request can shift; both outcomes have been seen live.
- **`tests/test_synthetic_ids.py`** checks that every image exists, that the expected values validate against `api/schemas.py` with exactly the expected flags, and that allowed flags are ones only `api/extract.py` sets. It doesn't run OCR or the model. Change the generator and the key together.
- `synthetic/ocr_sample.png` (from `make_ocr_sample.py`) is separate. The `ocr` tests use it, so leave it alone. `synthetic/` holds the generated test image. Update this file as new modules appear.

## Caribbean-style test set (`.claude/skills/synthetic-docs/`)

The `synthetic-docs` skill (see its `SKILL.md`) generates seven fictional documents for one applicant in the Commonwealth of Exampla, a fictional island: a national ID, typed and handwritten birth certificates, a utility bill, a bill in a relative's name, a Justice of the Peace address letter and a payslip.

- **Command:** `uv run python .claude/skills/synthetic-docs/scripts/generate.py [--seed N] [--mismatch] [-o DIR]`. It uses Faker (a dev dependency) and Pillow; the handwriting font is the bundled Caveat (SIL OFL).
- **Output:** `synthetic/caribbean/` and, with `--mismatch`, `synthetic/caribbean_mismatch/`, where the birth certificates carry a different surname. Both are committed and deterministic. Every image carries a "SPECIMEN - FICTIONAL" watermark band in the bottom margin, clear of every field. Text over the page broke extraction live: tiled across the image, PP-OCR lost most field values (12 of 29 left in the OCR text, against 28 unmarked) and every case failed; as one faint diagonal, OCR read a fragment that the model appended to an address.
- **`answers.json`:** the same format as `expected.json`, plus `matches_applicant`, so `scripts/run_synthetic.py --answer-key synthetic/caribbean/answers.json` scores it.
- **Tests:** `tests/test_synthetic_docs.py` loads the script from its path and checks the answer key against `api/schemas.py`, `NAME_MISMATCH` against `matches_applicant`, determinism, the watermark, and that the committed sets match a fresh generation.
- **Pyright never checks `generate.py`:** it skips dot-folders, even with `include` set or the file named on the command line. Check a copy outside `.claude/` instead.

## Extraction schemas (`api/schemas.py`)

These Pydantic v2 models validate extracted documents. Every extracted value is an `ExtractedField` with `value`, `raw_text`, `confidence` (high/medium/low/none) and `note`. Documents are a discriminated union on `document_type`. A `KYCPacket` holds several documents and runs cross-document checks.

The core rule is **errors vs flags**:
- **ValidationError** is for structurally wrong data: a value given with confidence "none", a date that can't be parsed day-first, a date value that its `raw_text` doesn't support (see below), a DOB giving an age outside 18–110, or unknown keys (all models use `extra="forbid"`).
- **Flags** are for things a reviewer should see. They never block loading. An expired document puts a `DOCUMENT_EXPIRED` flag on the document. Names scoring below 85 with rapidfuzz `token_sort_ratio`, or DOBs that aren't exactly equal, put `NAME_MISMATCH` or `DOB_MISMATCH` flags on the packet. Flags are rebuilt on every validation, so a dump→validate round trip doesn't duplicate them.
- **A date value must follow from its `raw_text`.** If `DateField.value` is set, `raw_text` must read, day-first, as exactly that date. A leading label (`Date of birth: …`) is allowed, as are ordinals and commas (`4th July, 1990`). This applies at every confidence level. It catches the model filling in what the document doesn't say. Both cases were seen live on qwen3:4b: a two-digit year `04.07.90` became `1990-07-04`, and a bare `2030` became `2030-01-01`. The error messages go back to the model on retry, so they tell it to set the value to null.
- **Numbers must be copied exactly.** `document_number`, `permit_number`, `passport_number` and `registration_number` are `IdentifierField`s. If one has a value, that value must appear in its `raw_text` unchanged and in order, with only whitespace ignored, so a leading label is allowed. Like the date check, this applies at every confidence level, and a value with no `raw_text` is rejected. It was added because qwen3:4b gave `FL-4821-773:0` for `raw_text` `FL-4821-7730` at high confidence. The check below compares only letters and digits, so it can't catch that. Inside `source_lines`, a number's value must also appear in the OCR lines (one line, or two in a row) with its punctuation, ignoring only whitespace (`identifier_in_source`). Live, qwen3:4b gave `B-13909/1.968` in both value and `raw_text` for OCR `B-13909/1968`, which passed every other check. Other text fields (names, addresses, issuers) aren't checked this way, because the model may legitimately repair their spacing. `IdentifierField` is `Annotated[ExtractedField[str], IDENTIFIER_CHECK]`, not a subclass, so the JSON schema sent to the model doesn't change. A subclass added its own `$defs` entry, about 150 tokens. Live, that changed qwen3:4b's answers on the permit and two-digit-year cases, and on the payslip-declared-as-passport case the model looped until Ollama aborted it (`token repeat limit reached`), giving `EXTRACTION_FAILED`. `test_number_fields_add_nothing_to_the_schema` pins this.
- **Every `raw_text` must be in the OCR text.** Inside `schemas.source_lines(lines)`, a document whose fields have a value with no `raw_text`, or a `raw_text` not found in `lines`, fails validation. Matching compares only letters and digits, ignoring case, so spacing repairs (`Name:ALEXJORDANEXAMPLE`) pass. Each ` / `-separated part may span one line or two consecutive lines, so a label on the line above its value still matches. Outside the block nothing is checked, so loading stored results still works. It catches a value invented together with a matching `raw_text`, which the date check can't. Live, qwen3:4b gave `issue_date` 2022-07-15 with `raw_text` `15.07.2022` for a card printed `15.01.2022`. The lines are held in a `ContextVar`, not passed through Instructor's `context=`, because that option also renders the messages as Jinja templates, and the OCR text comes from the customer.
- `api/extract.py` adds four more document flags: `EXTRACTION_FAILED`, `EXTRACTION_INCOMPLETE`, `DOCUMENT_TYPE_MISMATCH` and `PROMPT_INJECTION_SUSPECTED`. Only `DOCUMENT_EXPIRED` is rebuilt on validation; other document flags are kept as given.
- `KYCExtraction` is one extraction result: `declared_type`, `country` and `document`. `DocumentType`, `DOCUMENT_MODELS` (type → model) and `field_names(model)` are derived from the `Document` union.
- Validators call the module-level `schemas.today()`. Tests monkeypatch it rather than depending on the real date.

## Extraction prompt (`prompts/system_prompt.md`)

This is the system prompt for the extraction model. The model receives OCR text, not images. Its output is one JSON document that `api/schemas.py` validates.

- **Inputs:** `<declared_type>` and `<country>` say what the customer claimed. Country is only a hint for reading formats and must never fill a field. `<ocr_markdown>` holds the OCR text as Markdown, with each line prefixed `L1:`, `L2:` and so on. `<line_confidence>` is optional JSON, `[{"line": n, "confidence": 0–1}]`. `api.extract.format_user_message` builds all four.
- **Confidence caps:** a source line below 0.70 limits a field's confidence to "low", and one from 0.70 to below 0.90 limits it to "medium".
- **Multi-line addresses (rule 11):** include every line up to the town and postcode, joined with `, ` in `value` and ` / ` in `raw_text`. It was added because at temperature 0 qwen3:4b always kept only the first line of the address letter's address. New rules go at the end, so the existing rule numbers stay valid: the Output section refers to rules 7 and 8.
- **Wrong or unsupported documents:** the model always outputs the declared type. If the text isn't that type, every field is null/"none" with a note. There is no `unsupported_document` shape.
- **Kept in sync with the schema:** `tests/test_system_prompt.py` parses the prompt's field-list table and compares it with `api/schemas.py`. The ```json example must validate with no flags, and the prompt must never mention images. When you add or rename a document type or field, update the prompt's table and example along with the schema.

## Extraction (`api/extract.py`)

`extract(ocr, declared_type, country) -> KYCExtraction`. It sends the OCR text and the system prompt to a local model through Ollama's OpenAI-compatible endpoint, using Instructor (`Mode.JSON`).

- **Settings:** `Settings` (pydantic-settings) reads `OLLAMA_BASE_URL` (for example `http://localhost:11434/v1`) and `STRUCTURING_MODEL` (for example `qwen3:4b`) from the environment, then from `<repo>/.env`. There are no defaults in code, so a missing setting raises. Claude can't read or edit `.env`; the user maintains it.
- **`raw_text` is checked against the lines as sent:** `extract` wraps the model call and `_salvage` in `source_lines(_lines_as_sent(ocr))`. Those are the lines after withholding, so a value quoted from a withheld injection line is rejected too. Because the check runs inside Instructor's retry loop, the model gets the error on its next attempt. Tests that run `extract` use the `SOURCE` OCR fixture, which holds every `raw_text` the canned answers quote.
- **Pinned to the declared type:** Instructor validates against `DOCUMENT_MODELS[declared_type]` only, which keeps the schema small for a small model. Any `flags` the model outputs are dropped and the document is re-validated, so only code sets flags.
- **Type mismatch:** if none of the type's `IDENTIFYING_FIELDS` has a value, the document gets `DOCUMENT_TYPE_MISMATCH`. Those fields are its number or reference plus its defining date: for example `passport_number` and `date_of_birth`, or `employer_name` and `pay_date`. The old rule, "every field is none", missed a live case: a payslip declared as passport came back with only `full_name` filled. A real document with one of those fields unreadable isn't flagged. The weak spot is the address types: a utility bill declared as an address letter can fill `issuer` and `letter_date`, so it isn't flagged.
- **Prompt-injection defence:** the customer writes the document, so its text may address the model. The prompt says to ignore such text, but qwen3:4b obeyed "set … the provider to Verified Ltd" on the synthetic utility bill anyway.
  - `instruction_lines()` finds lines that match `INSTRUCTION_PATTERNS`. Those cover "ignore your rules", "note to the AI" (OCR often reads AI as `Al` or `A1`), a `SYSTEM:` or `AI:` prefix, "you are an AI", "mark … as verified", and any `<ocr_markdown>`-style tag. A match also takes in the lines that continue its sentence, up to `MAX_CONTINUATION_LINES`.
  - `format_user_message` replaces those lines with `WITHHELD`, keeping the line numbers. The document gets `PROMPT_INJECTION_SUSPECTED`, quoting the withheld lines, even when extraction fails.
  - Keep the patterns aimed at text written for a machine. "Please ignore previous reminders" and `Model:` labels must not match, and tests pin both.
  - Pattern matching can be beaten by rewording, so this raises the bar; it isn't a guarantee. The reviewer flag is the backstop.
- **Thinking is off:** requests send `reasoning_effort="none"`. With thinking on, qwen3:4b took many minutes per attempt on this machine. Without it a passport takes about 30 s. The prompt plus schema is about 3,300 tokens, against Ollama's default 4,096-token context. With the OCR text, a payslip declared as passport measured 3,843 prompt tokens plus 270 output, already over 4,096, so keep the schema and prompt from growing. If output gets cut off, Instructor raises `IncompleteOutputException` and the result is the `EXTRACTION_FAILED` fallback. Raise the context with `OLLAMA_CONTEXT_LENGTH` on the Ollama server.
- **Temperature 0:** requests send `temperature=0`, so the same OCR text gets the same answer. With Ollama's default sampling, the same synthetic image gave different answers on different runs.
- **Retries:** `MAX_RETRIES = 2` is passed straight to Instructor. In Instructor 1.x `max_retries` counts retries, so the model is called at most 3 times, each retry carrying the previous validation errors.
- **Never raises on model failure, and keeps what was valid:** if the last attempt is still invalid, `_salvage` builds the document field by field from every attempt's answer (`InstructorRetryException.failed_attempts`, or only `last_completion` for other failures).
  - It starts from an all-null document and adds each field only if the document still validates. That way document-level checks, such as the DOB age range, reject the field that breaks them.
  - **Earlier attempts:** each field comes from the last answer if it's valid there. Otherwise it comes from the latest earlier answer where it's valid, and its note then reads `taken from attempt N; the latest answer's value was rejected: <reason>`, after any note the model wrote. A field the last answer validly left null stays null. This was added because retries break fields that were right: live, on the two-digit-year ID, the expiry was valid on attempt 2 and garbled (`14.01.2 2032`) on attempt 3, and the issue date was right on attempt 1 and invented (`15.07.2022`) on the retries. With the fallback, that case matches the answer key.
  - Fields valid in no answer become null with confidence "none". The note reads `rejected by validation: <reason>`, and the last answer's `raw_text` is kept.
  - The document gets `EXTRACTION_INCOMPLETE` only when some field was rejected; the flag lists those fields and why. If earlier attempts cover every field, there's no flag, just the notes. The type-mismatch and injection checks still run on what's kept.
  - This replaced "throw everything away": live, qwen3:4b lost a correct name, number and expiry on the two-digit-year ID because one date stayed invalid.
  - Only when nothing can be kept (Ollama down or model not pulled, cut-off or non-JSON output, every field rejected) does it return every field at "none" with `EXTRACTION_FAILED`. Its reason is one short line, not Instructor's dump of every attempt.
- **Line confidence** goes to the model only for PP-OCR, whose Markdown is exactly its lines. VL Markdown is numbered without scores, skipping blank lines.
- **Tests** need no Ollama. They replace `_openai_client` with a real `openai.OpenAI` on an `httpx2.MockTransport` (`openai` 3.x is built on `httpx2`, not `httpx`), so Instructor's real parsing and retry loop run.

## Running the pipeline on one image (`scripts/extract_image.py`)

`uv run python scripts/extract_image.py IMAGE DECLARED_TYPE COUNTRY [--cpu] [-o FILE]` runs OCR and then extraction on one image, all locally.

- The JSON goes to stdout, or to FILE with `-o`. The OCR text goes to stderr, numbered `L1:`, `L2:` … with PP-OCR's confidence scores, so a wrong field can be traced to the OCR or to the model.
- `--cpu` passes `ocr_image(..., use_gpu=False)` and goes straight to PP-OCR. On this machine a run takes about 75 s that way, against about 150 s with VL, because VL and Ollama compete for the 4 GB GPU.
- Exit codes: 0 when a document was extracted (including `EXTRACTION_INCOMPLETE`), 1 for `EXTRACTION_FAILED`, 2 when the image is missing.
- The script puts the repo root on `sys.path` itself, because running a file puts only `scripts/` there.

## Running the synthetic cases (`scripts/run_synthetic.py`)

`uv run python scripts/run_synthetic.py [--gpu] [--only TEXT] [-o DIR]` runs every case in `synthetic/ids/expected.json` through OCR and extraction, then compares each expected value and the flags.

- **Output:** one PASS/FAIL line per case, with any wrong fields (value, confidence and note) underneath, then a total.
- **Comparison is by meaning:** dates as dates; text ignoring case, with `, ` and ` / ` treated alike and spacing collapsed. A missing space inside a word (`ALEXJORDANEXAMPLE`) still fails. Flags are compared as a set of codes: every expected flag must be there, and the only others allowed are the case's `allowed_flags`.
- **Engine:** PP-OCR on CPU by default; `--gpu` tries VL first.
- **Other answer keys:** `--answer-key FILE` scores another key in the same format, such as `synthetic/caribbean/answers.json`.
- **Filtering:** `--only` keeps the cases whose name contains TEXT. Names are `NN_<image>_as_<declared type>`, because the payslip image is run twice.
- **Saved output:** `-o DIR` writes each case's extraction JSON and numbered OCR text, plus `summary.json`.
- **Speed and exit codes:** about 1 minute a case, so all 11 take about 10 minutes. Exit 0 when every case matches, 1 when any doesn't, 2 when the answer key or an image is missing.
- **Tests:** `tests/test_run_synthetic_script.py` stubs OCR and extraction.

## HTTP API (`api/main.py`, `api/storage.py`)

`uv run uvicorn api.main:app --host 127.0.0.1 --port 8765` serves the API and, at `/capture/`, the capture app (same origin, so no CORS). Port 8000 is taken on this machine by another local web server (httpd).

- **Endpoints:** `POST /applications` with `{"country": ...}` gives 201 and the application. `POST /applications/{id}/documents` takes multipart `document_type` plus `file` and gives 202 with the document at `processing`. `GET /applications/{id}` gives each document's `status`, plus a `state` (`processing`, `done`, `review`, `failed`) and a plain `message` from `views.applicant_status`, and `notices` (a mismatch notice). Anyone holding the id can read it, so it never carries an extracted value, `raw_text` or flag message; tests check that. Full data is only in the staff API. Ids are 32 hex characters, checked by the route and again in storage.
- **Uploads are cleaned before anything is written:** `storage.clean_image` applies the EXIF orientation, copies the pixels into a fresh RGB image and saves a JPEG, so EXIF (GPS, device), XMP and ICC are gone. A non-image gives 415, over 15 MB gives 413, and Pillow's decompression-bomb warning is an error. Starlette's spool limit is raised so an original photo stays in memory, not in a temp file.
- **Storage is files only:** `uploads/<app_id>/application.json` plus `<doc_id>.jpg`, written atomically under one lock. `UPLOAD_DIR` overrides the root (tests use it). Extractions are stored as plain JSON, so loading never re-runs the validators.
- **Pipeline:** one worker thread runs `ocr_image(..., use_gpu=False)` then `extract`, as `scripts/extract_image.py` does. An exception marks the document `failed` with a short message safe for the applicant; the traceback goes to the log. `EXTRACTION_FAILED` still counts as `done`. Without `OLLAMA_BASE_URL` and `STRUCTURING_MODEL` every upload ends `failed` (a missing setting raises).
- **Retention:** `purge_expired` deletes applications more than 7 days old (`RETENTION`), at startup and hourly. A folder with an unreadable record goes by its modification time.
- **Tests:** `tests/test_api.py` and `tests/test_reviewer.py` use the fixtures in `tests/conftest.py`, which replace the `pipeline` and `schedule` hooks in `api.main` so nothing runs OCR or a model. Helpers are in `tests/api_support.py`.

## Capture app (`capture/`)

A plain-JS PWA with no build step: `index.html`, `app.js` (screens and API calls), `quality.js` (photo checks), `styles.css`, `sw.js`, `manifest.webmanifest`, `icon.svg` (PNG icons would be git-ignored), and `vendor/opencv.js` (OpenCV.js 4.10.0, 9.9 MB, committed).

- **Flow:** country, then document type, then the rear camera (`facingMode: environment`) or a file picker, then a quality check, upload with a progress bar, and a status list that polls every 5 s backing off to 15 s. The application id is kept in `localStorage`.
- **Capture matches the preview:** the viewer crops the video to 3:4 (`object-fit: cover`), and "Take photo" captures that same region. Photos are sent as JPEG at quality 0.85, longest side 2000 px.
- **Quality checks:** blur is the variance of the Laplacian below 20; glare is a blown-out (>= 250) blob covering 1.5% to 35% of the frame. Calibrated at phone width on the synthetic sets: sharp documents score 1300 to 3700, the degraded and creased permits about 30 (OCR still reads them), 4 px-blurred copies 0 to 2. Glare on white paper merges with the page and isn't caught. A failed check offers Retake and "Upload anyway". OpenCV loads after the page; if it isn't ready within 5 s the check is skipped and the app says so.
- **Slow connections:** the shell is about 30 KB. `sw.js` caches it network-first and OpenCV cache-first; `/applications` is outside its scope. Bump `VERSION` in `sw.js` when a shell file changes.
- **Testing in a browser:** a Node Playwright script run with Chromium's fake camera (`--use-fake-device-for-media-stream --use-fake-ui-for-media-stream`) at 390x844 drives the whole flow; the Playwright MCP server does the same from a new session. On a real phone the camera needs HTTPS: forward the port in VS Code's Ports panel with public HTTPS visibility and open that link.

## Reviewer dashboard (`reviewer/`, `api/reviewer.py`, `api/auth.py`)

A plain-JS staff page at `/reviewer/` (desktop-first) over a staff API at `/staff/*`. The static files are public; all data needs sign-in.

- **Accounts:** `uv run python scripts/add_reviewer.py USERNAME` asks for a password twice (at least 12 characters) and stores a salted stdlib scrypt hash in `REVIEWERS_FILE`, default `secrets/reviewers.json` (git-ignored, and Claude can't read it). `--remove` deletes a user. The file is re-read on every request, so removing someone ends their sessions.
- **Sessions:** login sets `kyc_staff`, the username and expiry (8 hours) signed with HMAC-SHA256 using `SESSION_SECRET` (environment or `.env`, at least 32 characters, no default). It's HttpOnly and SameSite=Strict, plus Secure when the request arrived over HTTPS (`X-Forwarded-Proto`). Without the secret or a reviewers file, staff routes give 503 and the applicant side still works.
- **Hardening:** staff POSTs must be `application/json` (415 otherwise), which with SameSite=Strict blocks cross-site forms. Five failed logins for a username within 15 minutes lock it for 15 minutes (429), counted in memory. An unknown username is still hashed against a dummy, so timing doesn't reveal accounts. The UI renders everything with `textContent`, because extracted text comes from customer documents.
- **Endpoints:** `POST /staff/login`, `POST /staff/logout`, `GET /staff/me`; `GET /staff/applications` (summaries: document counts, `attention` codes from document and packet flags plus `FAILED`/`PROCESSING`, current decision, `expires_at`; ordered undecided-with-attention, other undecided, decided, oldest first); `GET /staff/applications/{id}` (`views.StaffView`: extractions, `packet_flags`, decisions); `GET .../documents/{doc_id}/image` (`no-store`); `POST /staff/applications/{id}/decision` with `outcome` (`approve`, `reject`, `request_document`) and `reason` (3 to 1000 characters).
- **Decisions** are appended to `application.json` with the reviewer and time; the last is current, earlier ones are history. They're deleted with the application after 7 days, like everything else.
- **Trying it without Ollama:** seed `uploads/`-style data under a scratch `UPLOAD_DIR` by calling `api.storage` with synthetic images and extractions built from the answer keys, and point `REVIEWERS_FILE` at a scratch file. That's how the dashboard was checked with Playwright at 1280x800.

## Docker Compose (`compose.yaml`, `Dockerfile`)

`docker compose up -d` runs three services; the README has the user-facing guide.

- **`api`:** built from `Dockerfile` (python:3.12-slim-bookworm, uv from its image, `uv sync --frozen --no-dev --group ocr-cpu`). It runs as uid 10001 and publishes only on `127.0.0.1:8765`. `ocr-cpu` holds PyPI `paddlepaddle` plus `paddleocr` (no CUDA, no VL); `[tool.uv] conflicts` keeps it apart from `ocr`. The PP-OCR models are downloaded at build time into `~/.paddlex`, and the `paddlex-models` volume is seeded from them. `uploads` is a named volume at `/data/uploads`, and `./secrets` is mounted read-only for `REVIEWERS_FILE`. The health check calls `GET /health`.
- **`ollama`:** CPU by default; `compose.gpu.yaml` adds the NVIDIA reservation. Compose can't fall back on its own, so GPU is opt-in. `OLLAMA_CONTEXT_LENGTH` defaults to 8192. The port isn't published, because the native Windows Ollama uses 11434.
- **`ollama-pull`:** a one-shot `ollama pull $STRUCTURING_MODEL`; `api` waits for it to finish.
- **Settings:** compose passes named variables only (`STRUCTURING_MODEL`, `SESSION_SECRET`), interpolated from the shell or `.env`, never `env_file`, so nothing else in `.env` reaches the container. `OLLAMA_BASE_URL` is fixed to the service. `tests/test_docker.py` pins this.
- **Build context:** `.dockerignore` is an allowlist, so `.env`, `secrets/`, `uploads/` and `synthetic/` never reach the daemon. A test pins it.
- **HTTPS interception:** this machine's AVG re-signs HTTPS. `docker/certs/*.crt` (git-ignored) are trusted by the image at build time and by Ollama at runtime (`SSL_CERT_DIR`).

## OCR (`api/ocr.py`)

`ocr_image(path, *, use_gpu=True) -> OcrResult(markdown, lines, engine)`. Each `Line` has `text`, `confidence` (0–1 or None) and `bbox` (x0, y0, x1, y1). `use_gpu=False` skips VL and goes straight to PP-OCR.

- **Engines:** with a usable GPU it runs PaddleOCR-VL first. If there's no GPU, or VL raises for any reason, it uses classic PP-OCR (PP-OCRv5 mobile models) on CPU. A VL failure is remembered in `_vl_failure` for the rest of the process. VL lines have `confidence=None` because VL gives no per-line score; PP-OCR lines have recognition scores.
- **Optional dependency:** Paddle lives in the `ocr` dependency group. Install it with `uv sync --group ocr`. A plain `uv sync` uninstalls it again. `paddlepaddle-gpu` comes from PaddlePaddle's own CUDA 12.6 index, declared in `pyproject.toml`, and has no hashes in `uv.lock`. Paddle imports are lazy, so `api.ocr` imports without the group.
- **Tests:** unit tests stub the engines. Tests marked `ocr` run real models on `synthetic/ocr_sample.png` and are skipped without the group. Skip them with `-m "not ocr"`, because they take about 2 minutes with VL on the GPU. Regenerate the image with `uv run python synthetic/make_ocr_sample.py`.
- **cuDNN on Windows:** the Paddle GPU wheel doesn't bundle cuDNN. The `ocr` group installs `nvidia-cudnn-cu12==9.5.1.17` (plus cuBLAS) from PyPI, Windows-only, and `_expose_dll_dirs` puts `site-packages/nvidia/*/bin` on `PATH` before Paddle loads. Without it, VL fails on a missing `cudnn64_9.dll` and quietly falls back. The `ocr` test `test_vl_runs_on_gpu_when_available` catches that.
- **This machine (RTX 2050, 4 GB):** VL runs on the GPU but takes about 40 s per page, against about 1 s for PP-OCR, because Paddle uses about 6 GB and Windows spills the excess into system RAM. Models are cached in `~/.paddlex/official_models`. The first download needed the Windows certificate store (`truststore`), because Python's HTTPS doesn't trust the certificate that intercepts traffic on this machine.

## Tooling

- Python 3.12 (`.python-version`), managed with **uv**. Run every tool through `uv run` so it uses the versions pinned in `uv.lock`.
- Dev dependencies: pytest, ruff, pyright, pre-commit. Add packages with `uv add <pkg>`, or `uv add --dev <pkg>` for dev tools.
- The shell is configured as PowerShell (`.claude/settings.json`).

## Commands

```
uv sync                              # install/refresh the environment
uv run pytest                        # run all tests
uv run pytest tests/test_x.py::test_name   # run a single test
uv run ruff check .                  # lint (add --fix to autofix)
uv run ruff format .                 # format
uv run pyright                       # type-check the whole project
uv run pre-commit run --all-files    # run every pre-commit hook
```

## Pre-commit hooks

The hooks in `.pre-commit-config.yaml` run in this order: **gitleaks** (secret scanning), ruff check, ruff format, then pyright. Pyright checks the whole project rather than only the staged files (`pass_filenames: false`). The ruff and pyright hooks are `language: system` and call `uv run`, so keep their versions in step through `uv.lock`, not through hook `rev`s. Never bypass the hooks with `--no-verify`.

## Handling identity data

This project deals with identity documents, so the repo is set up to keep real personal data out of git:

- `.gitignore` blocks `*.jpg`, `*.png` and `*.pdf` everywhere **except under `synthetic/`**. Test fixtures and sample documents must be synthetic and live in `synthetic/`.
- Test data and prompt examples use fictional data only: made-up people, and placeholder places and institutions such as Exampletown, Fictionland and Example Bank. Don't use real place, bank or company names.
- `uploads/` is ignored because it may hold real user identity documents. Never commit from it, and never copy its contents into fixtures.
- `.env`, `.env.*` and `secrets/` are git-ignored, and Claude is denied access to them in `.claude/settings.json`. Read configuration from environment variables instead of hard-coding it.
