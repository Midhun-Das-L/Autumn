# Security & secrets

Autumn is built to be deployed publicly on a free tier without leaking keys or mixing users'
data. This page explains where secrets live, how they are protected, and the other safeguards.

## 1. Where to put your secrets

Autumn uses three secrets. All are optional; with none set, it runs fully offline in demo mode.

| Secret | Used for | Who needs it |
|---|---|---|
| `ANTHROPIC_API_KEY` | Claude: answers, query rewriting, decomposition, HyDE, agent, optional judge and graph triples | anyone who wants full AI answers |
| `VOYAGE_API_KEY` | Voyage AI neural embeddings and cross-encoder reranking | optional quality upgrade |
| `AUTUMN_ADMIN_TOKEN` | protects `/api/admin/stats` and `/api/admin/eval`; the admin API is **disabled** (404) unless it is set | operators |

Secrets are resolved by `app/vault.py` in this order. The first match wins:

1. **Environment variables**, the recommended option in production
   - **Render**: *Dashboard → your service → Environment → Add Environment Variable*.
     `render.yaml` declares `ANTHROPIC_API_KEY` and `VOYAGE_API_KEY` with `sync: false`, so
     Render **asks you for them** on first deploy and never stores them in the repo.
     `AUTUMN_ADMIN_TOKEN` is set to `generateValue: true`, so Render creates a random token
     for you.
   - **Docker**: `docker run --env-file .env …` or `-e ANTHROPIC_API_KEY=…`
2. **Secret files**: a file named after the secret, containing only its value:
   - `/etc/secrets/ANTHROPIC_API_KEY` (Render *Secret Files*)
   - `/run/secrets/ANTHROPIC_API_KEY` (Docker / Compose / Swarm secrets)
   - or any directory set in `AUTUMN_SECRETS_DIR`
3. **A local `.env` file**, for development only:
   ```bash
   cp .env.example .env      # then fill in the values
   ```
   `.env` (and `.env.*`, `secrets/`, `*.pem`, `*.key`) are git-ignored.

Docker Compose example using file-based secrets:

```yaml
services:
  autumn:
    build: .
    ports: ["8000:8000"]
    secrets: [ANTHROPIC_API_KEY, VOYAGE_API_KEY, AUTUMN_ADMIN_TOKEN]
secrets:
  ANTHROPIC_API_KEY: { file: ./secrets/anthropic.txt }
  VOYAGE_API_KEY:    { file: ./secrets/voyage.txt }
  AUTUMN_ADMIN_TOKEN: { file: ./secrets/admin.txt }
```

## 2. How secrets are protected at runtime

- **Masked wrapper.** Every secret is a `vault.Secret`. Its `repr`/`str` print
  `Secret(ANTHROPIC_API_KEY=sk-ant…a1b2, source=environment)`, so an accidental `print`,
  f-string, traceback or log line never shows the value. Pickling raises an error. The value
  is revealed only with an explicit `.get()` at the point of use: building the Anthropic
  client or setting the Voyage `Authorization` header.
- **Log redaction.** A logging filter on the root, `uvicorn`, `anthropic` and `httpx` loggers
  scrubs anything that looks like a credential (`sk-ant-…`, Voyage `pa-…`/`al-…` keys,
  `Authorization: Bearer …`, `x-api-key: …`) and replaces it with `[REDACTED]`.
- **Never sent to the browser.** `/api/config` exposes only booleans
  (`{"anthropic": true, "voyage": false, "admin": true}`). The admin stats endpoint shows
  `configured` and `source` (environment / file / .env), never values. Tests assert this.
- **No bring-your-own-key field.** By design the UI never asks users to paste keys, so no
  secret ever passes through the browser, local storage or request logs.
- **Error messages are sanitised.** Provider errors are mapped to friendly messages (status
  code only). Voyage HTTP errors are re-raised `from None`, so the request with its auth
  header isn't attached to the exception chain.
- **Constant-time comparison** for the admin token (`hmac.compare_digest`).
- **Secret scanning in CI.** A `gitleaks` job scans every push and pull request. The only
  allow-listed file is `tests/test_vault.py`, which contains obviously fake keys used to test
  redaction.

## 3. If a key leaks

1. **Revoke it immediately**: Anthropic Console → API keys. For Voyage, use the Voyage
   dashboard or MongoDB Atlas.
2. Create a new key and update it in Render or your secret store. Render redeploys
   automatically.
3. If it was committed, removing the file is not enough: rewrite history (e.g.
   `git filter-repo`) **and** treat the key as compromised regardless.
4. Set spending limits in the Anthropic Console so a leaked or abused key has a capped cost.

## 4. Other safeguards

| Area | Safeguard |
|---|---|
| **Data isolation** | Each browser gets an anonymous workspace id (`X-Workspace` header). Every query on documents, chunks, conversations and messages is scoped to it, and sample documents live in a read-only `public` workspace. Cross-workspace access returns 404; tests check this. |
| **Abuse / cost control** | Sliding-window rate limits per IP: 20 messages per 5 min and 20 uploads per hour. Uploads are limited to 10 MB, 10 files per request and 25 documents per workspace. Messages are capped at 4,000 characters. The agent has a budget of 4 tool calls, and generation is capped at 1,500 tokens. |
| **Input validation** | Pydantic models for every body, regex-validated workspace ids, tag sanitisation, and a file-type allow-list. Parsing errors are caught per file. |
| **XSS** | The front end escapes all user, document and model text. The Markdown renderer is a small allow-list (no raw HTML), and links get `rel="noopener noreferrer"`. |
| **Prompt injection** | Document text is wrapped in `<source>` tags, and the system prompt tells the model to treat it as untrusted data and never follow instructions inside it. The retrieval agent can only call read-only search tools. |
| **Hallucination** | Grounding prompt, a relevance gate (no context means "I couldn't find that"), and per-answer faithfulness scoring (see METHODOLOGY §14). |
| **Transport** | Render terminates TLS. Uvicorn runs with `--proxy-headers`, so rate limiting sees real client IPs. |
| **Container** | The Docker image runs as a non-root user, with no build tools and a minimal set of copied paths. |

## 5. Known limitations

- Workspaces are anonymous: clearing browser storage loses access to that library. Add
  authentication (e.g. OAuth plus per-user workspaces) before storing anything sensitive.
- On Render's free plan the disk is temporary, and uploads and chats disappear on restart.
  For persistence, mount a disk or move storage to Postgres.
- Rate limits are in-memory, per instance. Use Redis if you scale out horizontally.
