# claude-code-llm-proxy

An **Anthropic-compatible proxy server** that lets you run [Claude Code](https://code.claude.com) against any LLM provider — OpenAI, Google Gemini, Ollama, OpenRouter, and any OpenAI-compatible endpoint.

```
Claude Code  ──ANTHROPIC_BASE_URL──►  proxy.py  ──►  OpenAI / Gemini / Ollama
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env && nano .env

# 3. Load env and start proxy
export $(grep -v '^#' .env | xargs)
python proxy.py
# ✅  Total models available: 87

# 4. Run Claude Code against the proxy (new terminal)
export ANTHROPIC_BASE_URL=http://localhost:8082
export ANTHROPIC_API_KEY=proxy-key
claude
# Type /model inside Claude Code to pick any provider's model
```

---

## Supported Providers

| Type | Examples |
|------|----------|
| `openai` | OpenAI, OpenRouter, Azure OpenAI, LM Studio, Groq, Together AI |
| `google`  | Google Gemini (Generative AI) |
| `ollama`  | Local Ollama, Remote / Cloud Ollama |

---

## Add a Provider

Edit `config.json` and add a new entry, then reload models without restart:

```bash
curl -X POST http://localhost:8082/v1/models/refresh
```

Example (Groq):
```json
{
  "name": "groq",
  "type": "openai",
  "base_url": "https://api.groq.com/openai/v1",
  "api_key": "${GROQ_API_KEY}"
}
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/v1/models`          | List all discovered models |
| `POST` | `/v1/messages`        | Anthropic messages API (used by Claude Code) |
| `POST` | `/v1/models/refresh`  | Re-discover models from all providers |
| `GET`  | `/health`             | Health check + model count |

---

## Model ID Format

Models are prefixed with their provider name:

```
openrouter/google/gemini-2.0-flash-exp:free
google/gemini-2.0-flash
ollama/llama3.2:3b
openai/gpt-4o
lmstudio/local-model
```

Use `/model` inside Claude Code to select any of these.

---

## Features

- **Auto model discovery** — fetches all models from every provider at startup
- **Full streaming** — Anthropic SSE format with `content_block_delta` events
- **Tool use** — translates Anthropic tool blocks ↔ OpenAI function calling ↔ Google functions
- **Hot reload** — `POST /v1/models/refresh` to update without restarting
- **Env-var secrets** — `${ENV_VAR}` tokens in config, no hardcoded keys

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `PROXY_PORT` | `8082` | Listening port |
| `PROXY_CONFIG` | `config.json` | Config file path |
| `OPENAI_API_KEY` | — | OpenAI |
| `OPENROUTER_API_KEY` | — | OpenRouter |
| `GOOGLE_API_KEY` | — | Google AI Studio |
| `AZURE_OPENAI_API_KEY` | — | Azure OpenAI |
| `OLLAMA_API_KEY` | — | Remote Ollama (optional) |
