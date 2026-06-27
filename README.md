# test2api

OpenAI-compatible mock API written in Go. It accepts any model name and returns
random test output.

## Run

```powershell
go run .
```

```powershell
go run . -addr :3000
```

## Environment

`.env` is loaded automatically. Existing system environment variables override
`.env`; `-addr` overrides `ADDR`.

Available environment variables:

```env
ADDR=:8080
DEFAULT_MODEL=test
DEFAULT_TOKENS=128
MAX_TOKENS=1m
DEFAULT_TPS=0
```

`DEFAULT_TPS=0` means unlimited streaming speed.

## Endpoints

- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/completions`
- `POST /v1/responses`
- `GET /test`
- `GET /health`

Short aliases without `/v1` are also supported.

## Request Controls

Test controls are read from user content only:

- Chat Completions: `messages[].content` where `role=user`
- Completions: `prompt`
- Responses: `input`

Supported `key=value` controls:

- `tokens=100`
- `token_count=100`
- `tokens=10k`
- `tokens=1m`
- `tps=5`
- `speed=5`
- `tokens_per_second=5`

`tokens` and `token_count` are target values. Actual output length randomly
varies within 5%.

Example:

```json
{
  "model": "anything",
  "messages": [
    { "role": "user", "content": "tokens=20 tps=5 hello" }
  ],
  "stream": true
}
```

## Test

```powershell
go test ./...
```
