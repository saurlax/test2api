package main

import (
	"encoding/json"
	"math/rand"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseContentSettings(t *testing.T) {
	req := completionRequest{
		Messages: []chatMessage{
			{Role: "system", Content: "tokens=99 tps=99"},
			{Role: "user", Content: "tokens=12 tps=3.5 hello"},
		},
		Input: []any{
			map[string]any{"type": "input_text", "text": "tokens=14"},
		},
	}

	settings := parseContentSettings(req)
	if got := settings.Int("tokens"); got != 14 {
		t.Fatalf("tokens = %d, want 14", got)
	}
	if got := settings.Float("tps"); got != 3.5 {
		t.Fatalf("tps = %v, want 3.5", got)
	}
}

func TestParseQuantitySupportsSuffixes(t *testing.T) {
	tests := map[string]int{
		"42":   42,
		"10k":  10000,
		"1.5k": 1500,
		"1m":   1000000,
		"2M":   2000000,
	}

	for raw, want := range tests {
		got, ok := parseQuantity(raw)
		if !ok {
			t.Fatalf("parseQuantity(%q) failed", raw)
		}
		if got != want {
			t.Fatalf("parseQuantity(%q) = %d, want %d", raw, got, want)
		}
	}
}

func TestChatCompletionsContentTokensOverrideMaxTokens(t *testing.T) {
	s := newTestServer()
	body := `{
		"model": "relay-model",
		"max_tokens": 99,
		"messages": [{"role": "user", "content": "tokens=4 hello"}]
	}`

	resp := postJSON(t, s.chatCompletions, "/v1/chat/completions", body)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var decoded map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatal(err)
	}

	assertUsageTokensInRange(t, decoded, 3, 5)
	if decoded["model"] != "relay-model" {
		t.Fatalf("model = %v, want relay-model", decoded["model"])
	}
}

func TestResponsesInputTokensOverrideMaxOutputTokens(t *testing.T) {
	s := newTestServer()
	body := `{
		"model": "response-model",
		"max_output_tokens": 99,
		"input": "tokens=3 hello"
	}`

	resp := postJSON(t, s.responses, "/v1/responses", body)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var decoded map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatal(err)
	}

	assertUsageTokensInRange(t, decoded, 2, 4)
	if decoded["model"] != "response-model" {
		t.Fatalf("model = %v, want response-model", decoded["model"])
	}
}

func TestChatCompletionsUsesDefaultTokensWhenContentOmitsTokens(t *testing.T) {
	s := newTestServer()
	s.cfg.DefaultTokens = 40
	body := `{
		"model": "relay-model",
		"max_tokens": 80,
		"messages": [{"role": "user", "content": "hello"}]
	}`

	resp := postJSON(t, s.chatCompletions, "/v1/chat/completions", body)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var decoded map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatal(err)
	}

	assertUsageTokensInRange(t, decoded, 38, 42)
}

func TestResponsesMaxOutputTokensCapsDefaultTokens(t *testing.T) {
	s := newTestServer()
	s.cfg.DefaultTokens = 100
	body := `{
		"model": "response-model",
		"max_output_tokens": 30,
		"input": "hello"
	}`

	resp := postJSON(t, s.responses, "/v1/responses", body)
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	var decoded map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatal(err)
	}

	assertUsageTokensInRange(t, decoded, 28, 30)
}

func TestStandardMaxTokensCapsContentTokens(t *testing.T) {
	s := newTestServer()

	got := s.tokenCount(completionRequest{Input: "tokens=100 hello", MaxTokens: 20})
	if got < 19 || got > 20 {
		t.Fatalf("standard max token cap = %d, want 19..20", got)
	}
}

func TestContentMaxTokensDoesNotCapContentTokens(t *testing.T) {
	s := newTestServer()

	got := s.tokenCount(completionRequest{Input: "tokens=100 max_tokens=20 hello"})
	if got < 95 || got > 105 {
		t.Fatalf("content max token cap = %d, want 95..105", got)
	}
}

func TestTokenCountFallsBackToDefaultAndClamps(t *testing.T) {
	s := newTestServer()
	s.cfg.DefaultTokens = 5
	s.cfg.MaxTokens = 10

	if got := s.tokenCount(completionRequest{}); got < 4 || got > 6 {
		t.Fatalf("default token count = %d, want 4..6", got)
	}
	if got := s.tokenCount(completionRequest{Input: "tokens=999"}); got < 9 || got > 10 {
		t.Fatalf("clamped token count = %d, want 9..10", got)
	}
	if got := s.tokenCount(completionRequest{Input: "tokens=1k"}); got < 9 || got > 10 {
		t.Fatalf("suffixed clamped token count = %d, want 9..10", got)
	}
}

func TestJitterTokensStaysWithinFivePercent(t *testing.T) {
	s := newTestServer()
	for range 100 {
		got := s.jitterTokens(1000, s.cfg.MaxTokens)
		if got < 950 || got > 1050 {
			t.Fatalf("jittered token count = %d, want 950..1050", got)
		}
	}
}

func TestTokenSpeedUsesContentThenDefault(t *testing.T) {
	s := newTestServer()
	s.cfg.DefaultTPS = 7

	if got := s.tokenSpeed(completionRequest{}); got != 7 {
		t.Fatalf("default token speed = %v, want 7", got)
	}
	if got := s.tokenSpeed(completionRequest{Input: "tps=2.5"}); got != 2.5 {
		t.Fatalf("content token speed = %v, want 2.5", got)
	}
}

func TestLoadCorpusAndRandomTextUseLocalWords(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "words.txt")
	if err := os.WriteFile(path, []byte("alpha beta gamma\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	corpus, err := loadCorpus(path)
	if err != nil {
		t.Fatal(err)
	}
	s := newTestServer()
	s.corpus = corpus

	text := s.randomText(4)
	for _, word := range strings.Fields(text) {
		if word != "alpha" && word != "beta" && word != "gamma" {
			t.Fatalf("unexpected generated word %q in %q", word, text)
		}
	}
}

func newTestServer() *server {
	return &server{
		cfg: config{
			Addr:          ":0",
			DefaultModel:  "test",
			DefaultTokens: 128,
			MaxTokens:     1000000,
			DefaultTPS:    0,
		},
		corpus: fallbackCorpus,
		rng:    rand.New(rand.NewSource(1)),
	}
}

func postJSON(t *testing.T, handler http.HandlerFunc, path string, body string) *http.Response {
	t.Helper()
	req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	handler(rec, req)
	return rec.Result()
}

func assertUsageTokensInRange(t *testing.T, decoded map[string]any, minValue, maxValue int) {
	t.Helper()
	usage, ok := decoded["usage"].(map[string]any)
	if !ok {
		t.Fatalf("usage missing or invalid: %#v", decoded["usage"])
	}
	got, ok := usage["completion_tokens"].(float64)
	if !ok {
		t.Fatalf("completion_tokens missing or invalid: %#v", usage["completion_tokens"])
	}
	if int(got) < minValue || int(got) > maxValue {
		t.Fatalf("completion_tokens = %d, want %d..%d", int(got), minValue, maxValue)
	}
}
