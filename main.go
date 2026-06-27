package main

import (
	"bufio"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	mathrand "math/rand"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	fallbackAddr          = ":8080"
	fallbackDefaultModel  = "test"
	fallbackDefaultTokens = 128
	fallbackMaxTokens     = 1000000
	wordsFile             = "words.txt"
	tokenJitterRatio      = 0.05
)

var fallbackCorpus = []string{
	"The dashboard shows a steady increase in active sessions and completed tasks.",
	"Users can review the latest activity, compare results, and continue their workflow.",
	"The service returns placeholder content that feels closer to a normal assistant reply.",
	"Teams often use sample text to validate layouts, streaming behavior, and response timing.",
	"Each response is generated from a small local corpus so tests remain predictable enough.",
	"Clear mock data helps developers inspect clients, proxies, and integrations without surprises.",
}

type anyMap map[string]any

type chatMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type completionRequest struct {
	Model            string        `json:"model"`
	Prompt           any           `json:"prompt"`
	Input            any           `json:"input"`
	Messages         []chatMessage `json:"messages"`
	Stream           bool          `json:"stream"`
	MaxTokens        int           `json:"max_tokens"`
	MaxOutputTokens  int           `json:"max_output_tokens"`
	MaxCompletionTok int           `json:"max_completion_tokens"`
}

type config struct {
	Addr          string
	DefaultModel  string
	DefaultTokens int
	MaxTokens     int
	DefaultTPS    float64
}

type server struct {
	cfg    config
	corpus []string
	mu     sync.Mutex
	rng    *mathrand.Rand
}

func main() {
	if err := loadDotEnv(".env"); err != nil {
		log.Printf("warning: failed to load .env: %v", err)
	}

	cfg := config{
		Addr:          env("ADDR", fallbackAddr),
		DefaultModel:  env("DEFAULT_MODEL", fallbackDefaultModel),
		DefaultTokens: quantityEnv("DEFAULT_TOKENS", fallbackDefaultTokens),
		MaxTokens:     quantityEnv("MAX_TOKENS", fallbackMaxTokens),
		DefaultTPS:    floatEnv("DEFAULT_TPS", 0),
	}
	if cfg.DefaultTokens <= 0 {
		cfg.DefaultTokens = fallbackDefaultTokens
	}
	if cfg.MaxTokens <= 0 {
		cfg.MaxTokens = fallbackMaxTokens
	}

	addr := flag.String("addr", cfg.Addr, "listen address")
	flag.Parse()
	cfg.Addr = *addr

	corpus, err := loadCorpus(wordsFile)
	if err != nil {
		log.Printf("warning: failed to load %s: %v", wordsFile, err)
	}

	s := &server{
		cfg:    cfg,
		corpus: corpus,
		rng:    mathrand.New(mathrand.NewSource(time.Now().UnixNano())),
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/", s.root)
	mux.HandleFunc("/health", s.health)
	mux.HandleFunc("/v1/models", s.models)
	mux.HandleFunc("/models", s.models)
	mux.HandleFunc("/v1/chat/completions", s.chatCompletions)
	mux.HandleFunc("/chat/completions", s.chatCompletions)
	mux.HandleFunc("/v1/completions", s.completions)
	mux.HandleFunc("/completions", s.completions)
	mux.HandleFunc("/v1/responses", s.responses)
	mux.HandleFunc("/responses", s.responses)

	log.Printf("test2api listening on %s", cfg.Addr)
	log.Fatal(http.ListenAndServe(cfg.Addr, logRequest(mux)))
}

func env(key, fallback string) string {
	if value := strings.TrimSpace(os.Getenv(key)); value != "" {
		return value
	}
	return fallback
}

func intEnv(key string, fallback int) int {
	value, err := strconv.Atoi(strings.TrimSpace(os.Getenv(key)))
	if err != nil {
		return fallback
	}
	return value
}

func quantityEnv(key string, fallback int) int {
	value, ok := parseQuantity(os.Getenv(key))
	if !ok {
		return fallback
	}
	return value
}

func floatEnv(key string, fallback float64) float64 {
	value, err := strconv.ParseFloat(strings.TrimSpace(os.Getenv(key)), 64)
	if err != nil {
		return fallback
	}
	return value
}

func loadCorpus(path string) ([]string, error) {
	file, err := os.Open(path)
	if os.IsNotExist(err) {
		return fallbackCorpus, nil
	}
	if err != nil {
		return fallbackCorpus, err
	}
	defer file.Close()

	var corpus []string
	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		corpus = append(corpus, line)
	}
	if err := scanner.Err(); err != nil {
		return fallbackCorpus, err
	}
	if len(corpus) == 0 {
		return fallbackCorpus, nil
	}
	return corpus, nil
}

func loadDotEnv(path string) error {
	file, err := os.Open(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	defer file.Close()

	reader := bufio.NewReader(file)
	for {
		line, err := reader.ReadString('\n')
		if line != "" {
			if parseErr := setDotEnvLine(line); parseErr != nil {
				return parseErr
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

func setDotEnvLine(line string) error {
	line = strings.TrimSpace(line)
	if line == "" || strings.HasPrefix(line, "#") {
		return nil
	}
	line = strings.TrimPrefix(line, "export ")
	key, value, ok := strings.Cut(line, "=")
	if !ok {
		return nil
	}
	key = strings.TrimSpace(key)
	value = strings.TrimSpace(stripInlineComment(value))
	if key == "" {
		return nil
	}
	if (strings.HasPrefix(value, `"`) && strings.HasSuffix(value, `"`)) ||
		(strings.HasPrefix(value, `'`) && strings.HasSuffix(value, `'`)) {
		value = strings.Trim(value, `"'`)
	}
	if _, exists := os.LookupEnv(key); exists {
		return nil
	}
	return os.Setenv(key, value)
}

func stripInlineComment(value string) string {
	inSingleQuote := false
	inDoubleQuote := false
	for i, r := range value {
		switch r {
		case '\'':
			if !inDoubleQuote {
				inSingleQuote = !inSingleQuote
			}
		case '"':
			if !inSingleQuote {
				inDoubleQuote = !inDoubleQuote
			}
		case '#':
			if !inSingleQuote && !inDoubleQuote && (i == 0 || value[i-1] == ' ' || value[i-1] == '\t') {
				return value[:i]
			}
		}
	}
	return value
}

func logRequest(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		log.Printf("%s %s", r.Method, r.URL.RequestURI())
		next.ServeHTTP(w, r)
	})
}

func (s *server) root(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		writeError(w, http.StatusNotFound, "not_found", "endpoint not found")
		return
	}
	writeJSON(w, http.StatusOK, anyMap{
		"name":      "test2api",
		"endpoints": []string{"/v1/models", "/v1/chat/completions", "/v1/completions", "/v1/responses", "/health"},
	})
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, anyMap{"ok": true})
}

func (s *server) models(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, anyMap{
		"object": "list",
		"data": []anyMap{
			{
				"id":       s.cfg.DefaultModel,
				"object":   "model",
				"created":  time.Now().Unix(),
				"owned_by": "test2api",
			},
		},
	})
}

func (s *server) chatCompletions(w http.ResponseWriter, r *http.Request) {
	req, ok := decodeRequest(w, r)
	if !ok {
		return
	}

	model := s.modelName(req.Model)
	tokens := s.tokenCount(req)
	text := s.randomText(tokens)

	if req.Stream {
		s.streamChat(w, model, text, s.tokenSpeed(req))
		return
	}

	now := time.Now().Unix()
	writeJSON(w, http.StatusOK, anyMap{
		"id":      "chatcmpl-" + randomID(),
		"object":  "chat.completion",
		"created": now,
		"model":   model,
		"choices": []anyMap{
			{
				"index": 0,
				"message": anyMap{
					"role":    "assistant",
					"content": text,
				},
				"finish_reason": "stop",
			},
		},
		"usage": usage(tokens),
	})
}

func (s *server) completions(w http.ResponseWriter, r *http.Request) {
	req, ok := decodeRequest(w, r)
	if !ok {
		return
	}

	model := s.modelName(req.Model)
	tokens := s.tokenCount(req)
	text := s.randomText(tokens)

	if req.Stream {
		s.streamCompletion(w, model, text, s.tokenSpeed(req))
		return
	}

	now := time.Now().Unix()
	writeJSON(w, http.StatusOK, anyMap{
		"id":      "cmpl-" + randomID(),
		"object":  "text_completion",
		"created": now,
		"model":   model,
		"choices": []anyMap{
			{
				"text":          text,
				"index":         0,
				"logprobs":      nil,
				"finish_reason": "stop",
			},
		},
		"usage": usage(tokens),
	})
}

func (s *server) responses(w http.ResponseWriter, r *http.Request) {
	req, ok := decodeRequest(w, r)
	if !ok {
		return
	}

	model := s.modelName(req.Model)
	tokens := s.tokenCount(req)
	text := s.randomText(tokens)

	if req.Stream {
		s.streamResponse(w, model, text, tokens, s.tokenSpeed(req))
		return
	}

	id := "resp_" + randomID()
	now := time.Now().Unix()
	writeJSON(w, http.StatusOK, anyMap{
		"id":                  id,
		"object":              "response",
		"created_at":          now,
		"status":              "completed",
		"model":               model,
		"parallel_tool_calls": true,
		"output": []anyMap{
			{
				"id":     "msg_" + randomID(),
				"type":   "message",
				"status": "completed",
				"role":   "assistant",
				"content": []anyMap{
					{
						"type": "output_text",
						"text": text,
					},
				},
			},
		},
		"output_text": text,
		"usage":       usage(tokens),
	})
}

func decodeRequest(w http.ResponseWriter, r *http.Request) (completionRequest, bool) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method_not_allowed", "use POST")
		return completionRequest{}, false
	}

	var req completionRequest
	if r.Body != nil && r.ContentLength != 0 {
		defer r.Body.Close()
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, "invalid_json", err.Error())
			return completionRequest{}, false
		}
	}
	return req, true
}

func (s *server) modelName(model string) string {
	if strings.TrimSpace(model) == "" {
		return s.cfg.DefaultModel
	}
	return model
}

func (s *server) tokenCount(req completionRequest) int {
	settings := parseContentSettings(req)
	target := firstPositive(
		settings.Int("tokens"),
		s.cfg.DefaultTokens,
	)
	maxValue := firstPositive(
		req.MaxOutputTokens,
		req.MaxCompletionTok,
		req.MaxTokens,
		s.cfg.MaxTokens,
	)
	target = clamp(target, 1, maxValue)
	return s.jitterTokens(clamp(target, 1, s.cfg.MaxTokens), maxValue)
}

func (s *server) tokenSpeed(req completionRequest) float64 {
	settings := parseContentSettings(req)
	return firstPositiveFloat(
		settings.Float("tps"),
		s.cfg.DefaultTPS,
	)
}

func (s *server) jitterTokens(target int, maxTokens int) int {
	if target <= 1 {
		return 1
	}
	if maxTokens <= 0 {
		maxTokens = s.cfg.MaxTokens
	}

	delta := int(math.Ceil(float64(target) * tokenJitterRatio))
	minValue := clamp(target-delta, 1, maxTokens)
	maxValue := clamp(target+delta, 1, maxTokens)
	if maxValue <= minValue {
		return minValue
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	return minValue + s.rng.Intn(maxValue-minValue+1)
}

type contentSettings map[string]string

func parseContentSettings(req completionRequest) contentSettings {
	settings := contentSettings{}
	for _, text := range requestTexts(req) {
		for _, field := range strings.Fields(text) {
			key, value, ok := strings.Cut(field, "=")
			if !ok {
				continue
			}
			key = strings.ToLower(strings.TrimSpace(key))
			value = strings.Trim(strings.TrimSpace(value), `"'.,;，。；`)
			if key == "" || value == "" {
				continue
			}
			settings[key] = value
		}
	}
	return settings
}

func (s contentSettings) Int(key string) int {
	value, ok := parseQuantity(s[strings.ToLower(key)])
	if !ok || value <= 0 {
		return 0
	}
	return value
}

func (s contentSettings) Float(key string) float64 {
	value, err := strconv.ParseFloat(s[strings.ToLower(key)], 64)
	if err != nil || value <= 0 {
		return 0
	}
	return value
}

func requestTexts(req completionRequest) []string {
	var texts []string
	for _, message := range req.Messages {
		if message.Role != "" && !strings.EqualFold(message.Role, "user") {
			continue
		}
		texts = appendTexts(texts, message.Content)
	}
	texts = appendTexts(texts, req.Input)
	texts = appendTexts(texts, req.Prompt)
	return texts
}

func appendTexts(texts []string, value any) []string {
	switch v := value.(type) {
	case nil:
		return texts
	case string:
		return append(texts, v)
	case []any:
		for _, item := range v {
			texts = appendTexts(texts, item)
		}
	case map[string]any:
		for _, key := range []string{"text", "content", "input_text"} {
			texts = appendTexts(texts, v[key])
		}
	case []string:
		for _, item := range v {
			texts = append(texts, item)
		}
	}
	return texts
}

func (s *server) streamChat(w http.ResponseWriter, model, text string, tokensPerSecond float64) {
	parts := strings.Fields(text)
	writeSSE(w, func(send func(anyMap) bool) {
		id := "chatcmpl-" + randomID()
		created := time.Now().Unix()
		for _, part := range parts {
			if !send(anyMap{
				"id":      id,
				"object":  "chat.completion.chunk",
				"created": created,
				"model":   model,
				"choices": []anyMap{
					{
						"index": 0,
						"delta": anyMap{"content": part + " "},
					},
				},
			}) {
				return
			}
			sleepForSpeed(tokensPerSecond)
		}
		send(anyMap{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   model,
			"choices": []anyMap{
				{
					"index":         0,
					"delta":         anyMap{},
					"finish_reason": "stop",
				},
			},
		})
	})
}

func (s *server) streamCompletion(w http.ResponseWriter, model, text string, tokensPerSecond float64) {
	parts := strings.Fields(text)
	writeSSE(w, func(send func(anyMap) bool) {
		id := "cmpl-" + randomID()
		created := time.Now().Unix()
		for _, part := range parts {
			if !send(anyMap{
				"id":      id,
				"object":  "text_completion",
				"created": created,
				"model":   model,
				"choices": []anyMap{
					{
						"text":  part + " ",
						"index": 0,
					},
				},
			}) {
				return
			}
			sleepForSpeed(tokensPerSecond)
		}
		send(anyMap{
			"id":      id,
			"object":  "text_completion",
			"created": created,
			"model":   model,
			"choices": []anyMap{
				{
					"text":          "",
					"index":         0,
					"finish_reason": "stop",
				},
			},
		})
	})
}

func (s *server) streamResponse(w http.ResponseWriter, model, text string, tokens int, tokensPerSecond float64) {
	parts := strings.Fields(text)
	writeTypedSSE(w, func(send func(string, anyMap) bool) {
		id := "resp_" + randomID()
		now := time.Now().Unix()
		response := responseEnvelope(id, model, now, "", tokens, "in_progress")
		if !send("response.created", anyMap{"type": "response.created", "response": response}) {
			return
		}
		if !send("response.in_progress", anyMap{"type": "response.in_progress", "response": response}) {
			return
		}
		if !send("response.output_item.added", anyMap{
			"type":         "response.output_item.added",
			"output_index": 0,
			"item": anyMap{
				"id":      "msg_" + randomID(),
				"type":    "message",
				"status":  "in_progress",
				"role":    "assistant",
				"content": []anyMap{},
			},
		}) {
			return
		}
		if !send("response.content_part.added", anyMap{
			"type":          "response.content_part.added",
			"item_id":       id,
			"output_index":  0,
			"content_index": 0,
			"part":          anyMap{"type": "output_text", "text": ""},
		}) {
			return
		}
		for seq, part := range parts {
			if !send("response.output_text.delta", anyMap{
				"type":            "response.output_text.delta",
				"item_id":         id,
				"output_index":    0,
				"content_index":   0,
				"delta":           part + " ",
				"sequence_number": seq,
			}) {
				return
			}
			sleepForSpeed(tokensPerSecond)
		}
		if !send("response.output_text.done", anyMap{
			"type":          "response.output_text.done",
			"item_id":       id,
			"output_index":  0,
			"content_index": 0,
			"text":          text,
		}) {
			return
		}
		send("response.completed", anyMap{
			"type":     "response.completed",
			"response": responseEnvelope(id, model, now, text, tokens, "completed"),
		})
	})
}

func writeSSE(w http.ResponseWriter, produce func(send func(anyMap) bool)) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	flusher, _ := w.(http.Flusher)
	bw := bufio.NewWriter(w)
	send := func(v anyMap) bool {
		raw, err := json.Marshal(v)
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(bw, "data: %s\n\n", raw); err != nil {
			return false
		}
		if err := bw.Flush(); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}

	produce(send)
	fmt.Fprint(bw, "data: [DONE]\n\n")
	bw.Flush()
	if flusher != nil {
		flusher.Flush()
	}
}

func writeTypedSSE(w http.ResponseWriter, produce func(send func(string, anyMap) bool)) {
	w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	flusher, _ := w.(http.Flusher)
	bw := bufio.NewWriter(w)
	send := func(event string, v anyMap) bool {
		raw, err := json.Marshal(v)
		if err != nil {
			return false
		}
		if _, err := fmt.Fprintf(bw, "event: %s\ndata: %s\n\n", event, raw); err != nil {
			return false
		}
		if err := bw.Flush(); err != nil {
			return false
		}
		if flusher != nil {
			flusher.Flush()
		}
		return true
	}

	produce(send)
}

func (s *server) randomText(tokens int) string {
	var b strings.Builder
	for i := 0; i < tokens; i++ {
		if i > 0 {
			b.WriteByte(' ')
		}
		s.mu.Lock()
		line := s.corpus[s.rng.Intn(len(s.corpus))]
		s.mu.Unlock()
		b.WriteString(wordAt(line, i))
	}
	return b.String()
}

func wordAt(line string, index int) string {
	words := strings.Fields(line)
	if len(words) == 0 {
		return "placeholder"
	}
	return words[index%len(words)]
}

func responseEnvelope(id, model string, createdAt int64, outputText string, tokens int, status string) anyMap {
	return anyMap{
		"id":          id,
		"object":      "response",
		"created_at":  createdAt,
		"status":      status,
		"model":       model,
		"output_text": outputText,
		"usage":       usage(tokens),
	}
}

func sleepForSpeed(tokensPerSecond float64) {
	if tokensPerSecond <= 0 {
		return
	}
	time.Sleep(time.Duration(float64(time.Second) / tokensPerSecond))
}

func usage(tokens int) anyMap {
	return anyMap{
		"prompt_tokens":     0,
		"completion_tokens": tokens,
		"total_tokens":      tokens,
	}
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func writeError(w http.ResponseWriter, status int, code, message string) {
	writeJSON(w, status, anyMap{
		"error": anyMap{
			"message": message,
			"type":    code,
			"code":    code,
		},
	})
}

func randomID() string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return strconv.FormatInt(time.Now().UnixNano(), 36)
	}
	return hex.EncodeToString(b[:])
}

func firstPositive(values ...int) int {
	for _, value := range values {
		if value > 0 {
			return value
		}
	}
	return 0
}

func firstPositiveFloat(values ...float64) float64 {
	for _, value := range values {
		if value > 0 {
			return value
		}
	}
	return 0
}

func parseQuantity(raw string) (int, bool) {
	value := strings.ToLower(strings.TrimSpace(raw))
	if value == "" {
		return 0, false
	}

	multiplier := 1.0
	switch {
	case strings.HasSuffix(value, "k"):
		multiplier = 1000
		value = strings.TrimSuffix(value, "k")
	case strings.HasSuffix(value, "m"):
		multiplier = 1000000
		value = strings.TrimSuffix(value, "m")
	}

	number, err := strconv.ParseFloat(value, 64)
	if err != nil || number <= 0 {
		return 0, false
	}
	return int(number * multiplier), true
}

func clamp(value, minValue, maxValue int) int {
	if value < minValue {
		return minValue
	}
	if value > maxValue {
		return maxValue
	}
	return value
}
