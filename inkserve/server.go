package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"math"
	"math/rand/v2"
	"net/http"
	"strings"
	"sync"
	"time"
)

// Defaults are the server-wide generation settings that a request may override.
type Defaults struct {
	Effort      float64
	Budget      int
	Temperature float64
	TopP        float64
	TopK        int
	MinP        float64 // 0: off
	MaxTokens   int     // 0: up to the end of the context
}

// Server serves an OpenAI-style API for one model.
type Server struct {
	Model    string // the model id clients send and see
	Engine   *Engine
	Defaults Defaults
	Log      *log.Logger
}

// Handler returns the HTTP routes.
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/chat/completions", s.chat)
	mux.HandleFunc("GET /v1/models", s.models)
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-s.Engine.Dead():
			http.Error(w, "engine stopped", http.StatusServiceUnavailable)
		default:
			_, _ = w.Write([]byte("ok\n"))
		}
	})
	return mux
}

func (s *Server) models(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": []any{
		map[string]any{"id": s.Model, "object": "model", "owned_by": "local", "context_length": s.Engine.Ctx},
	}})
}

// chatRequest holds the fields this server reads; others are ignored.
type chatRequest struct {
	Model         string          `json:"model"`
	Messages      []Message       `json:"messages"`
	Tools         []Tool          `json:"tools"`
	ToolChoice    json.RawMessage `json:"tool_choice"`
	Stream        bool            `json:"stream"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	MaxTokens           *int            `json:"max_tokens"`
	MaxCompletionTokens *int            `json:"max_completion_tokens"`
	Temperature         *float64        `json:"temperature"`
	TopP                *float64        `json:"top_p"`
	TopK                *int            `json:"top_k"`
	MinP                *float64        `json:"min_p"`
	Seed                *uint64         `json:"seed"`
	Stop                json.RawMessage `json:"stop"`
	ReasoningEffort     any             `json:"reasoning_effort"`
	ChatTemplateKwargs  struct {
		ReasoningEffort any `json:"reasoning_effort"`
	} `json:"chat_template_kwargs"`
	// thinking budget: thinking_budget (omlx) or thinking_budget_tokens (LM Studio); 0 or less turns it off
	ThinkingBudget       *int `json:"thinking_budget"`
	ThinkingBudgetTokens *int `json:"thinking_budget_tokens"`
	// n > 1: several samples of the prompt, decoded side by side; each choice also carries "confidence" (non-standard)
	N *int `json:"n"`
	// "boxed" (with n > 1): also vote over the choices' last \boxed{} answers, each weighted by its confidence (non-standard)
	Vote string `json:"vote"`
}

// MaxN is the most samples one request may ask for (the engine's limit).
const MaxN = 8

type apiError struct {
	status int
	msg    string
	code   string
}

func (e *apiError) Error() string { return e.msg }

func badRequest(format string, a ...any) *apiError {
	return &apiError{status: http.StatusBadRequest, msg: fmt.Sprintf(format, a...)}
}

// prepare validates a request and turns it into a prompt and generation settings.
func (s *Server) prepare(req *chatRequest) (string, GenParams, []string, *apiError) {
	if len(req.Messages) == 0 {
		return "", GenParams{}, nil, badRequest("messages must not be empty")
	}
	if req.Model != "" && req.Model != s.Model {
		return "", GenParams{}, nil, &apiError{status: http.StatusNotFound, msg: fmt.Sprintf("model %q not found; this server has %q", req.Model, s.Model), code: "model_not_found"}
	}
	if tc := string(req.ToolChoice); tc != "" && tc != "null" && tc != `"auto"` && tc != `"none"` {
		return "", GenParams{}, nil, badRequest("tool_choice %s is not supported (only auto and none)", tc)
	}
	tools := req.Tools
	if string(req.ToolChoice) == `"none"` {
		tools = nil
	}
	effort := s.Defaults.Effort
	for _, v := range []any{req.ChatTemplateKwargs.ReasoningEffort, req.ReasoningEffort} {
		if v != nil {
			f, err := ParseEffort(v)
			if err != nil {
				return "", GenParams{}, nil, badRequest("%v", err)
			}
			effort = f
		}
	}
	prompt, err := Render(req.Messages, tools, effort)
	if err != nil {
		return "", GenParams{}, nil, badRequest("%v", err)
	}
	p := GenParams{MaxTokens: s.Defaults.MaxTokens, Temp: s.Defaults.Temperature, TopP: s.Defaults.TopP, TopK: s.Defaults.TopK, MinP: s.Defaults.MinP,
		Seed: rand.Uint64(), Budget: s.Defaults.Budget}
	for _, v := range []*int{req.MaxTokens, req.MaxCompletionTokens} {
		if v != nil {
			if *v < 1 {
				return "", GenParams{}, nil, badRequest("max_tokens must be at least 1")
			}
			p.MaxTokens = *v
		}
	}
	if p.MaxTokens <= 0 {
		p.MaxTokens = s.Engine.Ctx
	}
	if req.Temperature != nil {
		p.Temp = *req.Temperature
	}
	if req.TopP != nil {
		p.TopP = *req.TopP
	}
	if req.TopK != nil {
		p.TopK = max(*req.TopK, 0)
	}
	if req.MinP != nil {
		if *req.MinP < 0 || *req.MinP >= 1 {
			return "", GenParams{}, nil, badRequest("min_p must be at least 0 and below 1")
		}
		p.MinP = *req.MinP
	}
	if req.Seed != nil {
		p.Seed = *req.Seed
	}
	for _, v := range []*int{req.ThinkingBudget, req.ThinkingBudgetTokens} {
		if v != nil {
			p.Budget = max(*v, 0)
		}
	}
	if req.N != nil {
		if *req.N < 1 || *req.N > MaxN {
			return "", GenParams{}, nil, badRequest("n must be 1 to %d", MaxN)
		}
		p.N = *req.N
	}
	if p.N > 1 {
		if p.TopK > 0 || p.TopP < 1 {
			return "", GenParams{}, nil, badRequest("n > 1 does not work with top_k or top_p (the samples are drawn on the GPU)")
		}
		if req.Stream {
			return "", GenParams{}, nil, badRequest("n > 1 does not stream yet")
		}
	}
	if req.Vote != "" && req.Vote != "boxed" {
		return "", GenParams{}, nil, badRequest("vote must be \"boxed\"")
	}
	stops, err := parseStop(req.Stop)
	if err != nil {
		return "", GenParams{}, nil, badRequest("%v", err)
	}
	return prompt, p, stops, nil
}

func parseStop(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var one string
	if json.Unmarshal(raw, &one) == nil {
		return []string{one}, nil
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, errors.New("stop must be a string or a list of strings")
	}
	return many, nil
}

type usage struct {
	PromptTokens        int `json:"prompt_tokens"`
	CompletionTokens    int `json:"completion_tokens"`
	TotalTokens         int `json:"total_tokens"`
	PromptTokensDetails struct {
		CachedTokens int `json:"cached_tokens"`
	} `json:"prompt_tokens_details"`
	CompletionTokensDetails struct {
		ReasoningTokens int `json:"reasoning_tokens"`
	} `json:"completion_tokens_details"`
}

func makeUsage(r GenResult) usage {
	u := usage{PromptTokens: r.PromptTokens, CompletionTokens: r.GenTokens, TotalTokens: r.PromptTokens + r.GenTokens}
	u.PromptTokensDetails.CachedTokens = r.CachedTokens
	u.CompletionTokensDetails.ReasoningTokens = r.ThinkTokens
	return u
}

func finishReason(r GenResult, p *Parser) string {
	switch {
	case r.Reason == "length":
		return "length"
	case len(p.ToolCalls) > 0 && !p.Stopped:
		return "tool_calls"
	}
	return "stop"
}

func contextError(r GenResult, ctx int) *apiError {
	return &apiError{status: http.StatusBadRequest, code: "context_length_exceeded",
		msg: fmt.Sprintf("This model's maximum context length is %d tokens. However, your messages resulted in %d tokens.", ctx, r.PromptTokens)}
}

func (s *Server) chat(w http.ResponseWriter, r *http.Request) {
	var req chatRequest
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, 64<<20)).Decode(&req); err != nil {
		writeError(w, badRequest("invalid JSON: %v", err))
		return
	}
	prompt, params, stops, aerr := s.prepare(&req)
	if aerr != nil {
		writeError(w, aerr)
		return
	}
	id := "chatcmpl-" + newCallID()[5:]
	created := time.Now().Unix()
	parser := NewParser(stops)
	start := time.Now()
	if req.Stream {
		s.stream(w, r.Context(), &req, id, created, prompt, params, parser, start)
		return
	}
	if params.N > 1 {
		s.chatN(w, r, &req, id, created, prompt, params, stops, start)
		return
	}
	res, err := s.Engine.Generate(r.Context(), prompt, params, nil, func(special bool, b []byte) error {
		parser.Push(special, b)
		if parser.Stopped {
			return ErrStop
		}
		return nil
	})
	parser.Push(true, []byte(tokEnd)) // flush held-back text
	s.logRequest(res, err, start, params, parser)
	if err != nil {
		writeError(w, &apiError{status: http.StatusInternalServerError, msg: err.Error()})
		return
	}
	if res.Reason == "context" {
		writeError(w, contextError(res, s.Engine.Ctx))
		return
	}
	msg := map[string]any{"role": "assistant", "content": parser.Content.String()}
	if parser.Reasoning.Len() > 0 {
		msg["reasoning_content"] = parser.Reasoning.String()
	}
	if len(parser.ToolCalls) > 0 {
		msg["tool_calls"] = parser.ToolCalls
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": s.Model,
		"choices": []any{map[string]any{"index": 0, "message": msg, "finish_reason": finishReason(res, parser)}},
		"usage":   makeUsage(res),
	})
}

// chatN answers an n > 1 request: one choice per sample, each parsed on its own (thinking, tool calls, stop strings).
func (s *Server) chatN(w http.ResponseWriter, r *http.Request, req *chatRequest, id string, created int64, prompt string, params GenParams,
	stops []string, start time.Time) {
	parsers := make([]*Parser, params.N)
	for i := range parsers {
		parsers[i] = NewParser(stops)
	}
	ends := make([]SampleEnd, params.N)
	res, err := s.Engine.GenerateN(r.Context(), prompt, params, nil, func(i int, special bool, b []byte) error {
		if i < 0 || i >= len(parsers) {
			return fmt.Errorf("engine: sample %d of %d", i, len(parsers))
		}
		parsers[i].Push(special, b)
		if parsers[i].Stopped {
			return ErrStop
		}
		return nil
	}, func(i int, e SampleEnd) {
		if i >= 0 && i < len(ends) {
			ends[i] = e
		}
	})
	for _, p := range parsers {
		p.Push(true, []byte(tokEnd))
	}
	s.logRequest(res, err, start, params, parsers[0])
	if err != nil {
		writeError(w, &apiError{status: http.StatusInternalServerError, msg: err.Error()})
		return
	}
	if res.Reason == "context" {
		writeError(w, contextError(res, s.Engine.Ctx))
		return
	}
	choices := make([]any, params.N)
	answers := make([]string, params.N)
	for i, p := range parsers {
		msg := map[string]any{"role": "assistant", "content": p.Content.String()}
		if p.Reasoning.Len() > 0 {
			msg["reasoning_content"] = p.Reasoning.String()
		}
		if len(p.ToolCalls) > 0 {
			msg["tool_calls"] = p.ToolCalls
		}
		finish := "stop"
		if len(p.ToolCalls) > 0 {
			finish = "tool_calls"
		} else if ends[i].Reason == "length" {
			finish = "length"
		}
		answers[i] = lastBoxed(p.Content.String())
		choices[i] = map[string]any{"index": i, "message": msg, "finish_reason": finish,
			"confidence": map[string]any{"entropy_mean": ends[i].EntMean, "entropy_tail": ends[i].EntTail, "entropy_worst": ends[i].EntWorst,
				"seed": ends[i].Seed, "tokens": ends[i].GenTokens}}
	}
	out := map[string]any{
		"id": id, "object": "chat.completion", "created": created, "model": s.Model,
		"choices": choices, "usage": makeUsage(res),
	}
	if req.Vote == "boxed" {
		out["vote"] = voteBoxed(answers, ends)
	}
	writeJSON(w, http.StatusOK, out)
}

// VoteScale weights a choice's vote by exp(-VoteScale * its entropy over the last 256 tokens). Gentle on purpose: on
// fresh problems the final confidence of wrong answers was often high (IDEAS.md, "Confidence-weighted voting"); at
// scales up to 3 it never did worse than a plain majority, and on AIME it did better.
const VoteScale = 3.0

// voteBoxed: the answer with the most weight among the choices that gave a \boxed{} answer.
func voteBoxed(answers []string, ends []SampleEnd) map[string]any {
	weight := map[string]float64{}
	count := map[string]int{}
	first := map[string]int{}
	for i, a := range answers {
		if a == "" {
			continue
		}
		w := 1.0
		if t := ends[i].EntTail; t == t { // not NaN
			w = math.Exp(-VoteScale * t)
		}
		if _, ok := first[a]; !ok {
			first[a] = i
		}
		weight[a] += w
		count[a]++
	}
	best, bw := "", -1.0
	for a, w := range weight {
		if w > bw || (w == bw && first[a] < first[best]) {
			best, bw = a, w
		}
	}
	if best == "" {
		return map[string]any{"answer": nil, "votes": count}
	}
	return map[string]any{"answer": best, "choice": first[best], "votes": count, "weights": weight}
}

// lastBoxed returns the content of the last \boxed{...} in s (balanced braces), or "".
func lastBoxed(s string) string {
	i := strings.LastIndex(s, `\boxed{`)
	if i < 0 {
		return ""
	}
	j, depth := i+len(`\boxed{`), 1
	for k := j; k < len(s); k++ {
		switch s[k] {
		case '{':
			depth++
		case '}':
			depth--
			if depth == 0 {
				return strings.TrimSpace(s[j:k])
			}
		}
	}
	return ""
}

func (s *Server) stream(w http.ResponseWriter, ctx context.Context, req *chatRequest, id string, created int64,
	prompt string, params GenParams, parser *Parser, start time.Time) {
	fl, _ := w.(http.Flusher)
	var mu sync.Mutex // keep-alives come from another goroutine
	started, last := false, time.Now()
	write := func(line string) error {
		mu.Lock()
		defer mu.Unlock()
		if !started {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			started = true
		}
		last = time.Now()
		if _, err := io.WriteString(w, line); err != nil {
			return err
		}
		if fl != nil {
			fl.Flush()
		}
		return nil
	}
	send := func(v any) error {
		b, _ := json.Marshal(v)
		return write("data: " + string(b) + "\n\n")
	}
	// While nothing else is sent (queued behind other requests, a long prompt, a long tool call), an SSE comment every
	// keepAlive keeps clients and proxies from timing out. After the first one, errors arrive in the stream.
	stopAlive := keepAlives(func() time.Duration {
		mu.Lock()
		defer mu.Unlock()
		return time.Since(last)
	}, func() { _ = write(": keep-alive\n\n") })
	defer stopAlive()
	chunk := func(delta map[string]any, finish any) map[string]any {
		return map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.Model,
			"choices": []any{map[string]any{"index": 0, "delta": delta, "finish_reason": finish}}}
	}
	nCalls := 0
	emit := func(ds []Delta) error {
		for _, d := range ds {
			var delta map[string]any
			switch {
			case d.Reasoning != "":
				delta = map[string]any{"reasoning_content": d.Reasoning}
			case d.Content != "":
				delta = map[string]any{"content": d.Content}
			case d.ToolCall != nil:
				delta = map[string]any{"tool_calls": []any{map[string]any{"index": nCalls, "id": d.ToolCall.ID, "type": "function",
					"function": map[string]any{"name": d.ToolCall.Function.Name, "arguments": d.ToolCall.Function.Arguments}}}}
				nCalls++
			default:
				continue
			}
			if err := send(chunk(delta, nil)); err != nil {
				return err
			}
		}
		return nil
	}
	var res GenResult
	var err error
	res, err = s.Engine.Generate(ctx, prompt, params, func(pr GenResult) {
		if pr.Reason == "" && pr.PromptTokens+2 < s.Engine.Ctx {
			_ = send(chunk(map[string]any{"role": "assistant", "content": ""}, nil))
		}
	}, func(special bool, b []byte) error {
		if e := emit(parser.Push(special, b)); e != nil {
			return e // the client is gone
		}
		if parser.Stopped {
			return ErrStop
		}
		return nil
	})
	stopAlive() // from here on `started` is this goroutine's alone
	_ = emit(parser.Push(true, []byte(tokEnd)))
	s.logRequest(res, err, start, params, parser)
	if err == nil && res.Reason == "context" {
		if started {
			_ = send(map[string]any{"error": contextError(res, s.Engine.Ctx).body()})
		} else {
			writeError(w, contextError(res, s.Engine.Ctx))
		}
		return
	}
	if err != nil {
		if !started {
			writeError(w, &apiError{status: http.StatusInternalServerError, msg: err.Error()})
		} else if ctx.Err() == nil {
			_ = send(map[string]any{"error": map[string]any{"message": err.Error(), "type": "server_error"}})
		}
		return
	}
	_ = send(chunk(map[string]any{}, finishReason(res, parser)))
	if req.StreamOptions != nil && req.StreamOptions.IncludeUsage {
		_ = send(map[string]any{"id": id, "object": "chat.completion.chunk", "created": created, "model": s.Model,
			"choices": []any{}, "usage": makeUsage(res)})
	}
	_ = write("data: [DONE]\n\n")
}

// keepAlive is how long a stream may stay silent.
var keepAlive = 5 * time.Second

// keepAlives calls ping whenever idle reports keepAlive or more, until the returned function is called. That function
// returns once no ping is running or will run: the handler must not write after it returns.
func keepAlives(idle func() time.Duration, ping func()) (stop func()) {
	quit, done := make(chan struct{}), make(chan struct{})
	var once sync.Once
	go func() {
		defer close(done)
		t := time.NewTimer(keepAlive)
		defer t.Stop()
		for {
			select {
			case <-quit:
				return
			case <-t.C:
				wait := keepAlive - idle()
				if wait <= 0 {
					ping()
					wait = keepAlive
				}
				t.Reset(wait)
			}
		}
	}()
	return func() { once.Do(func() { close(quit) }); <-done }
}

// logRequest writes the request's line. Its fields: README.md → The log.
func (s *Server) logRequest(res GenResult, err error, start time.Time, g GenParams, p *Parser) {
	tps := 0.0
	if res.Gen > 0 {
		tps = float64(res.GenTokens) / res.Gen.Seconds()
	}
	status := res.Reason
	if errors.Is(err, context.Canceled) {
		status = "cancel" // the client went away
	} else if err != nil {
		status = "error: " + err.Error()
	}
	first := "-"
	if res.First > 0 {
		first = fmt.Sprintf("%.2fs", res.First.Seconds())
	}
	s.Log.Printf("prompt=%d cached=%d prefill=%.2fs gen=%d think=%d decode=%.1ftok/s tools=%d total=%.1fs "+
		"open=%d queue=%.2fs wait=%.2fs why=%s first=%s paused=%.2fs lane=%s lanes=%d from=%s free=%s temp=%s top_p=%s top_k=%d min_p=%s n=%d end=%s",
		res.PromptTokens, res.CachedTokens, res.Prefill.Seconds(), res.GenTokens, res.ThinkTokens, tps, len(p.ToolCalls),
		time.Since(start).Seconds(),
		res.Open, res.Queue.Seconds(), res.Wait.Seconds(), orDash(res.Why), first, res.Paused.Seconds(), orDash(res.Lane), res.Lanes,
		orDash(res.From), orDash(res.Free), ftoa(g.Temp), ftoa(g.TopP), g.TopK, ftoa(g.MinP), max(g.N, 1), status)
	if p.Malformed > 0 {
		s.Log.Printf("warning: %d tool-call message(s) did not parse; passed on as text", p.Malformed)
	}
	if p.Repaired > 0 {
		s.Log.Printf("note: %d tool call(s) repaired (envelope damaged after the name)", p.Repaired)
	}
}

func orDash(s string) string {
	if s == "" {
		return "-"
	}
	return s
}

func (e *apiError) body() map[string]any {
	typ := "invalid_request_error"
	if e.status >= 500 {
		typ = "server_error"
	}
	b := map[string]any{"message": e.msg, "type": typ}
	if e.code != "" {
		b["code"] = e.code
	}
	return b
}

func writeError(w http.ResponseWriter, e *apiError) {
	writeJSON(w, e.status, map[string]any{"error": e.body()})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(v)
}
