package main

import (
	"bufio"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Engine drives one `inkling serve` process over its stdin and stdout (protocol: src/serve.rs at the repository root). It runs
// up to Lanes requests, interleaved; more callers queue, first come first served.
type Engine struct {
	Ctx   int // context length in tokens
	Vocab int
	Lanes int // requests it runs at a time

	slots chan struct{} // a semaphore of Lanes slots, so waiting callers can give up when their context ends
	in    io.WriteCloser
	inMu  sync.Mutex // a request and its prompt are written together
	out   *bufio.Reader
	cmd   *exec.Cmd
	dead  chan struct{} // closed when the process exits
	mu    sync.Mutex    // guards err, calls and next
	err   error         // why it exited
	calls map[string]*call
	next  int
	open  int // callers of Generate, waiting or running; guarded by mu
}

// call is a running request: the engine's lines for it. The queue has no limit, so a slow client holds up only its own reply.
type call struct {
	mu    sync.Mutex
	lines []string
	ready chan struct{} // holds one value while lines may be non-empty
	end   bool          // no more lines will come: the engine is gone
}

func (c *call) push(line string, end bool) {
	c.mu.Lock()
	if line != "" {
		c.lines = append(c.lines, line)
	}
	c.end = c.end || end
	c.mu.Unlock()
	select {
	case c.ready <- struct{}{}:
	default:
	}
}

// pop waits for the next lines. It returns none when the engine is gone.
func (c *call) pop() []string {
	for {
		c.mu.Lock()
		l, end := c.lines, c.end
		c.lines = nil
		c.mu.Unlock()
		if len(l) > 0 || end {
			return l
		}
		<-c.ready
	}
}

// GenParams are the per-request generation settings.
type GenParams struct {
	MaxTokens int
	Temp      float64
	TopP      float64
	TopK      int
	MinP      float64 // 0: off
	Seed      uint64
	Budget    int // thinking tokens; 0 = no limit
}

// GenResult summarizes one generation.
type GenResult struct {
	PromptTokens int
	CachedTokens int
	Prefill      time.Duration
	GenTokens    int
	ThinkTokens  int
	Gen          time.Duration
	Reason       string // stop | length | cancel | context (error is returned as an error)

	// for the log; the strings are the engine's words (src/serve.rs) and empty if it did not say
	Open   int           // requests there were when this one came, with it
	Queue  time.Duration // until a slot was free
	Wait   time.Duration // then until the engine started it
	Why    string        // what Wait was for: a lane, an opening that another request was prefilling
	First  time.Duration // until its first token; 0 if there was none
	Paused time.Duration // after its start, while others had the GPU
	Lane   string        // the lane it got: own, empty, taken (another conversation's) or new
	Lanes  int           // how many there were then
	From   string        // where its prefix came from
	Free   string        // the Mac's free memory at its end, in percent
}

// ErrStop, returned by a token callback, ends the generation early (for example at a stop string).
var ErrStop = errors.New("stop requested")

// StartEngine runs the engine binary and waits until the model is loaded. A non-empty drafter (the DSpark GGUF) turns
// on speculative decoding (DSPARK.md). env adds settings (KEY=value) to the engine's environment.
func StartEngine(bin, model, drafter string, ctx int, env []string, stderr io.Writer) (*Engine, error) {
	args := []string{"serve", "-m", model, "-c", strconv.Itoa(ctx)}
	if drafter != "" {
		args = append(args, "--ref", drafter)
	}
	cmd := exec.Command(bin, args...)
	cmd.Env = append(os.Environ(), env...)
	cmd.Stderr = stderr
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	outPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start engine: %w", err)
	}
	e := &Engine{calls: map[string]*call{}, in: in, out: bufio.NewReaderSize(outPipe, 1<<16), cmd: cmd, dead: make(chan struct{})}
	go func() {
		err := cmd.Wait()
		e.mu.Lock()
		e.err = fmt.Errorf("engine exited: %v", err)
		e.mu.Unlock()
		close(e.dead)
	}()
	line, err := e.out.ReadString('\n')
	if err != nil {
		return nil, fmt.Errorf("engine failed to load the model (see its log): %w", err)
	}
	f := strings.Fields(line)
	if len(f) < 3 || f[0] != "R" {
		return nil, fmt.Errorf("engine: unexpected first line %q", line)
	}
	kv := fields(f[1:])
	e.Ctx, _ = strconv.Atoi(kv["ctx"])
	e.Vocab, _ = strconv.Atoi(kv["vocab"])
	e.Lanes, _ = strconv.Atoi(kv["lanes"])
	e.Lanes = max(e.Lanes, 1)
	e.slots = make(chan struct{}, e.Lanes)
	go e.read()
	return e, nil
}

// read hands the engine's lines to the calls they belong to, until it exits.
func (e *Engine) read() {
	for {
		line, err := e.out.ReadString('\n')
		if err != nil {
			break
		}
		id, rest, ok := strings.Cut(strings.TrimRight(line, "\n"), " ")
		if !ok || !strings.HasPrefix(id, "@") {
			continue
		}
		e.mu.Lock()
		c := e.calls[id[1:]]
		e.mu.Unlock()
		if c != nil { // else its caller gave up
			c.push(rest, false)
		}
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	for _, c := range e.calls {
		c.push("", true)
	}
	e.calls = nil // later calls fail on the write or here
}

func (e *Engine) write(s string) error {
	e.inMu.Lock()
	defer e.inMu.Unlock()
	_, err := io.WriteString(e.in, s)
	return err
}

// Dead is closed when the engine process exits.
func (e *Engine) Dead() <-chan struct{} { return e.dead }

// Close stops the engine.
func (e *Engine) Close() error {
	_ = e.in.Close() // the engine exits at end of input
	select {
	case <-e.dead:
	case <-time.After(10 * time.Second):
		_ = e.cmd.Process.Kill()
		<-e.dead
	}
	return nil
}

// Generate runs one prompt. onToken gets each generated token; returning ErrStop ends the reply, any other error
// aborts it. If ctx ends (the client went away) the generation stops.
func (e *Engine) Generate(ctx context.Context, prompt string, p GenParams, onPrefill func(GenResult), onToken func(special bool, b []byte) error) (GenResult, error) {
	start := time.Now()
	var res GenResult
	e.mu.Lock()
	e.open++
	res.Open = e.open
	e.mu.Unlock()
	defer func() {
		e.mu.Lock()
		e.open--
		e.mu.Unlock()
	}()
	select {
	case e.slots <- struct{}{}:
		res.Queue = time.Since(start)
	case <-ctx.Done():
		res.Queue = time.Since(start)
		return res, ctx.Err()
	case <-e.dead:
		return res, e.deadErr()
	}
	defer func() { <-e.slots }()

	c := &call{ready: make(chan struct{}, 1)}
	e.mu.Lock()
	if e.calls == nil {
		e.mu.Unlock()
		return res, e.deadErr()
	}
	e.next++
	id := strconv.Itoa(e.next)
	e.calls[id] = c
	e.mu.Unlock()
	done := false
	var once sync.Once
	cancel := func() { once.Do(func() { _ = e.write("X " + id + "\n") }) }
	defer func() {
		if !done {
			cancel() // it may still run
		}
		e.mu.Lock()
		delete(e.calls, id)
		e.mu.Unlock()
	}()
	if err := e.write(fmt.Sprintf("G id=%s max=%d temp=%s top_p=%s top_k=%d min_p=%s seed=%d budget=%d mark=1 len=%d\n",
		id, p.MaxTokens, ftoa(p.Temp), ftoa(p.TopP), p.TopK, ftoa(p.MinP), p.Seed, p.Budget, len(prompt)) + prompt); err != nil {
		return res, e.deadErr()
	}

	stopWatch := make(chan struct{})
	defer close(stopWatch)
	go func() {
		select {
		case <-ctx.Done():
			cancel()
		case <-stopWatch:
		}
	}()
	var cbErr error
	var lines []string
	for {
		if len(lines) == 0 {
			if lines = c.pop(); len(lines) == 0 {
				return res, e.deadErr()
			}
		}
		line := lines[0]
		lines = lines[1:]
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "P":
			kv := fields(f[1:])
			res.PromptTokens, _ = strconv.Atoi(kv["prompt"])
			res.CachedTokens, _ = strconv.Atoi(kv["cached"])
			us, _ := strconv.Atoi(kv["us"])
			res.Prefill = time.Duration(us) * time.Microsecond
			us, _ = strconv.Atoi(kv["wait"])
			res.Wait = time.Duration(us) * time.Microsecond
			res.Why, res.Lane, res.From = kv["why"], kv["lane"], kv["from"]
			res.Lanes, _ = strconv.Atoi(kv["lanes"])
			if onPrefill != nil {
				onPrefill(res)
			}
		case "T":
			if len(f) != 4 || cbErr != nil {
				continue // after a stop or an error, drain the rest
			}
			b, err := hex.DecodeString(f[3])
			if err != nil {
				return res, fmt.Errorf("engine: bad token line %q", line)
			}
			if res.First == 0 {
				res.First = time.Since(start)
			}
			if err := onToken(f[2] == "s", b); err != nil {
				cbErr = err
				cancel()
			}
		case "E":
			done = true
			if len(f) < 2 {
				return res, fmt.Errorf("engine: unexpected line %q", line)
			}
			res.Reason = f[1]
			kv := fields(f[2:])
			res.GenTokens, _ = strconv.Atoi(kv["gen"])
			res.ThinkTokens, _ = strconv.Atoi(kv["think"])
			us, _ := strconv.Atoi(kv["us"])
			res.Gen = time.Duration(us) * time.Microsecond
			us, _ = strconv.Atoi(kv["paused"])
			res.Paused = time.Duration(us) * time.Microsecond
			res.Free = kv["free"]
			if errors.Is(cbErr, ErrStop) {
				res.Reason = "stop"
				return res, nil
			}
			if cbErr != nil {
				return res, cbErr
			}
			if res.Reason == "cancel" && ctx.Err() != nil {
				return res, ctx.Err()
			}
			if res.Reason == "error" {
				return res, errors.New("engine: a GPU command failed or the model produced invalid logits (see the engine's log)")
			}
			return res, nil
		case "F":
			done = true
			return res, fmt.Errorf("engine rejected the request: %s", strings.TrimPrefix(line, "F "))
		default:
			return res, fmt.Errorf("engine: unexpected line %q", line)
		}
	}
}

func (e *Engine) deadErr() error {
	select {
	case <-e.dead:
		e.mu.Lock()
		defer e.mu.Unlock()
		return e.err
	case <-time.After(2 * time.Second):
		return errors.New("engine stopped responding")
	}
}

func fields(f []string) map[string]string {
	m := make(map[string]string, len(f))
	for _, kv := range f {
		if k, v, ok := strings.Cut(kv, "="); ok {
			m[k] = v
		}
	}
	return m
}

func ftoa(f float64) string { return strconv.FormatFloat(f, 'g', -1, 64) }
