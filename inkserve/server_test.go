package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// TestMain doubles as a fake engine: StartEngine runs this binary with INKSERVE_FAKE set.
func TestMain(m *testing.M) {
	if os.Getenv("INKSERVE_FAKE") == "" {
		os.Exit(m.Run())
	}
	in := bufio.NewReader(os.Stdin)
	fmt.Println("R ctx=1000 vocab=10 eos=1 lanes=3")
	var mu sync.Mutex
	stops := map[string]chan struct{}{}
	for {
		line, err := in.ReadString('\n')
		if err != nil {
			return
		}
		if id, ok := strings.CutPrefix(strings.TrimSpace(line), "X "); ok {
			mu.Lock()
			if c := stops[id]; c != nil {
				close(c)
				delete(stops, id)
			}
			mu.Unlock()
			continue
		}
		if !strings.HasPrefix(line, "G ") {
			continue
		}
		kv := fields(strings.Fields(line))
		n, _ := strconv.Atoi(kv["len"])
		b := make([]byte, n)
		_, _ = io.ReadFull(in, b)
		stop := make(chan struct{})
		mu.Lock()
		stops[kv["id"]] = stop
		mu.Unlock()
		if k, _ := strconv.Atoi(kv["n"]); k > 1 {
			go fakeReplyN(&mu, kv["id"], k)
			continue
		}
		go fakeReply(&mu, kv["id"], string(b), stop)
	}
}

func fakeReply(mu *sync.Mutex, id, body string, stop chan struct{}) {
	say := func(lines ...string) {
		mu.Lock()
		defer mu.Unlock()
		for _, l := range lines {
			fmt.Printf("@%s %s\n", id, l)
		}
	}
	if strings.Contains(body, "crash") {
		os.Exit(3)
	}
	if strings.Contains(body, "slow") {
		time.Sleep(300 * time.Millisecond)
	}
	if strings.Contains(body, "report") {
		say("P prompt=5 cached=3 us=20000 h=0 from=slot wait=1500000 why=opening lane=taken lanes=4", "T 5 s "+fmt.Sprintf("%x", tokText), "T 6 n 6869",
			"T 7 s "+fmt.Sprintf("%x", tokEnd), "E stop gen=3 think=0 us=30000 paused=250000 free=87")
		return
	}
	if strings.Contains(body, "toolong") {
		say("P prompt=2000 cached=0 us=0", "E context gen=0 think=0 us=0")
		return
	}
	say("P prompt=5 cached=0 us=1", "T 5 s "+fmt.Sprintf("%x", tokText), "T 6 n 6869")
	if i := strings.Index(body, "echo "); i >= 0 { // a reply of its own, token by token
		for range 200 {
			say("T 6 n " + fmt.Sprintf("%x", body[i+5:i+6]))
			time.Sleep(100 * time.Microsecond)
		}
	}
	if strings.Contains(body, "pause") {
		time.Sleep(300 * time.Millisecond)
	}
	if strings.Contains(body, "forever") {
		<-stop
		say("E cancel gen=1 think=0 us=1")
		return
	}
	if strings.Contains(body, "broken") {
		say("E error gen=1 think=0 us=1")
		return
	}
	say("T 7 s "+fmt.Sprintf("%x", tokEnd), "E stop gen=3 think=0 us=1")
}

// fakeReplyN: k samples, sample i answering \boxed{42} or \boxed{41} (odd i), with odd samples more confident at the end (the vote ignores it)
func fakeReplyN(mu *sync.Mutex, id string, k int) {
	mu.Lock()
	defer mu.Unlock()
	fmt.Printf("@%s P prompt=5 cached=0 us=1\n", id)
	for i := range k {
		ans := "42"
		tail := 0.5
		if i%2 == 1 {
			ans, tail = "41", 0.3
		}
		fmt.Printf("@%s t %d 5 s %x\n@%s t %d 6 n %x\n@%s t %d 7 s %x\n", id, i, tokText, id, i, "so \\boxed{"+ans+"}", id, i, tokEnd)
		fmt.Printf("@%s e %d stop gen=3 think=0 seed=%d ent_mean=0.2 ent_tail=%g ent_worst=0.9\n", id, i, 100+i, tail)
	}
	fmt.Printf("@%s E stop gen=%d think=0 us=1\n", id, 3*k)
}

func fakeEngine(t *testing.T) *Engine {
	t.Helper()
	exe, err := filepath.Abs(os.Args[0])
	if err != nil {
		t.Fatal(err)
	}
	if _, err := exec.LookPath(exe); err != nil {
		t.Skip(err)
	}
	e, err := StartEngine(exe, "m", "", 1000, []string{"INKSERVE_FAKE=1"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = e.Close() })
	return e
}

func TestLog(t *testing.T) {
	var buf strings.Builder
	s := &Server{Model: "m", Engine: fakeEngine(t), Log: log.New(&buf, "", 0), Defaults: Defaults{Effort: 0.2, Temperature: 1, TopP: 1}}
	for _, c := range []struct {
		body, want string
		code       int
	}{
		{`"report"}],"top_p":0.9,"top_k":40`, `^prompt=5 cached=3 prefill=0.02s gen=3 think=0 decode=100.0tok/s tools=0 total=\d+\.\ds ` +
			`open=1 queue=0.00s wait=1.50s why=opening first=\d+\.\d\ds paused=0.25s lane=taken lanes=4 from=slot free=87 temp=1 top_p=0.9 top_k=40 min_p=0 n=1 end=stop\n$`, 200},
		{`"broken"}]`, ` why=- first=\d+\.\d\ds paused=0.00s lane=- lanes=0 from=- free=- temp=1 top_p=1 top_k=0 min_p=0 n=1 end=error: engine: a GPU command`, 500},
		{`"toolong"}]`, ` gen=0 .* first=- .* end=context\n$`, 400},
	} {
		buf.Reset()
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":`+c.body+`}`)))
		if w.Code != c.code || !regexp.MustCompile(c.want).MatchString(buf.String()) {
			t.Errorf("%s: %d %q", c.body, w.Code, buf.String())
		}
	}

	// four at once in three lanes: the last one queues, and gives up
	e := s.Engine
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	up := make(chan bool)
	for range 3 {
		go func() {
			_, _ = e.Generate(ctx, "forever", GenParams{}, nil, func(sp bool, _ []byte) error {
				if sp {
					up <- true
				}
				return nil
			})
		}()
	}
	for range 3 {
		<-up
	}
	ctx4, cancel4 := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel4()
	res, err := e.Generate(ctx4, "x", GenParams{}, nil, func(bool, []byte) error { return nil })
	if !errors.Is(err, context.DeadlineExceeded) || res.Open != 4 || res.Queue < 90*time.Millisecond || res.First != 0 {
		t.Errorf("%v %+v", err, res)
	}
}

func TestInterleaved(t *testing.T) {
	e := fakeEngine(t)
	if e.Lanes != 3 {
		t.Fatalf("lanes %d", e.Lanes)
	}
	var wg sync.WaitGroup
	for _, c := range "abcdefgh" {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var got strings.Builder
			res, err := e.Generate(context.Background(), "echo "+string(c), GenParams{}, nil, func(sp bool, b []byte) error {
				if !sp {
					got.Write(b)
				}
				return nil
			})
			if want := "hi" + strings.Repeat(string(c), 200); err != nil || res.Reason != "stop" || got.String() != want {
				t.Errorf("%c: %v %v %q", c, err, res, got.String())
			}
		}()
	}
	wg.Wait()

	// a client that goes away stops only its own request; one that doesn't read holds up only itself
	ctx, cancel := context.WithCancel(context.Background())
	gone, stuck, release := make(chan error, 1), make(chan error, 1), make(chan struct{})
	go func() {
		_, err := e.Generate(ctx, "forever", GenParams{}, nil, func(bool, []byte) error { return nil })
		gone <- err
	}()
	go func() {
		_, err := e.Generate(context.Background(), "echo x", GenParams{}, nil, func(bool, []byte) error { <-release; return nil })
		stuck <- err
	}()
	for range 5 {
		if _, err := e.Generate(context.Background(), "x", GenParams{}, nil, func(bool, []byte) error { return nil }); err != nil {
			t.Error(err)
		}
	}
	cancel()
	if err := <-gone; !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	close(release)
	if err := <-stuck; err != nil {
		t.Error(err)
	}

	// when the engine dies, every call ends with an error
	for range 3 {
		go func() {
			_, err := e.Generate(context.Background(), "forever", GenParams{}, nil, func(bool, []byte) error { return nil })
			gone <- err
		}()
	}
	time.Sleep(50 * time.Millisecond)
	go func() {
		_, _ = e.Generate(context.Background(), "crash", GenParams{}, nil, func(bool, []byte) error { return nil })
	}()
	time.Sleep(50 * time.Millisecond)
	if len(e.slots) == 3 { // all lanes are taken: the crash request waits, so crash it from the pipe
		_ = e.write("G id=z len=5\ncrash")
	}
	for range 3 {
		select {
		case err := <-gone:
			if err == nil {
				t.Error("no error from a dead engine")
			}
		case <-time.After(5 * time.Second):
			t.Fatal("a call hangs after the engine died")
		}
	}
}

func fakeServer(t *testing.T) *httptest.Server {
	t.Helper()
	e := fakeEngine(t)
	s := &Server{Model: "m", Engine: e, Log: log.New(io.Discard, "", 0), Defaults: Defaults{Effort: 0.2, Temperature: 1}}
	hs := httptest.NewServer(s.Handler())
	t.Cleanup(hs.Close)
	return hs
}

func TestStreamKeepAlive(t *testing.T) {
	defer func(d time.Duration) { keepAlive = d }(keepAlive)
	keepAlive = 50 * time.Millisecond
	hs := fakeServer(t)
	stream := func(content string) (int, string) {
		r, err := http.Post(hs.URL+"/v1/chat/completions", "application/json",
			strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"`+content+`"}]}`))
		if err != nil {
			t.Fatal(err)
		}
		defer r.Body.Close()
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatal(err)
		}
		return r.StatusCode, string(b)
	}
	const ping = ": keep-alive\n\n"
	for _, c := range []struct {
		name, content, first, last string
		pings                      bool
	}{
		{"quick", "x", "data: {", "data: [DONE]\n\n", false},
		{"waits for its prompt", "slow", ping, "data: [DONE]\n\n", true},
		{"pauses in the reply", "pause", "data: {", "data: [DONE]\n\n", true},
		{"fails after keep-alives", "slow broken", ping, "", true},
		{"is too long after keep-alives", "slow toolong", ping, "", true},
	} {
		code, body := stream(c.content)
		if code != 200 || !strings.HasPrefix(body, c.first) || !strings.HasSuffix(body, c.last) || (strings.Count(body, ping) >= 2) != c.pings {
			t.Errorf("%s: status %d\n%s", c.name, code, body)
		}
		if strings.Contains(c.content, " ") != strings.Contains(body, `data: {"error":`) {
			t.Errorf("%s: error event\n%s", c.name, body)
		}
		for _, l := range strings.Split(strings.TrimSuffix(body, "\n\n"), "\n\n") {
			if l+"\n\n" != ping && (!strings.HasPrefix(l, "data: ") || strings.Contains(l, "\n")) {
				t.Errorf("%s: broken event %q", c.name, l)
			}
		}
	}
	if code, body := stream("toolong"); code != 400 || !strings.Contains(body, "context_length_exceeded") {
		t.Errorf("an error before any keep-alive keeps its status: %d %s", code, body)
	}
}

func TestKeepAlivesStop(t *testing.T) {
	defer func(d time.Duration) { keepAlive = d }(keepAlive)
	keepAlive = time.Millisecond
	for i := 0; i < 50; i++ {
		var n, stopped atomic.Int32
		stop := keepAlives(func() time.Duration { return time.Hour }, func() {
			time.Sleep(2 * time.Millisecond) // so that some stop comes while a ping runs
			if stopped.Load() != 0 {
				t.Error("ping after stop")
			}
			n.Add(1)
		})
		time.Sleep(3 * time.Millisecond)
		stop()
		stopped.Store(1)
		stop()
		if i == 49 && n.Load() == 0 {
			t.Error("no pings")
		}
	}
	time.Sleep(5 * time.Millisecond)
}

func TestChatN(t *testing.T) {
	var logged strings.Builder
	s := &Server{Model: "m", Engine: fakeEngine(t), Log: log.New(&logged, "", 0), Defaults: Defaults{Effort: 0.2, Temperature: 1, TopP: 1}}
	post := func(extra string) (int, map[string]any) {
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"messages":[{"role":"user","content":"hi"}]`+extra+`}`)))
		var out map[string]any
		_ = json.Unmarshal(w.Body.Bytes(), &out)
		return w.Code, out
	}
	code, out := post(`,"n":3,"vote":"boxed"`)
	if code != 200 {
		t.Fatalf("n=3: %d %v", code, out)
	}
	choices := out["choices"].([]any)
	if len(choices) != 3 {
		t.Fatalf("%d choices", len(choices))
	}
	for i, c := range choices {
		c := c.(map[string]any)
		content := c["message"].(map[string]any)["content"].(string)
		want := "42"
		if i == 1 {
			want = "41"
		}
		conf := c["confidence"].(map[string]any)
		if int(c["index"].(float64)) != i || !strings.Contains(content, want) || int(conf["seed"].(float64)) != 100+i || c["finish_reason"] != "stop" {
			t.Errorf("choice %d: %v", i, c)
		}
	}
	if !regexp.MustCompile(` gen=9 .* n=3 end=stop\n$`).MatchString(logged.String()) {
		t.Errorf("log: %q", logged.String())
	}
	vote := out["vote"].(map[string]any)
	if vote["answer"] != "42" || int(vote["choice"].(float64)) != 0 {
		t.Errorf("vote: %v", vote)
	}
	if u := out["usage"].(map[string]any); int(u["completion_tokens"].(float64)) != 9 {
		t.Errorf("usage: %v", u)
	}
	for _, bad := range []string{`,"n":9`, `,"n":0`, `,"n":2,"top_k":40`, `,"n":2,"stream":true`, `,"n":2,"vote":"sum"`} {
		if code, _ := post(bad); code != 400 {
			t.Errorf("%s: %d, want 400", bad, code)
		}
	}
	for _, c := range []struct {
		in   []string
		want any
	}{{[]string{"7", "", "9", "9", "7"}, "7"}, {[]string{"", "5", "6", "6"}, "6"}, {[]string{"", ""}, nil}} {
		if v := voteBoxed(c.in); v["answer"] != c.want {
			t.Errorf("voteBoxed(%q): %v, want %v", c.in, v, c.want)
		}
	}
	if b := lastBoxed(`a \boxed{1} b \boxed{\frac{1}{2}} c`); b != `\frac{1}{2}` {
		t.Errorf("lastBoxed: %q", b)
	}
}
