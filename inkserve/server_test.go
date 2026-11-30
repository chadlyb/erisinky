package main

import (
	"bufio"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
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
	fmt.Println("R ctx=1000 vocab=10 eos=1")
	for {
		line, err := in.ReadString('\n')
		if err != nil {
			return
		}
		if !strings.HasPrefix(line, "G ") {
			continue
		}
		var n int
		fmt.Sscanf(line[strings.Index(line, "len="):], "len=%d", &n)
		body := make([]byte, n)
		_, _ = io.ReadFull(in, body)
		if strings.Contains(string(body), "slow") {
			time.Sleep(300 * time.Millisecond)
		}
		if strings.Contains(string(body), "toolong") {
			fmt.Println("P prompt=2000 cached=0 us=0\nE context gen=0 think=0 us=0")
			continue
		}
		fmt.Println("P prompt=5 cached=0 us=1\nT 5 s " + fmt.Sprintf("%x", tokText) + "\nT 6 n 6869")
		if strings.Contains(string(body), "pause") {
			time.Sleep(300 * time.Millisecond)
		}
		if strings.Contains(string(body), "broken") {
			fmt.Println("E error gen=1 think=0 us=1")
			continue
		}
		fmt.Println("T 7 s " + fmt.Sprintf("%x", tokEnd) + "\nE stop gen=3 think=0 us=1")
	}
}

func fakeServer(t *testing.T) *httptest.Server {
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
