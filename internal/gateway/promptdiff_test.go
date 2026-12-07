package gateway

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/access"
	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/settings"
)

type promptDiffCapture struct {
	mu     sync.Mutex
	bodies [][]byte
	paths  []string
}

func (c *promptDiffCapture) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	b, _ := io.ReadAll(r.Body)
	c.mu.Lock()
	c.bodies = append(c.bodies, b)
	c.paths = append(c.paths, r.URL.Path)
	c.mu.Unlock()
	w.Header().Set("Content-Type", "text/event-stream")
	io.WriteString(w, "data: [DONE]\n\n")
}

func promptDiffFixture(t *testing.T) (*Server, provider.Provider, *promptDiffCapture) {
	t.Helper()
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	capture := &promptDiffCapture{}
	up := httptest.NewServer(capture)
	t.Cleanup(up.Close)
	return New(), provider.Provider{
		ID:     "relay",
		Name:   "Relay",
		Key:    "provider-auth-secret",
		Models: []string{"m1"},
		Chat:   up.URL + "/v1",
	}, capture
}

func promptDiffContext(routeID int64) context.Context {
	f := &inflight{}
	f.route.Store(&Route{ID: routeID})
	ctx := context.WithValue(context.Background(), inflightKey{}, f)
	return context.WithValue(ctx, promptDiffCallerKey{}, promptDiffCaller{keyID: "test-caller", allow: true})
}

func promptDiffCallerContext(routeID int64, keyID, session string) (context.Context, http.Header) {
	f := &inflight{}
	f.route.Store(&Route{ID: routeID})
	r := httptest.NewRequest(http.MethodPost, "http://127.0.0.1/v1/chat/completions", nil).WithContext(
		context.WithValue(context.Background(), inflightKey{}, f),
	)
	r.RemoteAddr = "127.0.0.1:5000"
	if keyID != "" {
		r = r.WithContext(access.WithIdentity(r.Context(), access.Identity{KeyID: keyID}))
	}
	in := http.Header{}
	if session != "" {
		in.Set("X-Magpie-Session", session)
	}
	return withPromptDiffCaller(r.Context()), in
}

func promptDiffForward(t *testing.T, s *Server, p provider.Provider, routeID int64, body string) {
	t.Helper()
	in := http.Header{"X-Magpie-Session": {"session-1"}}
	res, err := s.forwardOnce(promptDiffContext(routeID), p, provider.Chat, "/v1/chat/completions", []byte(body), in)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
}

func TestPromptDiffDefaultIsContentFreeAndCountsActualWire(t *testing.T) {
	s, p, capture := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"m1","prompt_cache_key":"cache-secret","tools":[{"type":"function","function":{"name":"lookup","description":"tool-secret","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"message-secret"}]}`
	in := http.Header{
		"X-Magpie-Session": {"session-1"},
		"Authorization":    {"Bearer auth-header-secret"},
		"x-api-key":        {"api-key-header-secret"},
	}
	res, err := s.forwardOnce(promptDiffContext(41), p, provider.Chat, "/v1/chat/completions", []byte(body), in)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	reports := s.takePromptDiffs(41)
	if len(reports) != 1 {
		t.Fatalf("reports = %d", len(reports))
	}
	got := reports[0]
	if got.Protocol != provider.Chat || got.Model != "m1" || got.TotalBytes == 0 || got.Structure != "not-compared" {
		t.Fatalf("basic summary = %+v", got)
	}
	if !got.PromptCacheKeyPresent || got.FirstDifference != -1 || got.ByteLCPExact {
		t.Fatalf("presence/difference = %+v", got)
	}
	if got.SystemFingerprint != "" || got.ToolsFingerprint != "" || got.MessagesFingerprint != "" ||
		got.PromptCacheKeyFingerprint != "" || got.SystemBytes != 0 || got.ToolsBytes != 0 || got.MessagesBytes != 0 {
		t.Fatalf("default retained content-derived detail: %+v", got)
	}
	data, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{
		"cache-secret", "tool-secret", "message-secret", "provider-auth-secret",
		"auth-header-secret", "api-key-header-secret",
	} {
		if strings.Contains(string(data), secret) {
			t.Fatalf("report leaked %q: %s", secret, data)
		}
	}
	if len(capture.bodies) != 1 || !strings.Contains(string(capture.bodies[0]), "message-secret") ||
		!strings.Contains(string(capture.bodies[0]), "cache-secret") {
		t.Fatalf("fixture did not receive the final body: %q", capture.bodies)
	}
}

func TestPromptDiffKeepsWireModelMovedIntoURL(t *testing.T) {
	s, p, capture := promptDiffFixture(t)
	geminiBase := strings.TrimSuffix(p.Chat, "/v1")
	p.Chat = ""
	p.Gemini = geminiBase
	if err := settings.Save(settings.Settings{}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"m1","contents":[{"role":"user","parts":[{"text":"private prompt"}]}]}`
	in := http.Header{"X-Magpie-Session": {"session-1"}}
	res, err := s.forwardOnce(promptDiffContext(46), p, provider.Gemini, "/v1beta/models/m1:streamGenerateContent?alt=sse", []byte(body), in)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	reports := s.takePromptDiffs(46)
	if len(reports) != 1 || reports[0].Model != "m1" || reports[0].Protocol != provider.Gemini {
		t.Fatalf("reports = %+v", reports)
	}
	if len(capture.bodies) != 1 || strings.Contains(string(capture.bodies[0]), `"model"`) {
		t.Fatalf("Gemini body did not move its model into the URL: %q", capture.bodies)
	}
}

func TestPromptDiffCountsEveryFinalRetry(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	capture := &promptDiffCapture{}
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		capture.mu.Lock()
		capture.bodies = append(capture.bodies, b)
		capture.paths = append(capture.paths, r.URL.Path)
		capture.mu.Unlock()
		if r.Header.Get("x-api-key") != "" && r.Header.Get("Authorization") != "" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			io.WriteString(w, `{"error":"x-api-key and Authorization cannot both be sent"}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, "data: [DONE]\n\n")
	}))
	t.Cleanup(up.Close)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	s := New()
	p := provider.Provider{ID: "relay", Name: "Relay", Key: "provider-auth-secret", Models: []string{"m1"}, Anthropic: up.URL}
	body := `{"model":"m1","messages":[{"role":"user","content":"private retry prompt"}]}`
	res, err := s.forwardOnce(promptDiffContext(47), p, provider.Anthropic, "/v1/messages", []byte(body), http.Header{
		"X-Magpie-Session": {"session-1"},
	})
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	capture.mu.Lock()
	paths := append([]string(nil), capture.paths...)
	capture.mu.Unlock()
	if len(paths) != 2 || paths[0] != "/v1/messages" || paths[1] != "/v1/messages" {
		t.Fatalf("paths = %v", paths)
	}
	reports := s.takePromptDiffs(47)
	if len(reports) != 2 {
		t.Fatalf("reports = %d, want one for each final provider request", len(reports))
	}
	if reports[1].Against != 1 || !reports[1].ByteLCPExact ||
		reports[1].ByteLCP != len(body) || reports[1].FirstDifference != -1 {
		t.Fatalf("retry diff = %+v", reports[1])
	}
}

func TestPromptDiffObservesAsSentFinalBody(t *testing.T) {
	s, p, capture := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	body := `{"model":"m1","system":"private system","messages":[{"role":"user","content":"private prompt"}]}`
	in := http.Header{
		"X-Magpie-Session": {"session-1"},
		"Authorization":    {"Bearer auth-header-secret"},
	}
	res, err := s.forwardAsSent(promptDiffContext(48), p, provider.Chat, "/chat/completions", []byte(body), in)
	if err != nil {
		t.Fatal(err)
	}
	res.Body.Close()
	reports := s.takePromptDiffs(48)
	if len(reports) != 1 {
		t.Fatalf("reports = %d", len(reports))
	}
	got := reports[0]
	if got.TotalBytes != len(body) || got.Encoding != "identity" || got.Structure != "captured" {
		t.Fatalf("as-sent summary = %+v", got)
	}
	if len(capture.bodies) != 1 || string(capture.bodies[0]) != body {
		t.Fatalf("as-sent body = %q", capture.bodies)
	}
	data, err := json.Marshal(got)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"private system", "private prompt", "auth-header-secret"} {
		if strings.Contains(string(data), secret) {
			t.Fatalf("as-sent summary leaked %q: %s", secret, data)
		}
	}
}

func TestPromptDiffSameProviderSearchContinuation(t *testing.T) {
	s, p, capture := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	first := `{"model":"m1","prompt_cache_key":"cache-secret","system":"system-secret","tools":[{"type":"function","function":{"name":"search","description":"tool-secret","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"find release notes"}]}`
	second := `{"model":"m1","prompt_cache_key":"cache-secret","system":"system-secret","tools":[{"type":"function","function":{"name":"search","description":"tool-secret","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"find release notes"},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"search","arguments":"search-secret"}}]},{"role":"tool","tool_call_id":"call_1","content":"result-secret"}]}`
	promptDiffForward(t, s, p, 42, first)
	promptDiffForward(t, s, p, 42, second)
	reports := s.takePromptDiffs(42)
	if len(reports) != 2 {
		t.Fatalf("reports = %d, want 2", len(reports))
	}
	if reports[0].Against != 0 || reports[0].ByteLCPExact || reports[0].Structure != "captured" {
		t.Fatalf("first report compared without a baseline: %+v", reports[0])
	}
	got := reports[1]
	if got.Against != 1 || got.Structure != "compared" || !got.ByteLCPExact || got.ByteLCPLowerBound {
		t.Fatalf("second report = %+v", got)
	}
	if got.FirstDifferenceField != "messages" || got.FirstDifferenceMessage != 2 {
		t.Fatalf("first difference = field %q message %d", got.FirstDifferenceField, got.FirstDifferenceMessage)
	}
	if got.ByteLCP >= got.TotalBytes || got.FirstDifference < 0 {
		t.Fatalf("byte difference = %+v", got)
	}
	if len(capture.bodies) != 2 {
		t.Fatalf("provider calls = %d", len(capture.bodies))
	}
	data, err := json.Marshal(reports)
	if err != nil {
		t.Fatal(err)
	}
	for _, secret := range []string{"cache-secret", "system-secret", "tool-secret", "search-secret", "result-secret", "provider-auth-secret"} {
		if strings.Contains(string(data), secret) {
			t.Fatalf("reports leaked %q: %s", secret, data)
		}
	}
	if got.SystemFingerprint == "" || got.ToolsFingerprint == "" || got.MessagesFingerprint == "" || got.PromptCacheKeyFingerprint == "" {
		t.Fatalf("missing keyed fingerprints: %+v", got)
	}
}

func TestPromptDiffTruncationIsLowerBound(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	prefix := `{"model":"m1","messages":[{"role":"user","content":"`
	suffix := `"}]}`
	body := prefix + strings.Repeat("x", promptDiffSnapshotBytes+128) + suffix
	promptDiffForward(t, s, p, 43, body)
	promptDiffForward(t, s, p, 43, body)
	reports := s.takePromptDiffs(43)
	if len(reports) != 2 {
		t.Fatalf("reports = %d", len(reports))
	}
	got := reports[1]
	if got.Structure != "bounded" || got.ByteLCP != promptDiffSnapshotBytes ||
		got.ByteLCPExact || !got.ByteLCPLowerBound || got.FirstDifference != -1 {
		t.Fatalf("truncated comparison claimed exactness: %+v", got)
	}
}

func TestPromptDiffCompletePrefixIsExact(t *testing.T) {
	var got PromptDiffSummary
	promptDiffCompare(
		promptDiffSnapshot{body: []byte("abc"), wireBytes: 3},
		promptDiffSnapshot{body: []byte("abcdef"), wireBytes: 6},
		&got,
	)
	if got.ByteLCP != 3 || !got.ByteLCPExact || got.ByteLCPLowerBound || got.FirstDifference != 3 {
		t.Fatalf("complete prefix = %+v", got)
	}
}

func TestPromptDiffNamesChangedFieldsWithoutValues(t *testing.T) {
	for _, tc := range []struct {
		name       string
		first      string
		second     string
		wantField  string
		wantSystem bool
		wantTools  bool
		wantKey    bool
	}{
		{
			name:       "system",
			first:      `{"model":"m1","system":"private-system-a","messages":[{"role":"user","content":"same"}]}`,
			second:     `{"model":"m1","system":"private-system-b","messages":[{"role":"user","content":"same"}]}`,
			wantField:  "system",
			wantSystem: true,
		},
		{
			name:      "tools",
			first:     `{"model":"m1","tools":[{"type":"function","function":{"name":"private-tool-a","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"same"}]}`,
			second:    `{"model":"m1","tools":[{"type":"function","function":{"name":"private-tool-b","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"same"}]}`,
			wantField: "tools",
			wantTools: true,
		},
		{
			name:      "cache key",
			first:     `{"model":"m1","prompt_cache_key":"private-cache-a","messages":[{"role":"user","content":"same"}]}`,
			second:    `{"model":"m1","prompt_cache_key":"private-cache-b","messages":[{"role":"user","content":"same"}]}`,
			wantField: "prompt_cache_key",
			wantKey:   true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, p, _ := promptDiffFixture(t)
			if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
				t.Fatal(err)
			}
			promptDiffForward(t, s, p, 45, tc.first)
			promptDiffForward(t, s, p, 45, tc.second)
			reports := s.takePromptDiffs(45)
			if len(reports) != 2 {
				t.Fatalf("reports = %d", len(reports))
			}
			got := reports[1]
			if got.FirstDifferenceField != tc.wantField {
				t.Fatalf("first field = %q, want %q: %+v", got.FirstDifferenceField, tc.wantField, got)
			}
			if tc.wantSystem && got.SystemFingerprint == "" {
				t.Fatalf("system fingerprint missing: %+v", got)
			}
			if tc.wantTools && got.ToolsFingerprint == "" {
				t.Fatalf("tools fingerprint missing: %+v", got)
			}
			if tc.wantKey && got.PromptCacheKeyFingerprint == "" {
				t.Fatalf("cache-key fingerprint missing: %+v", got)
			}
			data, err := json.Marshal(got)
			if err != nil {
				t.Fatal(err)
			}
			for _, value := range []string{"private-system-a", "private-system-b", "private-tool-a", "private-tool-b", "private-cache-a", "private-cache-b"} {
				if strings.Contains(string(data), value) {
					t.Fatalf("summary leaked %q: %s", value, data)
				}
			}
		})
	}
}

func TestPromptDiffSettingsFailClosedAndLifecycle(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	if promptDiffDetailsEnabled() {
		t.Fatal("detailed mode is on by default")
	}
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	if !promptDiffDetailsEnabled() {
		t.Fatal("detailed opt-in did not turn on")
	}
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true, HideRequestText: true}); err != nil {
		t.Fatal(err)
	}
	if promptDiffDetailsEnabled() {
		t.Fatal("Show request content off did not override detailed mode")
	}
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	if err := os.MkdirAll(filepath.Dir(settings.Path()), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(settings.Path(), []byte(`{"promptDiffDetailed":true`), 0o600); err != nil {
		t.Fatal(err)
	}
	if promptDiffDetailsEnabled() {
		t.Fatal("unreadable settings enabled detailed mode")
	}

	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	promptDiffForward(t, s, p, 44, `{"model":"m1","messages":[{"role":"user","content":"secret"}]}`)
	s.promptDiff.mu.Lock()
	retained := len(s.promptDiff.previous)
	s.promptDiff.mu.Unlock()
	if retained != 1 {
		t.Fatalf("retained previous bodies = %d", retained)
	}
	s.forgetRequestText()
	s.promptDiff.mu.Lock()
	retained = len(s.promptDiff.previous)
	s.promptDiff.mu.Unlock()
	if retained != 0 {
		t.Fatalf("privacy cleanup retained %d bodies", retained)
	}
}

func TestPromptDiffSettingsSaveDropsRetainedBodiesWithoutRequest(t *testing.T) {
	for _, tc := range []struct {
		name string
		off  settings.Settings
	}{
		{name: "detailed mode off"},
		{name: "request content hidden", off: settings.Settings{PromptDiffDetailed: true, HideRequestText: true}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, p, capture := promptDiffFixture(t)
			if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
				t.Fatal(err)
			}
			promptDiffForward(t, s, p, 51, `{"model":"m1","messages":[{"role":"user","content":"private"}]}`)
			s.promptDiff.mu.Lock()
			retained, timer := len(s.promptDiff.previous), s.promptDiff.timer
			s.promptDiff.mu.Unlock()
			if retained != 1 || timer == nil || !s.promptDiff.hasBodies.Load() {
				t.Fatalf("before save: retained=%d timer=%v has bodies=%v", retained, timer, s.promptDiff.hasBodies.Load())
			}

			stop := settings.OnSave(s.promptDiffSettingsSaved)
			defer stop()
			if err := settings.Save(tc.off); err != nil {
				t.Fatal(err)
			}

			s.promptDiff.mu.Lock()
			retained, timer, detailed := len(s.promptDiff.previous), s.promptDiff.timer, s.promptDiff.detailed
			s.promptDiff.mu.Unlock()
			if retained != 0 || timer != nil || detailed || s.promptDiff.hasBodies.Load() {
				t.Fatalf("after save without another request: retained=%d timer=%v detailed=%v has bodies=%v",
					retained, timer, detailed, s.promptDiff.hasBodies.Load())
			}
			capture.mu.Lock()
			calls := len(capture.bodies)
			capture.mu.Unlock()
			if calls != 1 {
				t.Fatalf("provider calls = %d, want the one that filled the retained body", calls)
			}
		})
	}
}

func TestPromptDiffSettingsFileChangeDropsRetainedBodiesWithoutRequest(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	promptDiffForward(t, s, p, 52, `{"model":"m1","messages":[{"role":"user","content":"private"}]}`)
	s.promptDiff.mu.Lock()
	retained := len(s.promptDiff.previous)
	s.promptDiff.mu.Unlock()
	if retained != 1 {
		t.Fatalf("retained previous bodies = %d", retained)
	}

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.followPromptDiffSettings(ctx)
	}()
	defer func() {
		cancel()
		<-done
	}()
	if err := settings.Save(settings.Settings{}); err != nil {
		t.Fatal(err)
	}
	for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(5 * time.Millisecond) {
		s.promptDiff.mu.Lock()
		retained, timer := len(s.promptDiff.previous), s.promptDiff.timer
		s.promptDiff.mu.Unlock()
		if retained == 0 && timer == nil && !s.promptDiff.hasBodies.Load() {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("after the settings file changed without another request: retained=%d timer=%v has bodies=%v",
				retained, timer, s.promptDiff.hasBodies.Load())
		}
	}
}

func TestPromptDiffDetailedStaysLocal(t *testing.T) {
	cur := settings.Settings{PromptDiffDetailed: true}
	var synced settings.Settings
	synced.KeepOwn(cur)
	if !synced.PromptDiffDetailed {
		t.Fatal("KeepOwn dropped this computer's detailed setting")
	}
	var other settings.Settings
	other.PromptDiffDetailed = true
	var restored settings.Settings
	restored.KeepOwn(settings.Settings{})
	if restored.PromptDiffDetailed {
		t.Fatal("a synced or restored setting turned detailed mode on")
	}
}

func TestPromptDiffCallerEligibilityFailsClosed(t *testing.T) {
	for _, tc := range []struct {
		name       string
		remoteAddr string
		keyID      string
		forwarded  bool
		want       bool
	}{
		{name: "loopback without identity", remoteAddr: "127.0.0.1:5000"},
		{name: "authenticated remote", remoteAddr: "192.168.1.9:5000", keyID: "friend", want: true},
		{name: "authenticated forwarded", remoteAddr: "127.0.0.1:5000", keyID: "friend", forwarded: true, want: true},
		{name: "authenticated loopback", remoteAddr: "127.0.0.1:5000", keyID: "owner", want: true},
		{name: "remote without identity", remoteAddr: "192.168.1.9:5000"},
		{name: "forwarded loopback without identity", remoteAddr: "127.0.0.1:5000", forwarded: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := httptest.NewRequest("POST", "http://magpie.test/v1/chat/completions", nil)
			r.RemoteAddr = tc.remoteAddr
			if tc.keyID != "" {
				r = r.WithContext(access.WithIdentity(r.Context(), access.Identity{KeyID: tc.keyID}))
			}
			if tc.forwarded {
				r.Header.Set("X-Forwarded-For", "203.0.113.9")
			}
			got, _ := withPromptDiffCaller(r.Context()).Value(promptDiffCallerKey{}).(promptDiffCaller)
			if got.allow != tc.want || got.keyID != tc.keyID {
				t.Fatalf("caller = %+v, want allow=%v key=%q", got, tc.want, tc.keyID)
			}
		})
	}
}

// An unkeyed local client, including native Codex, gets the content-free
// per-dispatch totals. Detailed bodies fail closed, so two requests without
// a session or key cannot form a shared baseline from the same opening.
func TestPromptDiffUnkeyedLocalStateStaysContentFree(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	firstBody := `{"model":"m1","system":"unkeyed-secret-a","messages":[{"role":"user","content":"same opening"}]}`
	secondBody := `{"model":"m1","system":"unkeyed-secret-b","messages":[{"role":"user","content":"same opening"}]}`
	for _, body := range []string{firstBody, secondBody} {
		ctx, in := promptDiffCallerContext(60, "", "")
		res, err := s.forwardOnce(ctx, p, provider.Chat, "/v1/chat/completions", []byte(body), in)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
	}
	reports := s.takePromptDiffs(60)
	if len(reports) != 2 {
		t.Fatalf("reports = %d, want two content-free dispatches", len(reports))
	}
	for i, got := range reports {
		if got.TotalBytes == 0 || got.Structure != "not-compared" || got.Against != 0 || got.FirstDifference != -1 {
			t.Fatalf("report %d retained detailed state: %+v", i+1, got)
		}
		if got.SystemBytes != 0 || got.SystemFingerprint != "" || got.ToolsBytes != 0 ||
			got.ToolsFingerprint != "" || got.MessagesBytes != 0 || got.MessagesFingerprint != "" {
			t.Fatalf("report %d retained content detail: %+v", i+1, got)
		}
	}
	s.promptDiff.mu.Lock()
	retained := len(s.promptDiff.previous)
	s.promptDiff.mu.Unlock()
	if retained != 0 || s.promptDiff.hasBodies.Load() {
		t.Fatalf("unkeyed local requests retained previous=%d bodies=%v", retained, s.promptDiff.hasBodies.Load())
	}
}

func TestPromptDiffUnkeyedRequestKeepsKeyedBaseline(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	requests := []struct {
		keyID string
		body  string
	}{
		{
			keyID: "caller-a",
			body:  `{"model":"m1","system":"keyed-secret-a","messages":[{"role":"user","content":"same opening"}]}`,
		},
		{
			body: `{"model":"m1","system":"unkeyed-secret","messages":[{"role":"user","content":"same opening"}]}`,
		},
		{
			keyID: "caller-a",
			body:  `{"model":"m1","system":"keyed-secret-b","messages":[{"role":"user","content":"same opening"}]}`,
		},
	}
	for _, request := range requests {
		ctx, in := promptDiffCallerContext(62, request.keyID, "session-a")
		res, err := s.forwardOnce(ctx, p, provider.Chat, "/v1/chat/completions", []byte(request.body), in)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
	}
	reports := s.takePromptDiffs(62)
	if len(reports) != len(requests) {
		t.Fatalf("reports = %d, want %d", len(reports), len(requests))
	}
	if got := reports[1]; got.Structure != "not-compared" || got.Against != 0 ||
		got.SystemBytes != 0 || got.SystemFingerprint != "" ||
		got.ToolsBytes != 0 || got.ToolsFingerprint != "" ||
		got.MessagesBytes != 0 || got.MessagesFingerprint != "" {
		t.Fatalf("unkeyed request retained or compared content: %+v", got)
	}
	if got := reports[2]; got.Structure != "compared" || got.Against != 1 || got.FirstDifferenceField != "system" {
		t.Fatalf("keyed request after an unkeyed one did not compare with its baseline: %+v", got)
	}
}

func TestPromptDiffUnkeyedRequestPurgesDisabledDetails(t *testing.T) {
	for _, tc := range []struct {
		name    string
		disable func(*testing.T)
	}{
		{
			name: "setting off",
			disable: func(t *testing.T) {
				t.Helper()
				if err := settings.Save(settings.Settings{}); err != nil {
					t.Fatal(err)
				}
			},
		},
		{
			name: "setting unreadable",
			disable: func(t *testing.T) {
				t.Helper()
				if err := os.WriteFile(settings.Path(), []byte(`{"promptDiffDetailed":`), 0o600); err != nil {
					t.Fatal(err)
				}
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s, p, _ := promptDiffFixture(t)
			if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
				t.Fatal(err)
			}
			body := `{"model":"m1","messages":[{"role":"user","content":"private"}]}`
			promptDiffForward(t, s, p, 63, body)
			s.promptDiff.mu.Lock()
			retained := len(s.promptDiff.previous)
			s.promptDiff.mu.Unlock()
			if retained != 1 || !s.promptDiff.hasBodies.Load() {
				t.Fatalf("before disabling: retained=%d has bodies=%v", retained, s.promptDiff.hasBodies.Load())
			}

			tc.disable(t)
			ctx, in := promptDiffCallerContext(63, "", "session-1")
			res, err := s.forwardOnce(ctx, p, provider.Chat, "/v1/chat/completions", []byte(body), in)
			if err != nil {
				t.Fatal(err)
			}
			res.Body.Close()

			s.promptDiff.mu.Lock()
			retained, timer, detailed := len(s.promptDiff.previous), s.promptDiff.timer, s.promptDiff.detailed
			s.promptDiff.mu.Unlock()
			if retained != 0 || timer != nil || detailed || s.promptDiff.hasBodies.Load() {
				t.Fatalf("after unkeyed request: retained=%d timer=%v detailed=%v has bodies=%v",
					retained, timer, detailed, s.promptDiff.hasBodies.Load())
			}
			reports := s.takePromptDiffs(63)
			if len(reports) != 2 || reports[1].Structure != "not-compared" ||
				reports[1].SystemFingerprint != "" || reports[1].MessagesFingerprint != "" {
				t.Fatalf("unkeyed request after disabling = %+v", reports)
			}
		})
	}
}

// Authenticated requests are still eligible, while two sessions with the
// same caller and opening never become each other's detailed baseline.
func TestPromptDiffAuthenticatedSessionsStayApart(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	for i, session := range []string{"session-a", "session-b"} {
		body := `{"model":"m1","system":"session-secret-` + strconv.Itoa(i+1) + `","messages":[{"role":"user","content":"same opening"}]}`
		ctx, in := promptDiffCallerContext(61, "caller-a", session)
		res, err := s.forwardOnce(ctx, p, provider.Chat, "/v1/chat/completions", []byte(body), in)
		if err != nil {
			t.Fatal(err)
		}
		res.Body.Close()
	}
	reports := s.takePromptDiffs(61)
	if len(reports) != 2 {
		t.Fatalf("reports = %d, want two", len(reports))
	}
	for i, got := range reports {
		if got.Structure != "captured" || got.Against != 0 || got.ByteLCP != 0 || got.FirstDifferenceField != "" {
			t.Fatalf("session %d used another session's baseline: %+v", i+1, got)
		}
	}
	s.promptDiff.mu.Lock()
	retained := len(s.promptDiff.previous)
	s.promptDiff.mu.Unlock()
	if retained != 2 {
		t.Fatalf("retained previous bodies = %d, want one per authenticated session", retained)
	}
}

func TestPromptDiffScopeSeparatesSessionTargetAndProtocol(t *testing.T) {
	in := http.Header{"X-Magpie-Session": {"session-1"}}
	body := []byte(`{"model":"m1","messages":[{"role":"user","content":"same"}]}`)
	p := provider.Provider{ID: "relay", Key: "key-a", Chat: "https://relay.example/v1", Anthropic: "https://relay.example"}
	want := promptDiffScope("caller-a", in, body, p, provider.Chat, "m1")
	if want == "" || promptDiffScope("caller-a", in, body, p, provider.Chat, "m1") != want {
		t.Fatal("scope is not stable")
	}
	otherSession := http.Header{"X-Magpie-Session": {"session-2"}}
	otherTarget := p
	otherTarget.ID = "other-relay"
	otherAccount := p
	otherAccount.Key = "key-b"
	otherBase := p
	otherBase.Chat = "https://relay.example/other/v1"
	for name, got := range map[string]string{
		"caller":   promptDiffScope("caller-b", in, body, p, provider.Chat, "m1"),
		"session":  promptDiffScope("caller-a", otherSession, body, p, provider.Chat, "m1"),
		"target":   promptDiffScope("caller-a", in, body, otherTarget, provider.Chat, "m1"),
		"account":  promptDiffScope("caller-a", in, body, otherAccount, provider.Chat, "m1"),
		"base":     promptDiffScope("caller-a", in, body, otherBase, provider.Chat, "m1"),
		"model":    promptDiffScope("caller-a", in, body, p, provider.Chat, "m2"),
		"protocol": promptDiffScope("caller-a", in, body, p, provider.Anthropic, "m1"),
	} {
		if got == want || got == "" {
			t.Fatalf("%s scope = %q, want distinct from %q", name, got, want)
		}
	}
}

func TestPromptDiffIdleTTLExpiresWithoutAnotherRequest(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	s.promptDiff.ttl = 20 * time.Millisecond
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	promptDiffForward(t, s, p, 50, `{"model":"m1","messages":[{"role":"user","content":"private"}]}`)
	s.promptDiff.mu.Lock()
	retained, timer := len(s.promptDiff.previous), s.promptDiff.timer
	s.promptDiff.mu.Unlock()
	if retained != 1 || timer == nil {
		t.Fatalf("retained=%d timer=%v after detailed capture", retained, timer)
	}
	deadline := time.Now().Add(time.Second)
	for {
		s.promptDiff.mu.Lock()
		retained, timer, detailed := len(s.promptDiff.previous), s.promptDiff.timer, s.promptDiff.detailed
		s.promptDiff.mu.Unlock()
		if retained == 0 {
			if timer != nil || detailed || s.promptDiff.hasBodies.Load() {
				t.Fatalf("idle store after expiry: timer=%v detailed=%v bodies=%v", timer, detailed, s.promptDiff.hasBodies.Load())
			}
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("idle TTL left %d retained bodies", retained)
		}
		time.Sleep(5 * time.Millisecond)
	}
}

func TestPromptDiffTurningDetailOffDropsBodies(t *testing.T) {
	s, p, _ := promptDiffFixture(t)
	body := `{"model":"m1","messages":[{"role":"user","content":"private"}]}`
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	promptDiffForward(t, s, p, 49, body)
	if err := settings.Save(settings.Settings{}); err != nil {
		t.Fatal(err)
	}
	promptDiffForward(t, s, p, 49, body)
	s.promptDiff.mu.Lock()
	retained, activeTimer := len(s.promptDiff.previous), s.promptDiff.timer
	s.promptDiff.mu.Unlock()
	if retained != 0 {
		t.Fatalf("turning detail off retained %d bodies", retained)
	}
	if activeTimer != nil || s.promptDiff.hasBodies.Load() {
		t.Fatal("turning detail off left its cleanup or retained-body state active")
	}
	reports := s.takePromptDiffs(49)
	if len(reports) != 2 || reports[1].SystemFingerprint != "" ||
		reports[1].MessagesFingerprint != "" || reports[1].Structure != "not-compared" {
		t.Fatalf("reports after turning detail off = %+v", reports)
	}
}
