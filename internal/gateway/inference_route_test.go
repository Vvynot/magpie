package gateway

import (
	"context"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/tidwall/gjson"

	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/settings"
)

// #9264: one client request searches and then answers, so the provider sees
// two real model requests. Their raw usage must stay separate in the route:
// the search round is a continuation, not one of the routing Tries, and the
// answered round is final.
func TestRouteKeepsPerInferenceUsageAcrossSearchRound(t *testing.T) {
	fresh(t)
	searches := newSearchAPIs(t)
	if err := provider.SetSearchAPI(searches.api("tavily", "tvly-k")); err != nil {
		t.Fatal(err)
	}

	var mu sync.Mutex
	var bodies []string
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodies = append(bodies, string(body))
		call := len(bodies)
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		if call == 1 {
			io.WriteString(w, sse(
				"event: message_start\n"+`data: {"type":"message_start","message":{"id":"m1","type":"message","role":"assistant","model":"gemini-4-hydrogen","content":[],"usage":{"input_tokens":29715,"output_tokens":0}}}`,
				"event: content_block_start\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_search","name":"web_search","input":{}}}`,
				"event: content_block_delta\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"query\":\"latest Go release\"}"}}`,
				"event: content_block_stop\n"+`data: {"type":"content_block_stop","index":0}`,
				"event: message_delta\n"+`data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":228}}`,
				"event: message_stop\n"+`data: {"type":"message_stop"}`,
			))
			return
		}
		io.WriteString(w, sse(
			"event: message_start\n"+`data: {"type":"message_start","message":{"id":"m2","type":"message","role":"assistant","model":"gemini-4-hydrogen","content":[],"usage":{"input_tokens":3465,"cache_read_input_tokens":27555,"output_tokens":0}}}`,
			"event: content_block_start\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			"event: content_block_delta\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Go 1.27.1 is current."}}`,
			"event: content_block_stop\n"+`data: {"type":"content_block_stop","index":0}`,
			"event: message_delta\n"+`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":311}}`,
			"event: message_stop\n"+`data: {"type":"message_stop"}`,
		))
	}))
	t.Cleanup(vendor.Close)

	if err := provider.Save(provider.Provider{
		ID: "relay", Name: "Tokenshop", Key: "relay-k", Anthropic: vendor.URL,
		Models: []string{"gemini-4-hydrogen"},
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	body := `{"model":"relay/gemini-4-hydrogen","max_tokens":1024,"stream":true,
		"messages":[{"role":"user","content":"What is the latest Go release? Search the web."}],
		"tools":[{"type":"web_search_20250305","name":"web_search","max_uses":8}]}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}

	mu.Lock()
	gotBodies := append([]string(nil), bodies...)
	mu.Unlock()
	if len(gotBodies) != 2 {
		t.Fatalf("provider saw %d model requests, want the search and final request: %v", len(gotBodies), gotBodies)
	}
	if !strings.Contains(gotBodies[1], `"tool_result"`) || !strings.Contains(gotBodies[1], "go1.27.1 is the latest release") {
		t.Fatalf("second provider request carried no search result: %s", gotBodies[1])
	}

	state := s.Trace(context.Background(), 0, 0)
	var route Route
	found := false
	for _, candidate := range state.Routes {
		if candidate.Model == "relay/gemini-4-hydrogen" {
			route, found = candidate, true
			break
		}
	}
	if !found {
		t.Fatalf("routes %+v", state.Routes)
	}
	if route.Provider != "relay" || route.Status != http.StatusOK {
		t.Fatalf("route provider/status = %q/%d", route.Provider, route.Status)
	}
	if len(route.Inferences) != 2 {
		t.Fatalf("inferences %+v", route.Inferences)
	}
	want := []InferenceUsage{
		{
			Index: 1, Try: 1, Role: InferenceContinuation, Protocol: provider.Anthropic, Status: http.StatusOK,
			RouteUsage: RouteUsage{Provider: "relay", Model: "gemini-4-hydrogen", Input: 29715, Output: 228},
		},
		{
			Index: 2, Try: 1, Role: InferenceFinal, Protocol: provider.Anthropic, Status: http.StatusOK,
			RouteUsage: RouteUsage{Provider: "relay", Model: "gemini-4-hydrogen", Input: 3465, CacheRead: 27555, Output: 311},
		},
	}
	for i := range want {
		got, expected := route.Inferences[i], want[i]
		if got.Index != expected.Index || got.Try != expected.Try || got.Role != expected.Role ||
			got.Protocol != expected.Protocol || got.Status != expected.Status ||
			got.Provider != expected.Provider || got.Model != expected.Model ||
			got.Input != expected.Input || got.Output != expected.Output ||
			got.CacheRead != expected.CacheRead || got.CacheWrite != expected.CacheWrite {
			t.Errorf("inference %d = %+v, want %+v", i+1, got, expected)
		}
		if got.Diff == nil {
			t.Errorf("inference %d has no final-outbound Prompt Diff", i+1)
		} else if got.Diff.TotalBytes != len(gotBodies[i]) || got.Diff.Encoding == "" || got.Diff.Structure == "" {
			t.Errorf("inference %d prompt diff = %+v", i+1, *got.Diff)
		}
	}
	finalCache := 100 * float64(route.Inferences[1].CacheRead) /
		float64(route.Inferences[1].Input+route.Inferences[1].CacheRead)
	requestCache := 100 * float64(route.Inferences[1].CacheRead) /
		float64(route.Inferences[0].Input+route.Inferences[1].Input+route.Inferences[1].CacheRead)
	if math.Abs(finalCache-88.82978723404256) > 1e-9 {
		t.Errorf("final inference cache = %.9f%%, want 88.829787%%", finalCache)
	}
	if math.Abs(requestCache-45.369226969622126) > 1e-9 {
		t.Errorf("client request cache = %.9f%%, want 45.369227%%", requestCache)
	}
}

// A rejected first provider request and the fallback that answered are
// separate inferences bound to their separate routing Tries. The fallback
// is the final request, and neither entry was derived by counting Tries.
func TestRouteKeepsRetryInferenceMetadata(t *testing.T) {
	fresh(t)
	var mu sync.Mutex
	var bodyBytes []int
	first := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodyBytes = append(bodyBytes, len(body))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(529)
		io.WriteString(w, `{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}`)
	}))
	t.Cleanup(first.Close)
	second := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		mu.Lock()
		bodyBytes = append(bodyBytes, len(body))
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			"event: message_start\n"+`data: {"type":"message_start","message":{"id":"retry","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":100,"cache_read_input_tokens":500,"output_tokens":0}}}`,
			"event: content_block_start\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			"event: content_block_delta\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answered"}}`,
			"event: content_block_stop\n"+`data: {"type":"content_block_stop","index":0}`,
			"event: message_delta\n"+`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20}}`,
			"event: message_stop\n"+`data: {"type":"message_stop"}`,
		))
	}))
	t.Cleanup(second.Close)
	for _, p := range []provider.Provider{
		{ID: "main", Name: "Main", Key: "main-k", Anthropic: first.URL, Models: []string{"m"}, Fallback: []string{"spare/m"}},
		{ID: "spare", Name: "Spare", Key: "spare-k", Anthropic: second.URL, Models: []string{"m"}},
	} {
		if err := provider.Save(p); err != nil {
			t.Fatal(err)
		}
	}

	s := New()
	rec := httptest.NewRecorder()
	body := `{"model":"main/m","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hello"}]}`
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes %+v", state.Routes)
	}
	route := state.Routes[0]
	if len(route.Inferences) != 2 {
		t.Fatalf("inferences %+v", route.Inferences)
	}
	rejected, final := route.Inferences[0], route.Inferences[1]
	if rejected.Try != 1 || rejected.Provider != "main" || rejected.Status != 529 {
		t.Errorf("rejected inference = %+v", rejected)
	}
	if final.Try != 2 || final.Provider != "spare" || final.Role != InferenceFinal || final.Status != http.StatusOK ||
		final.Input != 100 || final.CacheRead != 500 || final.Output != 20 {
		t.Errorf("final inference = %+v", final)
	}
	mu.Lock()
	gotBodyBytes := append([]int(nil), bodyBytes...)
	mu.Unlock()
	if len(gotBodyBytes) != 2 {
		t.Fatalf("provider saw %d bodies, want two: %v", len(gotBodyBytes), gotBodyBytes)
	}
	for i, inference := range route.Inferences {
		if inference.Diff == nil {
			t.Errorf("retry inference %d has no final-outbound Prompt Diff", i+1)
		} else if inference.Diff.TotalBytes != gotBodyBytes[i] {
			t.Errorf("retry inference %d diff bytes = %d, want body %d", i+1, inference.Diff.TotalBytes, gotBodyBytes[i])
		}
	}
}

// One Try may send more than once. RetryOneAuth first sends both auth
// headers, then asks again with one. Both bytes-on-the-wire events are real
// inferences, each with its own dispatch ID and Diff.
func TestInternalAuthRetryKeepsEveryDispatch(t *testing.T) {
	fresh(t)
	if err := settings.Save(settings.Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	var mu sync.Mutex
	calls := 0
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		calls++
		call := calls
		mu.Unlock()
		if call == 1 && r.Header.Get("x-api-key") != "" && r.Header.Get("Authorization") != "" {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusUnauthorized)
			io.WriteString(w, `{"error":"x-api-key and Authorization cannot both be sent"}`)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			"event: message_start\n"+`data: {"type":"message_start","message":{"id":"retry","type":"message","role":"assistant","model":"m","content":[],"usage":{"input_tokens":100,"output_tokens":0}}}`,
			"event: content_block_start\n"+`data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			"event: content_block_delta\n"+`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"answered"}}`,
			"event: content_block_stop\n"+`data: {"type":"content_block_stop","index":0}`,
			"event: message_delta\n"+`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":20}}`,
			"event: message_stop\n"+`data: {"type":"message_stop"}`,
		))
	}))
	t.Cleanup(vendor.Close)
	if err := provider.Save(provider.Provider{
		ID: "relay", Name: "Relay", Key: "relay-k", Anthropic: vendor.URL, Models: []string{"m"},
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	body := `{"model":"relay/m","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hello"}]}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code != http.StatusOK {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes: %+v", state.Routes)
	}
	route := state.Routes[0]
	if calls != 2 {
		t.Fatalf("provider requests = %d, want 2", calls)
	}
	if len(route.Inferences) != 2 {
		t.Fatalf("inferences = %+v, want both dispatches", route.Inferences)
	}
	rejected, final := route.Inferences[0], route.Inferences[1]
	if rejected.Status != http.StatusUnauthorized || rejected.Role != InferenceRetry || rejected.Input != 0 || rejected.Output != 0 {
		t.Errorf("rejected dispatch = %+v", rejected)
	}
	if final.Status != http.StatusOK || final.Role != InferenceFinal || final.Input != 100 || final.Output != 20 {
		t.Errorf("final dispatch = %+v", final)
	}
	if rejected.TraceID == "" || final.TraceID == "" || rejected.TraceID == final.TraceID {
		t.Errorf("dispatch IDs = %q, %q", rejected.TraceID, final.TraceID)
	}
	for i, inference := range route.Inferences {
		if inference.Diff == nil {
			t.Errorf("dispatch %d has no Diff", i+1)
		} else if inference.Diff.RequestTraceID != inference.TraceID {
			t.Errorf("dispatch %d Diff ID = %q, inference ID = %q", i+1, inference.Diff.RequestTraceID, inference.TraceID)
		}
	}
}

// Codex's Responses request to an external provider is the user-facing path
// for this ledger. One successful egress has one matching inference and
// Prompt Diff, with that dispatch's own usage.
func TestCodexResponsesExternalDispatchLedger(t *testing.T) {
	fresh(t)
	var mu sync.Mutex
	calls := 0
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/responses" {
			t.Errorf("upstream path = %q", r.URL.Path)
		}
		mu.Lock()
		calls++
		mu.Unlock()
		w.Header().Set("Content-Type", "text/event-stream")
		io.WriteString(w, sse(
			`data: {"type":"response.created","response":{"id":"resp_codex_relay","model":"gpt-5.6-sol"}}`,
			`data: {"type":"response.output_text.delta","delta":"pong"}`,
			`data: {"type":"response.completed","response":{"id":"resp_codex_relay","usage":{"input_tokens":9,"output_tokens":2}}}`,
		))
	}))
	t.Cleanup(vendor.Close)
	if err := provider.Save(provider.Provider{
		ID: "relay", Name: "Relay", Key: "relay-k", Responses: vendor.URL + "/v1", Models: []string{"gpt-5.6-sol"},
	}); err != nil {
		t.Fatal(err)
	}

	s := New()
	body := `{"model":"relay/gpt-5.6-sol","stream":true,"input":"hello"}`
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", strings.NewReader(body))
	req.Header.Set("User-Agent", "codex_cli_rs/0.162.0")
	req.Header.Set("Originator", "codex_cli_rs")
	s.Handler().ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}
	mu.Lock()
	providerCalls := calls
	mu.Unlock()
	if providerCalls != 1 {
		t.Fatalf("provider requests = %d, want 1", providerCalls)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes: %+v", state.Routes)
	}
	route := state.Routes[0]
	if route.Provider != "relay" || route.Status != http.StatusOK || len(route.Inferences) != 1 {
		t.Fatalf("route = %+v", route)
	}
	inference := route.Inferences[0]
	if inference.Provider != "relay" || inference.Model != "gpt-5.6-sol" ||
		inference.Status != http.StatusOK || inference.Role != InferenceFinal ||
		inference.Input != 9 || inference.Output != 2 {
		t.Errorf("inference = %+v", inference)
	}
	if inference.TraceID == "" || inference.Diff == nil {
		t.Fatalf("inference has no dispatch Diff: %+v", inference)
	}
	if inference.Diff.RequestTraceID != inference.TraceID {
		t.Errorf("Diff ID = %q, inference ID = %q", inference.Diff.RequestTraceID, inference.TraceID)
	}
}

// Ark can refuse the Flex tier magpie added and answer the same Try's retry
// without it. Each inference is priced at the tier that dispatch actually
// carried, so the fallback's missing tier must not overwrite the first row.
func TestArkFlexRetryKeepsPerDispatchTier(t *testing.T) {
	refusal := `{"error":{"code":"InvalidParameter.UnsupportedParameter","message":"The parameter ` + "`service_tier`" + ` specified in the request is not valid: flex is not supported by this model.","param":"service_tier","type":"BadRequest"}}`
	ark := arkPayg("ark", true)
	ark.Models = append(ark.Models, "ft")
	s, upstream := arkSetup(t, ark)
	upstream.refuse = func(body string) (int, string) {
		if gjson.Get(body, "model").String() == "ft" && arkTier(body).String() == "flex" {
			return http.StatusBadRequest, refusal
		}
		return 0, ""
	}
	if code, reply := postTo(t, s, "/v1/chat/completions", `{"model":"ark/ft","stream":false,"messages":[{"role":"user","content":"hi"}]}`); code != http.StatusOK {
		t.Fatalf("gateway answered %d: %s", code, reply)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes: %+v", state.Routes)
	}
	inferences := state.Routes[0].Inferences
	if len(inferences) != 2 {
		t.Fatalf("inferences: %+v", inferences)
	}
	if inferences[0].Tier != "flex" || inferences[1].Tier != "" {
		t.Fatalf("dispatch tiers = %q, %q; want first flex and retry default", inferences[0].Tier, inferences[1].Tier)
	}
}

// A request that fails before Provider.Do never reached the wire and must
// not gain an inference row.
func TestPreDispatchFailureDoesNotInventInference(t *testing.T) {
	fresh(t)
	if err := provider.Save(provider.Provider{
		ID: "broken", Name: "Broken", Key: "broken-k", Anthropic: "http://[::1", Models: []string{"m"},
	}); err != nil {
		t.Fatal(err)
	}
	s := New()
	body := `{"model":"broken/m","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hello"}]}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code < 400 {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes: %+v", state.Routes)
	}
	if got := state.Routes[0].Inferences; len(got) != 0 {
		t.Fatalf("pre-dispatch failure invented inferences: %+v", got)
	}
}

// A failed final provider reply is a dispatch with a Diff, but its role is
// not final because no successful model reply reached the client.
func TestFailedTailIsNotFinal(t *testing.T) {
	fresh(t)
	vendor := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		io.WriteString(w, `{"type":"error","error":{"type":"overloaded_error","message":"overloaded"}}`)
	}))
	t.Cleanup(vendor.Close)
	if err := provider.Save(provider.Provider{
		ID: "relay", Name: "Relay", Key: "relay-k", Anthropic: vendor.URL, Models: []string{"m"},
	}); err != nil {
		t.Fatal(err)
	}
	s := New()
	body := `{"model":"relay/m","max_tokens":100,"stream":true,"messages":[{"role":"user","content":"hello"}]}`
	rec := httptest.NewRecorder()
	s.Handler().ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/messages", strings.NewReader(body)))
	if rec.Code < 400 {
		t.Fatalf("gateway answered %d: %s", rec.Code, rec.Body)
	}
	state := s.Trace(context.Background(), 0, 0)
	if len(state.Routes) != 1 {
		t.Fatalf("routes: %+v", state.Routes)
	}
	inferences := state.Routes[0].Inferences
	if len(inferences) == 0 {
		t.Fatalf("inferences: %+v", inferences)
	}
	for i, inference := range inferences {
		if inference.Role == InferenceFinal || inference.Status != http.StatusServiceUnavailable ||
			inference.Diff == nil || inference.Diff.RequestTraceID != inference.TraceID {
			t.Fatalf("failed tail dispatch %d = %+v", i+1, inference)
		}
	}
}
