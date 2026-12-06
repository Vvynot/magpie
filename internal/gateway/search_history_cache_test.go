package gateway

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

const searchHistoryCacheInput = `{"model":"m","prompt_cache_key":"thread-cache-9264","input":[` +
	`{"type":"message","role":"user","content":"Search for the release."},` +
	`{"type":"web_search_call","id":"ws_cache","status":"completed","action":{` +
	`"type":"search","query":"UNIQUE_SEARCH_QUERY_CACHE",` +
	`"queries":["UNIQUE_SEARCH_QUERY_CACHE"],` +
	`"sources":[{"type":"url","url":"https://example.invalid/UNIQUE_SEARCH_SOURCE_CACHE"}]}},` +
	`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"UNIQUE_ASSISTANT_CACHE"}]},` +
	`{"type":"function_call","id":"fc_cache","call_id":"call_cache","name":"noop","arguments":"{}"},` +
	`{"type":"function_call_output","call_id":"call_cache","output":"UNIQUE_TOOL_RESULT_CACHE"},` +
	`{"type":"message","role":"user","content":"Continue with what was found."}]}`

// A client's completed search is history, whichever translated protocol
// receives the next turn. Keep the query and supplied sources as text
// without inventing a search result body or a tool call that no result
// answers (#5713, #6702).
func TestSearchHistoryWithoutClaudeThinkingReachesTranslatedWires(t *testing.T) {
	req, err := parseResponses([]byte(searchHistoryCacheInput))
	if err != nil {
		t.Fatal(err)
	}
	gemini, err := buildGemini(req, "gemini-3.8-flash")
	if err != nil {
		t.Fatal(err)
	}
	vertex, err := buildVertex(req, "gemini-3.8-flash")
	if err != nil {
		t.Fatal(err)
	}
	for name, wire := range map[string][]byte{
		"Chat":     buildChat(req, "m", "relay.example", false),
		"Messages": buildAnthropic(req, "m"),
		"Gemini":   gemini,
		"Vertex":   vertex,
	} {
		t.Run(name, func(t *testing.T) {
			for _, value := range []string{
				"UNIQUE_SEARCH_QUERY_CACHE",
				"https://example.invalid/UNIQUE_SEARCH_SOURCE_CACHE",
				"UNIQUE_ASSISTANT_CACHE",
				"UNIQUE_TOOL_RESULT_CACHE",
			} {
				if got := strings.Count(string(wire), value); got != 1 {
					t.Errorf("%s appears %d times, want once:\n%s", value, got, wire)
				}
			}
			var calls int
			switch name {
			case "Chat":
				calls = strings.Count(string(wire), `"tool_calls"`)
			case "Messages":
				calls = strings.Count(string(wire), `"type":"tool_use"`)
			default:
				calls = strings.Count(string(wire), `"functionCall"`)
			}
			if calls != 1 {
				t.Errorf("made %d tool calls, want the client's one:\n%s", calls, wire)
			}
		})
	}
}

// The observed Codex Responses to Chat path must carry the completed
// search in the request that reaches the vendor, while ordinary client
// tool calls and results keep their pairing.
func TestSearchHistoryWithoutClaudeThinkingReachesChatUpstream(t *testing.T) {
	f := &fake{t: t, reply: sse(
		`data: {"id":"chat_cache","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"done"}}]}`,
		`data: {"id":"chat_cache","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":3,"completion_tokens":1}}`,
	)}
	setup(t, provider.Chat, f)

	body := strings.Replace(searchHistoryCacheInput, `"model":"m"`, `"model":"fake/m1","stream":true`, 1)
	body = strings.TrimSuffix(body, "}") + `,"tools":[{"type":"function","name":"noop","parameters":{"type":"object","properties":{}}}]}`
	if code, reply := post(t, "/v1/responses", body); code != 200 || !strings.Contains(reply, "response.completed") {
		t.Fatalf("status %d: %s", code, reply)
	}

	for _, value := range []string{
		"UNIQUE_SEARCH_QUERY_CACHE",
		"https://example.invalid/UNIQUE_SEARCH_SOURCE_CACHE",
		"UNIQUE_ASSISTANT_CACHE",
		"UNIQUE_TOOL_RESULT_CACHE",
	} {
		if got := strings.Count(string(f.got), value); got != 1 {
			t.Errorf("%s appears %d times in the Chat request, want once:\n%s", value, got, f.got)
		}
	}
	if got := strings.Count(string(f.got), `"prompt_cache_key":"thread-cache-9264"`); got != 1 {
		t.Errorf("prompt_cache_key appears %d times in the Chat request, want once:\n%s", got, f.got)
	}
	var sent struct {
		Messages []struct {
			ToolCalls []struct {
				ID string `json:"id"`
			} `json:"tool_calls"`
			ToolCallID string `json:"tool_call_id"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(f.got, &sent); err != nil {
		t.Fatalf("Chat request: %v: %s", err, f.got)
	}
	calls, results := map[string]int{}, map[string]int{}
	for _, message := range sent.Messages {
		for _, call := range message.ToolCalls {
			calls[call.ID]++
		}
		if message.ToolCallID != "" {
			results[message.ToolCallID]++
		}
	}
	if len(calls) != 1 || calls["call_cache"] != 1 || len(results) != 1 || results["call_cache"] != 1 {
		t.Fatalf("tool calls %v, results %v: %s", calls, results, f.got)
	}
}

// Only a completed search, or a legacy call with no status, is history.
// A failed or still-running call has no result to carry into the next
// translated turn.
func TestSearchHistoryRetainsOnlyCompletedOrLegacyUnstatedCalls(t *testing.T) {
	for _, tc := range []struct {
		name    string
		status  string
		retains bool
	}{
		{name: "completed", status: "completed", retains: true},
		{name: "legacy unstated", status: "", retains: true},
		{name: "failed", status: "failed", retains: false},
		{name: "in progress", status: "in_progress", retains: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := searchHistoryCacheInput
			if tc.status == "" {
				body = strings.Replace(body, `"status":"completed",`, "", 1)
			} else if tc.status != "completed" {
				body = strings.Replace(body, `"status":"completed"`, `"status":"`+tc.status+`"`, 1)
			}
			if tc.status != "completed" && body == searchHistoryCacheInput {
				t.Fatal("test fixture did not replace the search status")
			}
			req, err := parseResponses([]byte(body))
			if err != nil {
				t.Fatal(err)
			}
			gemini, err := buildGemini(req, "gemini-3.8-flash")
			if err != nil {
				t.Fatal(err)
			}
			vertex, err := buildVertex(req, "gemini-3.8-flash")
			if err != nil {
				t.Fatal(err)
			}
			want := 0
			if tc.retains {
				want = 1
			}
			for name, wire := range map[string][]byte{
				"Chat":     buildChat(req, "m", "relay.example", false),
				"Messages": buildAnthropic(req, "m"),
				"Gemini":   gemini,
				"Vertex":   vertex,
			} {
				t.Run(name, func(t *testing.T) {
					for _, value := range []string{
						"UNIQUE_SEARCH_QUERY_CACHE",
						"https://example.invalid/UNIQUE_SEARCH_SOURCE_CACHE",
					} {
						if got := strings.Count(string(wire), value); got != want {
							t.Errorf("%s appears %d times, want %d:\n%s", value, got, want, wire)
						}
					}
				})
			}
		})
	}
}

// A Responses provider that runs its own search receives the client's
// items as sent. The translated history rule must not rewrite the native
// relay or discard unfinished/failed calls there.
func TestResponsesNativePassthroughKeepsSearchStatuses(t *testing.T) {
	noRests()
	t.Cleanup(noRests)
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	t.Setenv("XDG_CACHE_HOME", t.TempDir())
	f := &fake{
		t:     t,
		ctype: "application/json",
		reply: `{"id":"resp_native_search","object":"response","status":"completed","output":[],"usage":{"input_tokens":5,"output_tokens":1}}`,
	}
	up := httptest.NewServer(f)
	t.Cleanup(up.Close)
	if err := provider.Save(provider.Provider{
		ID: "fake", Name: "Fake", Key: "k", Models: []string{"m1"},
		Responses: up.URL + "/v1", Searches: true,
	}); err != nil {
		t.Fatal(err)
	}

	const input = `[
		{"type":"message","role":"user","content":"Search first."},
		{"type":"web_search_call","id":"ws_failed","status":"failed","action":{"type":"search","query":"FAILED_NATIVE_QUERY","sources":[{"type":"url","url":"https://example.invalid/failed"}]}},
		{"type":"web_search_call","id":"ws_running","status":"in_progress","action":{"type":"search","query":"RUNNING_NATIVE_QUERY","sources":[{"type":"url","url":"https://example.invalid/running"}]}},
		{"type":"web_search_call","id":"ws_legacy","action":{"type":"search","query":"LEGACY_NATIVE_QUERY","sources":[{"type":"url","url":"https://example.invalid/legacy"}]}},
		{"type":"web_search_call","id":"ws_completed","status":"completed","action":{"type":"search","query":"COMPLETED_NATIVE_QUERY","sources":[{"type":"url","url":"https://example.invalid/completed"}]}},
		{"type":"message","role":"user","content":"Continue."}
	]`
	body := `{"model":"fake/m1","stream":false,"prompt_cache_key":"native-search-status","input":` + input + `}`
	code, reply := post(t, "/v1/responses", body)
	if code != http.StatusOK || !strings.Contains(reply, `"status":"completed"`) {
		t.Fatalf("status %d: %s", code, reply)
	}

	var sent, original struct {
		Input []any `json:"input"`
	}
	if err := json.Unmarshal(f.got, &sent); err != nil {
		t.Fatalf("native Responses request: %v: %s", err, f.got)
	}
	if err := json.Unmarshal([]byte(`{"input":`+input+`}`), &original); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(sent.Input, original.Input) {
		t.Fatalf("native Responses passthrough changed search items:\n got: %s\nwant: %s", f.got, input)
	}
}
