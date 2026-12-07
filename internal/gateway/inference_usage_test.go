package gateway

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/yetone/magpie/internal/provider"
)

func TestInferenceUsageJSONAndLegacyHistory(t *testing.T) {
	r := Route{
		ID: 1,
		Usage: []RouteUsage{{
			Provider: "openai", Model: "gpt-6.2-sol", Input: 33180, CacheRead: 27555, Output: 539,
		}},
		Inferences: []InferenceUsage{{
			Index: 1, Try: 1, Role: InferenceContinuation, Protocol: provider.Chat,
			TraceID: "local-opaque",
			RouteUsage: RouteUsage{
				Provider: "openai", Model: "gpt-6.2-sol", Input: 29715, Output: 228,
			},
		}, {
			Index: 2, Try: 1, Role: InferenceFinal, Protocol: provider.Chat,
			TraceID: "local-opaque-2",
			RouteUsage: RouteUsage{
				Provider: "openai", Model: "gpt-6.2-sol", Input: 3465, CacheRead: 27555, Output: 311,
			},
			Diff: &PromptDiffSummary{
				RequestTraceID: "local-opaque-2",
				Against:        1, SystemBytes: 51946, ToolsBytes: 13449,
				MessagesBytes: 31020, TotalBytes: 96415, ByteLCP: 88720,
				ByteLCPExact: true, Encoding: "identity", Structure: "compared",
				FirstDifference: 88720, FirstDifferenceField: "messages",
				FirstDifferenceMessage: 4, PromptCacheKeyPresent: true,
				PromptCacheKeyFingerprint: "sha256:key",
			},
		}},
	}
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	s := string(b)
	for _, want := range []string{`"inferences"`, `"requestTraceId":"local-opaque-2"`, `"role":"continuation"`, `"role":"final"`, `"byteLcp":88720`, `"byteLcpExact":true`, `"structure":"compared"`, `"promptCacheKeyFingerprint":"sha256:key"`} {
		if !strings.Contains(s, want) {
			t.Errorf("inference JSON has no %s: %s", want, s)
		}
	}
	bounded, err := json.Marshal(PromptDiffSummary{
		ByteLCP: 1 << 20, ByteLCPLowerBound: true, FirstDifference: -1,
		TotalBytes: 2 << 20, Encoding: "identity", Structure: "bounded",
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"byteLcp":1048576`, `"byteLcpExact":false`, `"byteLcpLowerBound":true`, `"structure":"bounded"`} {
		if !strings.Contains(string(bounded), want) {
			t.Errorf("bounded diff JSON has no %s: %s", want, bounded)
		}
	}

	var legacy Route
	if err := json.Unmarshal([]byte(`{"id":2,"usage":[{"provider":"openai","model":"gpt-6.2-sol","in":100,"out":10}]}`), &legacy); err != nil {
		t.Fatal(err)
	}
	if len(legacy.Usage) != 1 || legacy.Inferences != nil {
		t.Fatalf("legacy usage: %+v", legacy)
	}
	b, err = json.Marshal(legacy)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(b), `"inferences"`) {
		t.Fatalf("legacy route gained synthetic inferences: %s", b)
	}
}

func TestInferenceSnapshotCopiesDiffs(t *testing.T) {
	in := []InferenceUsage{{
		Index: 1, Role: InferenceFinal,
		Diff: &PromptDiffSummary{ByteLCP: 7},
	}}
	got := cloneInferences(in)
	got[0].Diff.ByteLCP = 11
	if in[0].Diff.ByteLCP != 7 {
		t.Fatalf("snapshot shared a diff: %+v", in[0].Diff)
	}
}

func TestInferenceCaptureKeepsEachDispatchTier(t *testing.T) {
	capture := newInferenceCapture(provider.Provider{ID: "ark"}, provider.Chat, "ft", "")
	capture.dispatched("flex", provider.Chat, "", "flex")
	capture.completed("flex", http.StatusBadRequest)
	capture.dispatched("default", provider.Chat, "", "")
	capture.recordUsage(Usage{Input: 7, Output: 2, Tier: "default"}, "")

	got := capture.snapshot()
	if len(got) != 2 || got[0].Tier != "flex" || got[1].Tier != "" ||
		got[0].TierServed != "" || got[1].TierServed != "default" {
		t.Fatalf("dispatch tiers = %+v", got)
	}
}

func TestBindPromptDiffsByDispatchID(t *testing.T) {
	inferences := []InferenceUsage{{Index: 1, TraceID: "d1"}, {Index: 2, TraceID: "d2"}}
	bindPromptDiffs(inferences, []PromptDiffSummary{
		{RequestTraceID: "d2", TotalBytes: 202},
		{RequestTraceID: "d1", TotalBytes: 101},
	})
	if inferences[0].Diff == nil || inferences[0].Diff.TotalBytes != 101 ||
		inferences[1].Diff == nil || inferences[1].Diff.TotalBytes != 202 {
		t.Fatalf("diffs did not follow their dispatch IDs: %+v", inferences)
	}

	partial := []InferenceUsage{{Index: 1, TraceID: "d1"}, {Index: 2, TraceID: "d2"}}
	bindPromptDiffs(partial, []PromptDiffSummary{{RequestTraceID: "d2", TotalBytes: 202}})
	if partial[0].Diff != nil || partial[1].Diff == nil || partial[1].Diff.TotalBytes != 202 {
		t.Fatalf("a missing dispatch ID did not fail closed on its own: %+v", partial)
	}

	duplicate := []InferenceUsage{{Index: 1, TraceID: "d1"}}
	bindPromptDiffs(duplicate, []PromptDiffSummary{
		{RequestTraceID: "d1", TotalBytes: 101},
		{RequestTraceID: "d1", TotalBytes: 202},
	})
	if duplicate[0].Diff != nil {
		t.Fatalf("a duplicate dispatch ID was assigned: %+v", duplicate)
	}
}
