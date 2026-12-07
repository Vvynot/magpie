package gui

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/yetone/magpie/internal/catalog"
	"github.com/yetone/magpie/internal/gateway"
)

func TestRoutingPricesEachInference(t *testing.T) {
	sandboxHome(t)
	if err := os.MkdirAll(filepath.Dir(catalog.CachePath()), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(catalog.CachePath(), []byte(`{"openai":{"id":"openai","models":{"gpt-6.2-sol":{"id":"gpt-6.2-sol","cost":{"input":2,"output":10,"cache_read":0.5,"cache_write":2.5}}}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	catalog.Reset()
	t.Cleanup(catalog.Reset)

	at := time.Date(2026, 12, 6, 23, 44, 2, 0, time.UTC)
	route := gateway.Route{
		ID: 4, Time: at, Done: true, Status: 200, Provider: "openai", Model: "gpt-6.2-sol",
		// The legacy aggregate cannot split the search call's output from the
		// final call's. Inference entries are authoritative when present.
		Usage: []gateway.RouteUsage{{
			Provider: "openai", Model: "gpt-6.2-sol", Input: 33180, CacheRead: 27555, Output: 539,
		}},
		Inferences: []gateway.InferenceUsage{
			{
				Index: 1, Role: gateway.InferenceContinuation,
				RouteUsage: gateway.RouteUsage{Input: 29715, Output: 228},
			},
			{
				Index: 2, Role: gateway.InferenceFinal,
				RouteUsage: gateway.RouteUsage{Input: 3465, Output: 311, CacheRead: 27555},
			},
		},
	}
	got := pricedRoutes([]gateway.Route{route})
	if len(got) != 1 || len(got[0].Inferences) != 2 {
		t.Fatalf("inferences not projected: %+v", got)
	}
	want := []float64{0.06171, 0.0238175}
	for i, inf := range got[0].Inferences {
		if !inf.Priced || math.Abs(inf.Cost-want[i]) > 1e-12 {
			t.Errorf("inference %d: cost %v, priced %v; want %v", i+1, inf.Cost, inf.Priced, want[i])
		}
	}
	if !got[0].Priced || math.Abs(got[0].Cost-0.0855275) > 1e-12 || got[0].Unpriced != 0 {
		t.Fatalf("route total: %+v", got[0])
	}

	b, err := json.Marshal(got[0])
	if err != nil {
		t.Fatal(err)
	}
	var wire struct {
		Inferences []struct {
			Index  int     `json:"index"`
			Role   string  `json:"role"`
			Input  int     `json:"in"`
			Cost   float64 `json:"cost"`
			Priced bool    `json:"priced"`
		} `json:"inferences"`
	}
	if err := json.Unmarshal(b, &wire); err != nil {
		t.Fatal(err)
	}
	if len(wire.Inferences) != 2 || wire.Inferences[1].Index != 2 || wire.Inferences[1].Role != gateway.InferenceFinal ||
		wire.Inferences[1].Input != 3465 || !wire.Inferences[1].Priced || math.Abs(wire.Inferences[1].Cost-want[1]) > 1e-12 {
		t.Fatalf("inference JSON %s", b)
	}
}

func TestRoutingLegacyUsageWithoutInferences(t *testing.T) {
	sandboxHome(t)
	if err := os.MkdirAll(filepath.Dir(catalog.CachePath()), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(catalog.CachePath(), []byte(`{"openai":{"id":"openai","models":{"gpt-6.2-sol":{"id":"gpt-6.2-sol","cost":{"input":2,"output":10,"cache_read":0.5,"cache_write":2.5}}}}}`), 0o600); err != nil {
		t.Fatal(err)
	}
	catalog.Reset()
	t.Cleanup(catalog.Reset)
	got := pricedRoutes([]gateway.Route{{
		ID: 1, Provider: "openai", Model: "gpt-6.2-sol",
		Usage: []gateway.RouteUsage{{Provider: "openai", Model: "gpt-6.2-sol", Input: 1000, Output: 100}},
	}})
	if len(got) != 1 || len(got[0].Inferences) != 0 || !got[0].Priced || math.Abs(got[0].Cost-0.003) > 1e-12 {
		t.Fatalf("legacy route: %+v", got)
	}
}
