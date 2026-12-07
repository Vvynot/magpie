package gateway

import (
	"context"
	"sync"

	"github.com/yetone/magpie/internal/provider"
)

// inferenceCapture listens inside one routing attempt. Each Provider.Do is
// recorded when dispatched, usage is attached to the completed model round,
// and the routing loop later binds the entries to their real Try.
type inferenceCapture struct {
	mu        sync.Mutex
	provider  string
	model     string
	protocol  provider.Protocol
	effort    string
	round     int
	inference []capturedInference
}

type capturedInference struct {
	usage         InferenceUsage
	round         int
	usageRecorded bool
}

type inferenceCaptureKey struct{}

func withInferenceCapture(ctx context.Context, capture *inferenceCapture) context.Context {
	return context.WithValue(ctx, inferenceCaptureKey{}, capture)
}

func inferenceCaptureOf(ctx context.Context) *inferenceCapture {
	capture, _ := ctx.Value(inferenceCaptureKey{}).(*inferenceCapture)
	return capture
}

func newInferenceCapture(p provider.Provider, to provider.Protocol, model, effort string) *inferenceCapture {
	return &inferenceCapture{provider: p.ID, model: model, protocol: to, effort: effort, round: 1}
}

func (c *inferenceCapture) setTarget(to provider.Protocol, effort string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if to != "" {
		c.protocol = to
	}
	if effort != "" {
		c.effort = effort
	}
}

// dispatched records one Provider.Do call. The trace ID is created by the
// final-egress diff hook immediately before that call, so only requests
// that actually reached dispatch enter the ledger. tier is read from the
// same final body, keeping a fallback from inheriting the previous send's
// service tier.
func (c *inferenceCapture) dispatched(traceID string, to provider.Protocol, effort, tier string) int {
	if c == nil {
		return -1
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if traceID == "" {
		return -1
	}
	for i := range c.inference {
		if c.inference[i].usage.TraceID == traceID {
			return i
		}
	}
	at := len(c.inference)
	c.inference = append(c.inference, capturedInference{
		usage: InferenceUsage{
			Index:    at + 1,
			Role:     InferenceContinuation,
			Protocol: protocolOr(to, c.protocol),
			Effort:   effortOr(effort, c.effort),
			TraceID:  traceID,
			RouteUsage: RouteUsage{
				Provider: c.provider,
				Model:    c.model,
				Tier:     tier,
			},
		},
		round: c.round,
	})
	return at
}

// completed records the HTTP reply to one dispatched request. A connection
// error has no status and remains distinct from a provider refusal.
func (c *inferenceCapture) completed(traceID string, status int) {
	if c == nil || traceID == "" || status == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for i := len(c.inference) - 1; i >= 0; i-- {
		if c.inference[i].usage.TraceID == traceID {
			c.inference[i].usage.Status = status
			return
		}
	}
}

// recordSentTier corrects the last dispatch from the tier its answer says
// went out, where that is observable (another magpie's reply). Other
// dispatches in the same Try keep the tier read from their own final body.
func (c *inferenceCapture) recordSentTier(tier string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.inference) > 0 {
		c.inference[len(c.inference)-1].usage.Tier = tier
	}
}

// recordUsage attaches one model round's usage to the last actual dispatch
// that has not already accounted for a round. Internal auth or connection
// retries before it have their zero-token dispatch rows, while search
// rounds are recorded before the next round is dispatched.
func (c *inferenceCapture) recordUsage(u Usage, effort string) int {
	if c == nil {
		return -1
	}
	u = u.real()
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.inference) == 0 {
		return -1
	}
	at := len(c.inference) - 1
	if c.inference[at].usageRecorded {
		return at
	}
	tier := c.inference[at].usage.Tier
	c.inference[at].usage.RouteUsage = RouteUsage{
		Provider:     c.provider,
		Model:        c.model,
		Input:        u.Input,
		Output:       u.Output,
		CacheRead:    u.CacheRead,
		CacheWrite:   u.CacheWrite,
		Reasoning:    u.Reasoning,
		CacheUnknown: u.cacheNotCounted(),
		Credits:      u.Credits,
		Tier:         tier,
		TierServed:   u.Tier,
	}
	c.inference[at].usage.Effort = effortOr(effort, c.inference[at].usage.Effort)
	c.inference[at].usageRecorded = true
	c.round++
	return at
}

func (c *inferenceCapture) snapshot() []InferenceUsage {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	perRound := map[int]int{}
	for i := range c.inference {
		perRound[c.inference[i].round]++
	}
	out := make([]InferenceUsage, len(c.inference))
	for i := range c.inference {
		out[i] = cloneInferences([]InferenceUsage{c.inference[i].usage})[0]
		if perRound[c.inference[i].round] > 1 {
			out[i].Role = InferenceRetry
		}
	}
	return out
}

// bindPromptDiffs pairs final-egress reports by the dispatch ID created
// immediately before Provider.Do. Completion and map order do not affect
// the association. Missing or duplicate IDs fail closed for that dispatch.
func bindPromptDiffs(inferences []InferenceUsage, diffs []PromptDiffSummary) {
	byID := make(map[string]PromptDiffSummary, len(diffs))
	duplicate := map[string]bool{}
	for _, diff := range diffs {
		if diff.RequestTraceID == "" {
			continue
		}
		if _, seen := byID[diff.RequestTraceID]; seen {
			duplicate[diff.RequestTraceID] = true
		}
		byID[diff.RequestTraceID] = diff
	}
	for id := range duplicate {
		delete(byID, id)
	}
	for i := range inferences {
		diff, ok := byID[inferences[i].TraceID]
		if !ok {
			continue
		}
		copy := diff
		inferences[i].Diff = &copy
	}
}

func protocolOr(protocol, fallback provider.Protocol) provider.Protocol {
	if protocol != "" {
		return protocol
	}
	return fallback
}

func effortOr(effort, fallback string) string {
	if effort != "" {
		return effort
	}
	return fallback
}
