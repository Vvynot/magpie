package gateway

import (
	"bytes"
	"context"
	"crypto/hmac"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tidwall/gjson"
	"github.com/yetone/magpie/internal/access"
	"github.com/yetone/magpie/internal/filememo"
	"github.com/yetone/magpie/internal/provider"
	"github.com/yetone/magpie/internal/settings"
)

// Prompt Diff compares a request's final outbound body against the last
// body for the same stable scope. Reports carry sizes and keyed hashes of
// prompt sections, never their bytes. Detailed mode retains one bounded
// body per scope in memory so it can name a changed field or message. It is
// off unless Settings' machine-local PromptDiffDetailed is on, and it is
// also off when Show request content is off.
const (
	promptDiffSnapshotBytes = 1 << 20
	// At most 64 previous bodies, each at most 1 MiB, are retained.
	promptDiffPrevious    = 64
	promptDiffPreviousTTL = 30 * time.Minute
	promptDiffRoutes      = 128
)

// PromptDiffSummary describes one final outbound body. The three section
// fingerprints are keyed HMACs over the serialized JSON values, never
// plain hashes that could be guessed and never the values themselves.
//
// ByteLCP counts UTF-8 bytes, never tokens. Encoding, ByteLCPExact,
// ByteLCPLowerBound and Structure were added so a truncated comparison
// cannot be presented as exact.
type PromptDiffSummary struct {
	// RequestTraceID is the opaque, process-local correlation ID shared with
	// the one InferenceUsage written for the same Provider.Do call.
	RequestTraceID            string            `json:"requestTraceId,omitempty"`
	Against                   int               `json:"against,omitempty"`
	Protocol                  provider.Protocol `json:"protocol,omitempty"`
	Model                     string            `json:"model,omitempty"`
	Encoding                  string            `json:"encoding"`
	SystemBytes               int               `json:"systemBytes"`
	ToolsBytes                int               `json:"toolsBytes"`
	MessagesBytes             int               `json:"messagesBytes"`
	TotalBytes                int               `json:"totalBytes"`
	SystemFingerprint         string            `json:"systemFingerprint,omitempty"`
	ToolsFingerprint          string            `json:"toolsFingerprint,omitempty"`
	MessagesFingerprint       string            `json:"messagesFingerprint,omitempty"`
	ByteLCP                   int               `json:"byteLcp"`
	ByteLCPExact              bool              `json:"byteLcpExact"`
	ByteLCPLowerBound         bool              `json:"byteLcpLowerBound,omitempty"`
	FirstDifference           int               `json:"firstDifferenceByte"`
	FirstDifferenceField      string            `json:"firstDifferenceField,omitempty"`
	FirstDifferenceMessage    int               `json:"firstDifferenceMessage,omitempty"`
	PromptCacheKeyPresent     bool              `json:"promptCacheKeyPresent"`
	PromptCacheKeyFingerprint string            `json:"promptCacheKeyFingerprint,omitempty"`
	Structure                 string            `json:"structure"`
}

type promptDiffSections struct {
	system   json.RawMessage
	tools    json.RawMessage
	messages json.RawMessage
}

type promptDiffSnapshot struct {
	body             []byte
	wireBytes        int
	truncated        bool
	encoding         string
	cacheKey         bool
	cacheFingerprint string
	routeID          int64
	index            int
	at               time.Time
}

type promptDiffRoute struct {
	next     int
	attempts []PromptDiffSummary
	at       time.Time
}

type promptDiffStore struct {
	mu        sync.Mutex
	routes    map[int64]*promptDiffRoute
	previous  map[string]promptDiffSnapshot
	detailed  bool
	hasBodies atomic.Bool
	epoch     atomic.Uint64
	dispatch  atomic.Uint64
	now       func() time.Time
	ttl       time.Duration
	timer     *time.Timer
}

type promptDiffCaller struct {
	keyID string
	allow bool
}

type promptDiffCallerKey struct{}

var promptDiffSecret = sync.OnceValue(func() []byte {
	var key [32]byte
	if _, err := rand.Read(key[:]); err != nil {
		return nil
	}
	return key[:]
})

// promptDiffDetailsEnabled reads one shared settings generation. An
// unreadable file is unknown, so both detailed comparison and the retained
// body fail closed.
func promptDiffDetailsEnabled() bool {
	s, err := settings.SharedChecked()
	return err == nil && s.PromptDiffDetailed && !s.HideRequestText
}

// promptDiffSettingsSaved reacts at the settings write that turns detailed
// comparison off. Invalidating from the save itself matters because an
// unreadable or disabled file alone leaves the last retained body waiting
// for another inference or the idle timer.
func (s *Server) promptDiffSettingsSaved(set settings.Settings) {
	if !set.PromptDiffDetailed || set.HideRequestText {
		s.promptDiff.invalidateDetails()
	}
}

// followPromptDiffSettings covers a save made by another process, such as
// `magpie settings set promptDiffDetailed false`. filememo.Watch wakes this
// after the settings file changes, and the loop ends with the same context
// as the gateway's other file followers. The synchronous save hook above
// clears without waiting for this loop. The timer keeps the same fallback
// as those loops where folder watching is unavailable.
func (s *Server) followPromptDiffSettings(ctx context.Context) {
	for {
		written := filememo.Written()
		if !promptDiffDetailsEnabled() {
			s.promptDiff.invalidateDetails()
		}
		timer := time.NewTimer(filememo.OthersEvery())
		select {
		case <-ctx.Done():
			timer.Stop()
			return
		case <-written:
			timer.Stop()
		case <-timer.C:
		}
	}
}

// observePromptDiff is called immediately before Provider.Do, after the
// final body has been serialized and compressed. It returns the dispatch ID
// shared with that call's InferenceUsage. It does not inspect any request
// header except Content-Encoding. Basic mode uses body metadata already in
// memory and makes no body copy. Detailed mode reads a bounded copy from
// req.GetBody, preserving SetBody's retry and lifetime behavior.
func (s *Server) observePromptDiff(ctx context.Context, p provider.Provider, to provider.Protocol, model string, in http.Header, req *http.Request, body []byte, wireBytes int) string {
	traceID := "dispatch-" + strconv.FormatUint(s.promptDiff.dispatch.Add(1), 10)
	cacheKey := gjson.GetBytes(body, "prompt_cache_key")
	cachePresent := cacheKey.Exists()
	summary := PromptDiffSummary{
		RequestTraceID:        traceID,
		Protocol:              to,
		Model:                 model,
		Encoding:              promptDiffEncoding(req.Header.Get("Content-Encoding")),
		TotalBytes:            wireBytes,
		FirstDifference:       -1,
		PromptCacheKeyPresent: cachePresent,
		Structure:             "not-compared",
	}
	epoch := s.promptDiff.epoch.Load()
	caller, _ := ctx.Value(promptDiffCallerKey{}).(promptDiffCaller)
	detailed := caller.allow && promptDiffDetailsEnabled()
	if detailed && s.promptDiff.epoch.Load() != epoch {
		detailed = false
	}
	if cachePresent && detailed {
		summary.PromptCacheKeyFingerprint = promptDiffDigest([]byte(cacheKey.Raw))
	}

	if !detailed {
		s.promptDiff.forgetDetails()
		s.promptDiff.add(ctx, summary)
		return traceID
	}
	scope := promptDiffScope(caller.keyID, in, body, p, to, model)
	got, truncated, err := promptDiffBody(req, promptDiffSnapshotBytes)
	if err != nil {
		summary.Structure = "unavailable"
		s.promptDiff.add(ctx, summary)
		return traceID
	}
	snapshot := promptDiffSnapshot{
		body:             got,
		wireBytes:        wireBytes,
		truncated:        truncated,
		encoding:         summary.Encoding,
		cacheKey:         cachePresent,
		cacheFingerprint: summary.PromptCacheKeyFingerprint,
		at:               time.Now(),
	}
	if summary.Encoding == "identity" && !truncated {
		if sections, ok := promptDiffSectionBytes(got); ok {
			summary.SystemBytes = len(sections.system)
			summary.ToolsBytes = len(sections.tools)
			summary.MessagesBytes = len(sections.messages)
			summary.SystemFingerprint = promptDiffDigest(sections.system)
			summary.ToolsFingerprint = promptDiffDigest(sections.tools)
			summary.MessagesFingerprint = promptDiffDigest(sections.messages)
			summary.Structure = "captured"
		} else {
			summary.Structure = "invalid-json"
		}
	} else if truncated {
		summary.Structure = "bounded"
	} else {
		summary.Structure = "unsupported-encoding"
	}
	s.promptDiff.addDetailed(ctx, summary, scope, snapshot, epoch)
	return traceID
}

// withPromptDiffCaller records whether Detailed Prompt Diff may retain this
// request. An authenticated gateway key is always enough and is part of the
// scope. A request with no such key is eligible only when it is directly
// from this computer. Forwarding headers fail closed even when a proxy has
// been configured to trust its clients, so another machine's prompt can
// never inherit this computer's consent by reaching magpie through a tunnel.
func withPromptDiffCaller(ctx context.Context, r *http.Request) context.Context {
	caller := promptDiffCaller{keyID: access.Caller(ctx).KeyID}
	caller.allow = caller.keyID != ""
	if !caller.allow && !hasForwardHeaders(r) {
		caller.allow = local(r) || ownAddress(r)
	}
	return context.WithValue(ctx, promptDiffCallerKey{}, caller)
}

func hasForwardHeaders(r *http.Request) bool {
	return slices.ContainsFunc(forwardHeaders, func(name string) bool {
		return r.Header.Get(name) != ""
	})
}

func promptDiffBody(req *http.Request, limit int) ([]byte, bool, error) {
	if req == nil || req.GetBody == nil {
		return nil, false, io.ErrUnexpectedEOF
	}
	r, err := req.GetBody()
	if err != nil {
		return nil, false, err
	}
	defer r.Close()
	b, err := io.ReadAll(io.LimitReader(r, int64(limit)+1))
	if err != nil {
		return nil, false, err
	}
	if len(b) > limit {
		return b[:limit], true, nil
	}
	return b, false, nil
}

func promptDiffEncoding(enc string) string {
	switch strings.ToLower(strings.TrimSpace(enc)) {
	case "", "identity":
		return "identity"
	case "gzip":
		return "gzip"
	case "zstd":
		return "zstd"
	case "dcz":
		return "dcz"
	default:
		return "other"
	}
}

// promptDiffScope keeps prior bodies apart by client session, provider,
// authenticated caller, account, wire model and wire protocol. The parts are
// HMACed with a process-random key and never stored in their raw form.
func promptDiffScope(callerKeyID string, in http.Header, body []byte, p provider.Provider, to provider.Protocol, model string) string {
	key := promptDiffSecret()
	if len(key) == 0 {
		return ""
	}
	session := sessionOf(in)
	if session == "" {
		session = conversationID(in, body)
	}
	mac := hmac.New(sha256.New, key)
	for _, part := range []string{callerKeyID, session, p.ID, p.AccountID(), p.Base(to), model, string(to)} {
		var size [8]byte
		n := uint64(len(part))
		for i := range size {
			size[len(size)-1-i] = byte(n)
			n >>= 8
		}
		mac.Write(size[:])
		mac.Write([]byte(part))
	}
	return hex.EncodeToString(mac.Sum(nil)[:16])
}

func promptDiffDigest(b []byte) string {
	if len(b) == 0 {
		return ""
	}
	key := promptDiffSecret()
	if len(key) == 0 {
		return ""
	}
	mac := hmac.New(sha256.New, key)
	mac.Write(b)
	return "hmac-sha256:" + hex.EncodeToString(mac.Sum(nil)[:16])
}

func (p *promptDiffStore) add(ctx context.Context, summary PromptDiffSummary) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cleanupLocked()
	routeID := promptDiffRouteID(ctx)
	summary.Against = 0
	p.addRouteLocked(routeID, summary)
}

func (p *promptDiffStore) addDetailed(ctx context.Context, summary PromptDiffSummary, scope string, current promptDiffSnapshot, epoch uint64) {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.cleanupLocked()
	routeID := promptDiffRouteID(ctx)
	if p.epoch.Load() != epoch {
		p.addRouteLocked(routeID, summary)
		return
	}
	current.routeID = routeID
	p.ensureRouteLocked(routeID)
	route := p.routes[routeID]
	if route != nil {
		current.index = route.next + 1
	}
	if scope != "" {
		if previous, ok := p.previous[scope]; ok {
			if previous.routeID == routeID && previous.index > 0 {
				summary.Against = previous.index
			}
			promptDiffCompare(previous, current, &summary)
		}
		p.previous[scope] = current
		p.trimPreviousLocked()
	}
	p.addRouteLocked(routeID, summary)
	p.detailed = true
	p.hasBodies.Store(true)
	p.armCleanupLocked(p.timeLocked())
}

func (p *promptDiffStore) addRouteLocked(routeID int64, summary PromptDiffSummary) {
	p.ensureRouteLocked(routeID)
	if routeID == 0 {
		return
	}
	route := p.routes[routeID]
	route.next++
	route.attempts = append(route.attempts, summary)
	route.at = p.timeLocked()
}

func (p *promptDiffStore) ensureRouteLocked(routeID int64) {
	if p.routes == nil {
		p.routes = map[int64]*promptDiffRoute{}
	}
	if routeID != 0 && p.routes[routeID] == nil {
		p.routes[routeID] = &promptDiffRoute{}
	}
}

func (p *promptDiffStore) take(routeID int64) []PromptDiffSummary {
	if routeID == 0 {
		return nil
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	route := p.routes[routeID]
	if route == nil {
		return nil
	}
	out := append([]PromptDiffSummary(nil), route.attempts...)
	delete(p.routes, routeID)
	return out
}

func (p *promptDiffStore) forgetDetails() {
	if !p.hasBodies.Load() {
		return
	}
	p.invalidateDetails()
}

// invalidateDetails drops every retained body. The epoch prevents an
// observation already reading its bounded copy from putting it back after
// Show request content or detailed comparison is turned off.
func (p *promptDiffStore) invalidateDetails() {
	p.epoch.Add(1)
	p.mu.Lock()
	if p.detailed || len(p.previous) > 0 {
		p.stopCleanupLocked()
		clear(p.previous)
		p.previous = nil
		p.detailed = false
		p.hasBodies.Store(false)
	}
	p.mu.Unlock()
}

func (p *promptDiffStore) forgetAll() {
	p.epoch.Add(1)
	p.mu.Lock()
	p.stopCleanupLocked()
	clear(p.routes)
	p.routes = nil
	clear(p.previous)
	p.previous = nil
	p.detailed = false
	p.hasBodies.Store(false)
	p.mu.Unlock()
}

func (p *promptDiffStore) cleanupLocked() {
	now := p.timeLocked()
	if p.previous == nil {
		p.previous = map[string]promptDiffSnapshot{}
	}
	for scope, old := range p.previous {
		if now.Sub(old.at) >= p.ttlLocked() {
			delete(p.previous, scope)
		}
	}
	if len(p.previous) == 0 && p.detailed {
		p.detailed = false
		p.hasBodies.Store(false)
	}
	if len(p.routes) <= promptDiffRoutes {
		p.armCleanupLocked(now)
		return
	}
	var oldestID int64
	var oldest time.Time
	for id, route := range p.routes {
		if oldest.IsZero() || route.at.Before(oldest) {
			oldestID, oldest = id, route.at
		}
	}
	delete(p.routes, oldestID)
	p.armCleanupLocked(now)
}

func (p *promptDiffStore) trimPreviousLocked() {
	for len(p.previous) > promptDiffPrevious {
		oldestScope := ""
		var oldest time.Time
		for scope, snapshot := range p.previous {
			if oldest.IsZero() || snapshot.at.Before(oldest) {
				oldestScope, oldest = scope, snapshot.at
			}
		}
		delete(p.previous, oldestScope)
	}
}

func (p *promptDiffStore) timeLocked() time.Time {
	if p.now != nil {
		return p.now()
	}
	return time.Now()
}

func (p *promptDiffStore) ttlLocked() time.Duration {
	if p.ttl > 0 {
		return p.ttl
	}
	return promptDiffPreviousTTL
}

// armCleanupLocked keeps one timer while any body is retained. It is
// stopped as soon as the last body is dropped, so the idle store owns no
// timer or goroutine. The timer makes retention expire on time, rather than
// only when another request happens to arrive.
func (p *promptDiffStore) armCleanupLocked(now time.Time) {
	p.stopCleanupLocked()
	if len(p.previous) == 0 {
		return
	}
	next := time.Time{}
	for _, snapshot := range p.previous {
		at := snapshot.at.Add(p.ttlLocked())
		if next.IsZero() || at.Before(next) {
			next = at
		}
	}
	delay := next.Sub(now)
	if delay < 0 {
		delay = 0
	}
	p.timer = time.AfterFunc(delay, p.expire)
}

func (p *promptDiffStore) stopCleanupLocked() {
	if p.timer != nil {
		p.timer.Stop()
		p.timer = nil
	}
}

func (p *promptDiffStore) expire() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.timer = nil
	now := p.timeLocked()
	for scope, snapshot := range p.previous {
		if now.Sub(snapshot.at) >= p.ttlLocked() {
			delete(p.previous, scope)
		}
	}
	if len(p.previous) == 0 {
		p.detailed = false
		p.hasBodies.Store(false)
	}
	p.armCleanupLocked(now)
}

func (s *Server) takePromptDiffs(routeID int64) []PromptDiffSummary {
	return s.promptDiff.take(routeID)
}

func promptDiffRouteID(ctx context.Context) int64 {
	f := inflightOf(ctx)
	if f == nil {
		return 0
	}
	route := f.route.Load()
	if route == nil {
		return 0
	}
	return route.ID
}

func promptDiffCompare(previous, current promptDiffSnapshot, summary *PromptDiffSummary) {
	n := commonPrefix(previous.body, current.body)
	exact := false
	lowerBound := false
	switch {
	case n < min(len(previous.body), len(current.body)):
		exact = true
		summary.FirstDifference = n
	case !previous.truncated || !current.truncated:
		exact = true
		if len(previous.body) != len(current.body) {
			summary.FirstDifference = n
		}
	default:
		lowerBound = true
	}
	summary.ByteLCP = n
	summary.ByteLCPExact = exact
	summary.ByteLCPLowerBound = lowerBound
	if !exact && lowerBound && previous.wireBytes != current.wireBytes {
		// The retained prefixes agree through the bound. The first
		// difference is beyond data retained, so it is unknown.
		summary.FirstDifference = -1
	}
	summary.PromptCacheKeyPresent = current.cacheKey
	if previous.encoding != "identity" || current.encoding != "identity" ||
		previous.truncated || current.truncated {
		if previous.truncated || current.truncated {
			summary.Structure = "bounded"
		} else {
			summary.Structure = "unsupported-encoding"
		}
		return
	}
	before, beforeOrder, ok := promptDiffFields(previous.body)
	if !ok {
		summary.Structure = "invalid-json"
		return
	}
	after, afterOrder, ok := promptDiffFields(current.body)
	if !ok {
		summary.Structure = "invalid-json"
		return
	}
	summary.Structure = "compared"
	for _, field := range afterOrder {
		if field == "prompt_cache_key" {
			if previous.cacheKey != current.cacheKey || previous.cacheFingerprint != current.cacheFingerprint {
				summary.FirstDifferenceField = field
				return
			}
			continue
		}
		if bytes.Equal(before[field], after[field]) {
			continue
		}
		summary.FirstDifferenceField = field
		if field == "messages" {
			if index, sub := promptDiffFirstMessage(before[field], after[field]); index >= 0 {
				summary.FirstDifferenceMessage = index + 1
				if sub != "" {
					summary.FirstDifferenceField = "messages." + sub
				}
			}
		}
		return
	}
	for _, field := range beforeOrder {
		if _, ok := after[field]; !ok {
			summary.FirstDifferenceField = field
			return
		}
	}
}

func promptDiffSectionBytes(body []byte) (promptDiffSections, bool) {
	fields, order, ok := promptDiffFields(body)
	if !ok {
		return promptDiffSections{}, false
	}
	var out promptDiffSections
	for _, name := range order {
		switch name {
		case "system", "instructions", "systemInstruction", "system_instruction":
			if len(out.system) == 0 {
				out.system = fields[name]
			}
		case "tools":
			out.tools = fields[name]
		case "messages", "input", "contents":
			if len(out.messages) == 0 {
				out.messages = fields[name]
			}
		}
	}
	return out, true
}

func promptDiffFields(body []byte) (map[string]json.RawMessage, []string, bool) {
	dec := json.NewDecoder(bytes.NewReader(body))
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, nil, false
	}
	fields := map[string]json.RawMessage{}
	var order []string
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, nil, false
		}
		name, ok := tok.(string)
		if !ok {
			return nil, nil, false
		}
		var raw json.RawMessage
		if err := dec.Decode(&raw); err != nil {
			return nil, nil, false
		}
		if !slices.Contains(promptDiffSafeFields, name) {
			continue
		}
		if _, seen := fields[name]; !seen {
			order = append(order, name)
		}
		fields[name] = raw
	}
	if tok, err = dec.Token(); err != nil || tok != json.Delim('}') {
		return nil, nil, false
	}
	if dec.More() {
		return nil, nil, false
	}
	return fields, order, true
}

var promptDiffSafeFields = []string{
	"messages", "input", "contents",
	"system", "instructions", "systemInstruction", "system_instruction",
	"tools", "tool_choice", "functions", "function_call",
	"model", "prompt_cache_key",
	"max_tokens", "max_completion_tokens", "max_output_tokens",
	"temperature", "top_p", "top_k", "stop", "stream",
	"service_tier", "reasoning", "thinking",
	"generationConfig", "generation_config", "safetySettings", "safety_settings",
}

func promptDiffFirstMessage(before, after json.RawMessage) (int, string) {
	a, b := promptDiffMessages(before), promptDiffMessages(after)
	for i := range min(len(a), len(b)) {
		if bytes.Equal(a[i], b[i]) {
			continue
		}
		return i, promptDiffFirstMessageField(a[i], b[i])
	}
	if len(a) != len(b) {
		return min(len(a), len(b)), ""
	}
	return -1, ""
}

func promptDiffMessages(raw json.RawMessage) []json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	var out []json.RawMessage
	if json.Unmarshal(raw, &out) != nil {
		return nil
	}
	return out
}

func promptDiffFirstMessageField(before, after json.RawMessage) string {
	a, ao, ok := promptDiffMessageObject(before)
	if !ok {
		return ""
	}
	b, bo, ok := promptDiffMessageObject(after)
	if !ok {
		return ""
	}
	for _, name := range bo {
		if !bytes.Equal(a[name], b[name]) {
			return name
		}
	}
	for _, name := range ao {
		if _, ok := b[name]; !ok {
			return name
		}
	}
	return ""
}

func promptDiffMessageObject(raw json.RawMessage) (map[string]json.RawMessage, []string, bool) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	tok, err := dec.Token()
	if err != nil || tok != json.Delim('{') {
		return nil, nil, false
	}
	fields := map[string]json.RawMessage{}
	var order []string
	for dec.More() {
		tok, err := dec.Token()
		if err != nil {
			return nil, nil, false
		}
		name, ok := tok.(string)
		if !ok {
			return nil, nil, false
		}
		var value json.RawMessage
		if err := dec.Decode(&value); err != nil {
			return nil, nil, false
		}
		if !slices.Contains(promptDiffSafeMessageFields, name) {
			continue
		}
		if _, seen := fields[name]; !seen {
			order = append(order, name)
		}
		fields[name] = value
	}
	return fields, order, true
}

var promptDiffSafeMessageFields = []string{
	"role", "type", "content", "parts", "tool_calls", "tool_call_id",
	"name", "function_call", "function_response", "input", "output",
}
