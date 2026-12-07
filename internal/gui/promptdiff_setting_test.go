package gui

import (
	"os"
	"strings"
	"testing"
)

func TestPromptDiffSettingIsOptInAndHiddenWithRequestText(t *testing.T) {
	app, err := os.ReadFile("assets/app.js")
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(app), `id = "promptDiffDetailedRow"`) {
		t.Fatal("Detailed Prompt Diff's row is back in the core script")
	}
	plugin, err := os.ReadFile("assets/plugins/redact/settings.js")
	if err != nil {
		t.Fatal(err)
	}
	rows := string(plugin)
	if !strings.Contains(rows, `if (!s.hideRequestText)`) ||
		!strings.Contains(rows, `id = "promptDiffDetailedRow"`) ||
		!strings.Contains(rows, `s.promptDiffDetailed ? "on" : "off"`) ||
		!strings.Contains(rows, `savePrefs({ ...keep, promptDiffDetailed: on === "on" })`) {
		t.Fatalf("Detailed Prompt Diff is not an opt-in Redact-settings row hidden with request content:\n%s", rows)
	}
	words, err := os.ReadFile("assets/i18n.js")
	if err != nil {
		t.Fatal(err)
	}
	for _, key := range []string{
		`"Compare prompt changes":`,
		`"On this computer, keep up to 1 MiB of each final request for 30 minutes to name the first changed field or message. Raw prompts and cache keys are never shown":`,
	} {
		if n := strings.Count(string(words), key); n != 4 {
			t.Errorf("i18n.js has %s in %d languages, want four translations", key, n)
		}
	}
}
