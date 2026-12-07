package settings

import (
	"testing"
	"time"
)

func TestOnSaveNotifiesSuccessfulSavesUntilStopped(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	var saved []Settings
	stop := OnSave(func(s Settings) { saved = append(saved, s) })
	defer stop()
	if err := Save(Settings{PromptDiffDetailed: true}); err != nil {
		t.Fatal(err)
	}
	if len(saved) != 1 || !saved[0].PromptDiffDetailed {
		t.Fatalf("successful save notified %+v", saved)
	}
	if err := Save(Settings{Theme: "not-a-theme"}); err == nil {
		t.Fatal("an invalid save succeeded")
	}
	if len(saved) != 1 {
		t.Fatalf("a failed save notified: %+v", saved)
	}
	stop()
	if err := Save(Settings{}); err != nil {
		t.Fatal(err)
	}
	if len(saved) != 1 {
		t.Fatalf("a stopped hook was called: %+v", saved)
	}
}

func TestOnSaveStopWaitsForRunningHook(t *testing.T) {
	t.Setenv("XDG_CONFIG_HOME", t.TempDir())
	entered := make(chan struct{})
	release := make(chan struct{})
	stop := OnSave(func(Settings) {
		close(entered)
		<-release
	})
	saved := make(chan error, 1)
	go func() { saved <- Save(Settings{}) }()
	<-entered
	stopped := make(chan struct{})
	go func() {
		stop()
		close(stopped)
	}()
	select {
	case <-stopped:
		t.Fatal("stop returned while its hook was still running")
	case <-time.After(20 * time.Millisecond):
	}
	close(release)
	if err := <-saved; err != nil {
		t.Fatal(err)
	}
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("stop did not return after its hook ended")
	}
}
