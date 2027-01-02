import Toybox.Attention;
import Toybox.Communications;
import Toybox.Lang;
import Toybox.System;
import Toybox.WatchUi;

// Phase 0: ask Garmin Connect on the phone to post a notification. An iOS
// Shortcuts automation reacts to that notification and locks the screen.
//
// InputDelegate, not BehaviorDelegate: BehaviorDelegate.onSelect also fires on
// a screen tap, and only the physical START button may send a request.
class PanicLockDelegate extends WatchUi.InputDelegate {
    // Marker for the Shortcuts filter. ".invalid" is reserved and never resolves.
    private const MARKER_URL = "https://panic-lock.invalid";
    private const COOLDOWN_MS = 2000;

    private var _view as PanicLockView;
    private var _lastSentMs as Number?;

    function initialize(view as PanicLockView) {
        InputDelegate.initialize();
        _view = view;
    }

    function onKey(keyEvent as KeyEvent) as Boolean {
        var key = keyEvent.getKey();
        if (key != WatchUi.KEY_ENTER && key != WatchUi.KEY_START) {
            return false; // BACK and the rest keep their normal behaviour
        }
        requestLock();
        return true;
    }

    private function requestLock() as Void {
        // Checked first so a request is not knowingly left to arrive later.
        if (!System.getDeviceSettings().phoneConnected) {
            _view.showNotConnected();
            buzz([200, 150, 200, 150, 200]);
            return;
        }

        var now = System.getTimer();
        var last = _lastSentMs;
        if (last != null && (now - last).abs() < COOLDOWN_MS) {
            return;
        }
        _lastSentMs = now;

        // openWebPage has no completion callback: the watch cannot know whether
        // the notification appeared, let alone whether the phone locked.
        Communications.openWebPage(MARKER_URL, null, null);
        _view.showRequested();
        buzz([100]);
    }

    // Alternating on/off durations in ms, starting with "on".
    private function buzz(pattern as Array<Number>) as Void {
        var profiles = [] as Array<Attention.VibeProfile>;
        for (var i = 0; i < pattern.size(); i++) {
            profiles.add(new Attention.VibeProfile(i % 2 == 0 ? 100 : 0, pattern[i]));
        }
        Attention.vibrate(profiles);
    }
}
