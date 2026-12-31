# Hardware tests

The Garmin simulator cannot answer any of these questions.

## Gate

Phase 0 passes only if all four hold. Stop at the first failure and note exactly
what you saw.

| # | Question | How | Result |
|---|---|---|---|
| 1 | Does START produce a Garmin Connect notification? | Setup step 6 | |
| 2 | Does it still, offline? | Turn Wi-Fi and Mobile Data off in **Settings** (Control Centre does not fully turn Wi-Fi off). Keep Bluetooth on. | |
| 3 | Can a filter tell it apart from other Garmin notifications? | Let an ordinary one arrive. The phone must stay unlocked. | |
| 4 | Does it lock with no tap, every time? | 20 trials below | |

Question 4 is the main risk. A developer reported on
[Apple's forums](https://developer.apple.com/forums/thread/852334) that on iOS
27.0.1 the notification trigger silently skipped some delivered notifications. If
that happens here, Phase 1 uses the same trigger and may have the same problem.

When a trial fails, look in Notification Centre:

- **No notification:** the Garmin or Bluetooth half failed. Phase 1 could help.
- **Notification, but no lock:** the iOS half failed. Test Phase 1's local
  notification by itself before building the rest of it.

## 20 trials

Film the watch and phone together. Unlock the phone, open another app, press
START once and wait 10 seconds. Leave at least 10 seconds between trials. The
watch shows a trial number and time to match against the video.

Latency runs from the button press to the lock. Confirm each lock by waking the
phone with your face out of view: it must ask for Face ID or the passcode. A dark
screen alone is not a pass.

| Trial | Latency (s) | Locked? | Notification seen? | Notes |
|---|---|---|---|---|
| 1 | | | | |

Report the success rate, median, worst case and every failure. The target is
under 2 seconds.

## Conditions

Run these after the gate passes, offline, at least three times each.

| Condition | Expected | Result |
|---|---|---|
| 2 m and 5 m away | Locks | |
| Garmin Connect in background for 1, 10, 30 min | Find out | |
| Garmin Connect in foreground | Find out | |
| Focus on | Find out | |
| Low Power Mode on | Find out | |
| Garmin Connect banners off | Find out | |
| Watch display timed out inside the app, then START | Find out: may only wake it | |
| Garmin Connect force-quit | Record, no promise | |
| Phone rebooted, before and after first unlock | Record, no promise | |
| Watch app closed and reopened | Locks | |
| Phone Bluetooth off, press START | `No phone`, no lock | |
| Then Bluetooth back on, no press, wait 2 min | **No late lock** | |
| Press START while walking out of range, then return | **No late lock** | |
| START pressed 5 times quickly | One request | |
| Screen tap in the watch app | Nothing sent | |

If a late lock happens, Phase 0 cannot fix it: `openWebPage` has no expiry or
cancel. That would be a reason to move to Phase 1.
