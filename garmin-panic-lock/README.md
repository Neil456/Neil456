# Garmin Panic Lock

Press START on a Forerunner 265 and have your own paired iPhone lock its screen,
over Bluetooth only.

> **Status: unproven experiment.** The watch code passes the SDK 9.3.1
> strict type check, but against a hand-written stand-in for Garmin's `fr265`
> device file, which needs a Garmin login. Nothing has run on a watch or an
> iPhone yet. Do not rely on it until the gate in
> [docs/testing.md](docs/testing.md) passes on your hardware.

```text
START button -> Connect IQ app -> Communications.openWebPage()
  -> Bluetooth -> Garmin Connect posts an iPhone notification
  -> iOS 27 Shortcuts automation -> Lock Screen
```

This is Phase 0: no custom iPhone app. A companion app (Phase 1) is only worth
building if Phase 0 fails its gate.

- [docs/setup.md](docs/setup.md): build, sideload, create the automation
- [docs/testing.md](docs/testing.md): gate, test matrix, trial log

## What the watch tells you

| Screen | Vibration | Meaning |
|---|---|---|
| `Requested #3 14:02:11` | one short | Handed to the Bluetooth link. **Not** proof of a notification or a lock. |
| `No phone` | three long | Watch reports no phone connection. Nothing sent. |

Only the physical START button sends. Screen taps are ignored, and so are
repeat presses within 2 seconds.

## Limits

- Whoever holds the phone can turn off Bluetooth, and then this does nothing.
- It equals pressing the side button. Face ID can unlock the phone again if it
  is pointed at your face.
- Any app that can make Garmin Connect post the same marker text would also lock
  the phone. The effect is limited to an unwanted lock.
