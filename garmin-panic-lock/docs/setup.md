# Setup

Steps marked **(check)** are not confirmed for this hardware or iOS build.

## 1. Install the Garmin tools (Mac or Windows, once)

1. Install Java 17 or later:
   - Windows: `winget install EclipseAdoptium.Temurin.21.JDK`, then open a new
     PowerShell window
   - Mac: `brew install --cask temurin`
2. Install the [Connect IQ SDK Manager](https://developer.garmin.com/connect-iq/sdk/)
   and sign in with your Garmin account.
3. On the **SDK** tab, download the latest SDK and make it current. The code was
   compiled with 9.3.1.
4. On the **Devices** tab, download **Forerunner 265**. If yours is the smaller
   265S, download that and change `fr265` to `fr265s` in `watch/manifest.xml` and
   in the build command.

## 2. Create a signing key (once)

Keep it outside the repository. Updates must be signed with the same key.

Windows (PowerShell, using the OpenSSL that comes with Git for Windows):

```powershell
$ssl = "C:\Program Files\Git\usr\bin\openssl.exe"
mkdir "$HOME\garmin-key" -Force; cd "$HOME\garmin-key"
& $ssl genrsa -out developer_key.pem 4096
& $ssl pkcs8 -topk8 -inform PEM -outform DER -in developer_key.pem -out developer_key.der -nocrypt
```

Mac:

```bash
mkdir -p ~/garmin-key && cd ~/garmin-key
openssl genrsa -out developer_key.pem 4096
openssl pkcs8 -topk8 -inform PEM -outform DER -in developer_key.pem -out developer_key.der -nocrypt
```

## 3. Build

Windows (PowerShell, from the folder that holds `garmin-panic-lock`):

```powershell
cd garmin-panic-lock\watch
$sdk = (Get-Content "$env:APPDATA\Garmin\ConnectIQ\current-sdk.cfg" -Raw).Trim()
mkdir bin -Force
& (Join-Path $sdk "bin\monkeyc.bat") -d fr265 -f monkey.jungle -o bin\PanicLock.prg -y "$HOME\garmin-key\developer_key.der" -w -r
```

Mac:

```bash
cd garmin-panic-lock/watch
SDK="$(cat "$HOME/Library/Application Support/Garmin/ConnectIQ/current-sdk.cfg")"
mkdir -p bin
"${SDK%/}/bin/monkeyc" -d fr265 -f monkey.jungle -o bin/PanicLock.prg \
  -y ~/garmin-key/developer_key.der -w -r
```

Expect `BUILD SUCCESSFUL`. Alternatively, use the Monkey C extension in VS Code
and run **Monkey C: Build for Device**.

## 4. Sideload

1. Quit Garmin Express and connect the watch by USB.
2. The watch uses MTP, which Finder cannot open. On a Mac use an MTP client such
   as [OpenMTP](https://openmtp.ganeshrvel.com/). On Windows use File Explorer.
3. Copy `bin/PanicLock.prg` into `GARMIN/Apps` on the watch.
4. Unplug it. **Panic Lock** should be in the activity and app list (press START
   on the watch face).

The `.prg` may vanish from that folder after unplugging. That is normal once the
watch has installed it.

## 5. Prepare the iPhone

1. Check that the watch shows as connected in Garmin Connect.
2. In Settings > Notifications > Garmin Connect, allow notifications, with
   banners on for now.
3. Do not force-quit Garmin Connect.

## 6. See what the notification contains

Do this before choosing a filter.

1. In Shortcuts, create a shortcut and choose Edit > Automation. Under Apps, pick
   **Notification**, then the app **Garmin Connect**. Add no filter.
2. Add **Append to Note** with three lines: the notification's Title, Subtitle
   and Message variables. Do not add Lock Screen yet.
3. Let it run without asking. Apple's guide puts this under the Info button >
   Privacy > **Allow Running When Locked** **(check)**.
4. Go to the Home Screen, open Panic Lock on the watch, and press START.
5. Read the note, and take a screenshot of the notification. **Do not tap it.**

Look for `panic-lock.invalid` in any field. Someone reported that iOS 27.2 could
read the message but not the title or subtitle, so prefer the message.

If nothing contains the marker, press START a few more times and let some
ordinary Garmin Connect notifications arrive. Look for wording that only the web
page request uses. If there is none, Phase 0 has failed its gate.

## 7. Create the lock automation

1. Edit the same shortcut. Next to Garmin Connect, tap the arrow and choose
   **Add Filter**. Match the field and text found above.
2. Replace Append to Note with the single action **Lock Screen**.
3. Test, then continue with [testing.md](testing.md).

Never leave Lock Screen on an unfiltered Garmin Connect trigger. Every Garmin
notification would lock the phone.

## 8. Reach the app faster

- **Hot key (check):** the FR265 manual documents hold UP > System > **Hot Keys**,
  which assigns functions to held buttons. It does not say whether a Connect IQ
  app can be chosen. Look for Panic Lock in the list. If it is there, the
  sequence is hold the hot key, then press START.
- **Favourite:** hold UP > Activities & Apps, add Panic Lock as a favourite and
  move it to the top. The sequence should be START, START, START **(check)**.
