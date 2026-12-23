# Trislice

[Install](#install) · [Open a scan](#open-a-scan) · [Controls](#controls) · [Supported files](#supported-files) ·
[Development](#development)

A small, fast DICOM viewer for Windows, macOS and Linux. It shows CT, MR and similar scans as linked axial, coronal and
sagittal planes (3D MPR) next to a 3D rendering. Everything stays on your computer: Trislice never uses the network and
saves nothing.

> **Not a medical device.** Trislice is not validated for diagnosis or treatment decisions.

![Trislice showing the built-in human skull CT scan](assets/screenshot.png)

## Install

The installers are not signed with a paid certificate, so Windows and macOS warn about files downloaded with a browser.
Downloading them with the commands below avoids that warning.

**Windows** (PowerShell):

```powershell
curl.exe -fLO https://github.com/kaufmann-dev/trislice/releases/latest/download/trislice-windows-x64-setup.exe
.\trislice-windows-x64-setup.exe
```

**macOS** 11 or newer, Apple Silicon and Intel (then drag Trislice into Applications):

```sh
curl -fLO https://github.com/kaufmann-dev/trislice/releases/latest/download/trislice-macos-universal.dmg
open trislice-macos-universal.dmg
```

**Fedora:**

```sh
sudo dnf install https://github.com/kaufmann-dev/trislice/releases/latest/download/trislice-linux-x86_64.rpm
```

**Debian and Ubuntu:**

```sh
curl -fLO https://github.com/kaufmann-dev/trislice/releases/latest/download/trislice-linux-amd64.deb
sudo apt install ./trislice-linux-amd64.deb
```

**Other Linux:** download [`trislice-linux-x86_64.AppImage`][appimage], run `chmod +x` on it and start it.

If you used a browser and see the warning:

- **Windows:** choose **More info**, then **Run anyway**.
- **macOS:** open **System Settings**, **Privacy & Security**, and choose **Open Anyway**.

## Open a scan

Choose **Open folder…** or drop a folder onto the window. Subfolders are searched too, and file names do not matter, so
patient CDs work as they are. From a terminal, use `trislice <folder>`.

No scans on hand? Click **Try example scan** on the start screen (or **Example** in the toolbar) to open a built-in 3D
human skull CT scan offline — a cropped subset of the Visible Human Male CT dataset, Courtesy of the U.S. National
Library of Medicine (not endorsed by NLM).

## Controls

| Action                       | Image planes            | 3D view              |
| ---------------------------- | ----------------------- | -------------------- |
| Drag                         | Move the crosshair      | Rotate               |
| Wheel, ↑ ↓, Page Up/Down     | Change slice            | Zoom                 |
| Right drag, Alt + drag       | Brightness and contrast | Threshold            |
| Middle drag, Shift + drag    | Pan                     | Pan                  |
| Ctrl/Cmd + drag              | —                       | Roll (free rotation) |
| Ctrl/Cmd + wheel, pinch, + − | Zoom                    | Zoom                 |
| Double-click, Space          | Maximize or restore     | Maximize or restore  |

`1` to `4` select the CT windows soft tissue, bone, lung and brain. `C` toggles crosshairs, `L` toggles orientation
labels, `I` inverts grayscale, `B` toggles the series panel, `R` resets the view and `?` opens the controls reference.

## Supported files

- **Volumes:** series of single slices and multi-frame files, including tilted gantries and repeated phases.
- **Other images:** X-rays, localizers, ultrasound and colour images open in a 2D view, with their overlays.
- **Reports:** written findings and dose reports (DICOM SR) open as text. Embedded PDF files are not supported.
- **Compression:** uncompressed, deflated, run-length, JPEG, JPEG Lossless, JPEG-LS, JPEG 2000 and HTJ2K. Lossy 12-bit
  JPEG is not supported.
- **Graphics:** a driver with Vulkan, Metal, DirectX 12 or OpenGL ES 3. The whole volume has to fit into graphics memory.

## Development

Trislice is written entirely in Rust. [rustup](https://rustup.rs) installs the right version automatically.

```sh
cargo run --release --example phantom -- /tmp/phantom   # writes a synthetic scan
cargo run --release -- /tmp/phantom
cargo test
```

The tests need a graphics driver. A software one such as Mesa's Lavapipe is enough.

To release, set the version in `Cargo.toml`, commit, and push a matching tag such as `v0.1.0`. The workflow then builds
and publishes all installers. If GitHub has no free Mac runner, the release goes out without the `.dmg`; rerun the
failed jobs of that run later to add it.

[appimage]: https://github.com/kaufmann-dev/trislice/releases/latest/download/trislice-linux-x86_64.AppImage
