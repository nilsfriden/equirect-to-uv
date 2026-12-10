# <img src="docs/icon.png" width="48" align="top" alt=""> Equirect to UV

Remaps equirectangular 360° video and cylindrical panoramas into UV-layout textures for projection mapping.

Built for [Dataton Watchout](https://www.dataton.com/watchout) projection rooms with custom OBJ geometry, but works with any UV-mapped 3D surface.

![Equirect to UV window](docs/screenshot.png)

## What it does

Takes Insta360 footage (or any equirectangular video) and pre-warps it into a UV texture layout defined by an OBJ file. The output drops straight into your projection mapping timeline as a layer alongside other UV-layout content.

Also supports cylindrical panoramas from standard cameras with adjustable HFOV.

## Features

- **Equirectangular & Panoramic** input modes
- **Room view:** look around inside the 3D geometry with the content in place
- **UV layout view:** see the actual output, with an optional UV guide on top
- **Pan, tilt and roll** sliders: type a value, Shift-drag for fine steps, double-click to reset
- **Keyframe animation** with smoothstep interpolation
- **ProRes output** (Proxy through 4444 XQ), stored and tagged as BT.709. Clips with more than 8 bits (10-bit HEVC, ProRes, 16-bit stills) keep them through the render
- **Quality** setting: Fast (bilinear), Sharp (bicubic) or Best (bicubic, four samples per pixel, which keeps
  thin lines and small detail from breaking up where the picture is shrunk)
- **Mirror & Rotate** for UV coordinate space matching
- Saves/loads remap tables for fast batch processing
- Remembers OBJ and guide paths between sessions

## Requirements

- Python 3.10+
- ffmpeg in PATH
- Dependencies: `opencv-python-headless`, `numpy`, `Pillow`

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Make sure ffmpeg is available
ffmpeg -version

# Launch
python equirect_to_uv_gui_v2.py
```

## Usage

1. Load your room OBJ file
2. Load an equirectangular video clip (or panoramic image/video)
3. Choose input mode (Equirectangular or Panoramic)
4. Adjust pan, tilt and roll in the room view until the content lines up
5. Switch to UV layout to check the output
6. Click Render. The result is a ProRes .mov

Decode is the size the clip is brought to before it is remapped. It is set to the clip's own size when you
load one, which is the sharpest. The picture goes on for two pixels past the edge of each UV island, so that
no black is blended in along the seams when the texture is shown.

## Pre-built binaries

Download from [Releases](../../releases). ffmpeg is included, so there is nothing else to install.

On Windows: unzip `EquirectToUV-Windows.zip` anywhere and run `EquirectToUV.exe` in the folder. Keep the
`_internal` folder next to it.

On a Mac: the app is for Apple silicon (M1 or later) and macOS 15 or later. It is not signed with an Apple
developer certificate, so macOS blocks it the first time. Open it once, then go to System Settings,
Privacy & Security, and click Open Anyway.

## Building from source

On Windows, run `.\build.ps1`. It builds `dist\EquirectToUV-v<version>\EquirectToUV.exe` with the
ffmpeg found on the PATH. On a Mac, run `bash build_mac.sh`. Both need `pip install pyinstaller` and ffmpeg.
Pushing a version tag builds both on GitHub (`.github/workflows/build.yml`) and makes the release.

## License

MIT
