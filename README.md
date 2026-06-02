# EquirectToUV

Remaps equirectangular 360° video and cylindrical panoramas into UV-layout textures for projection mapping.

Built for [Dataton Watchout](https://www.dataton.com/watchout) projection rooms with custom OBJ geometry, but works with any UV-mapped 3D surface.

## What it does

Takes Insta360 footage (or any equirectangular video) and pre-warps it into a UV texture layout defined by an OBJ file. The output drops straight into your projection mapping timeline as a layer alongside other UV-layout content.

Also supports cylindrical panoramas from standard cameras with adjustable HFOV.

## Features

- **Equirectangular & Panoramic** input modes
- **Room View** — orbit camera inside the 3D geometry with content preview
- **UV Layout View** — see the actual output with optional UV guide overlay
- **Pan / Tilt / Roll** with numeric input for precision
- **Keyframe animation** with smoothstep interpolation
- **ProRes output** (Proxy through 4444 XQ)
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
4. Adjust Pan/Tilt/Roll in Room View until content aligns
5. Switch to UV Layout to verify the output
6. Hit Render — outputs ProRes .mov

## Pre-built binaries

Download from [Releases](../../releases). Includes bundled ffmpeg — no installation needed.

## Building from source

```bash
pip install pyinstaller
# See .github/workflows/build.yml for platform-specific build commands
```

## License

MIT
