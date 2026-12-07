#!/bin/bash
# Builds dist/EquirectToUV.app and dist/EquirectToUV-macOS.zip. Needs pyinstaller and ffmpeg.
set -e
cd "$(dirname "$0")"
version=$(sed -n 's/^VERSION = "\([0-9.]*\)".*/\1/p' equirect_to_uv_gui_v2.py)

# A normal app bundle, not --onefile: a one-file app unpacks itself at every start.
python3 -m PyInstaller --noconfirm --windowed --name EquirectToUV --icon icon.icns \
  --osx-bundle-identifier com.github.nilsfriden.equirect-to-uv \
  --add-data "fonts:fonts" \
  --add-binary "$(which ffmpeg):." --add-binary "$(which ffprobe):." \
  equirect_to_uv_gui_v2.py

app=dist/EquirectToUV.app
plist=$app/Contents/Info.plist

# The oldest macOS that everything in the bundle runs on.
oldest=$(find "$app/Contents" -type f \( -name "*.dylib" -o -name "*.so" -o -name "ffmpeg" \) \
  -exec vtool -show-build {} \; 2>/dev/null | awk '$1 == "minos" {print $2}' | sort -V | tail -1)

set_key() {
  /usr/libexec/PlistBuddy -c "Delete :$1" "$plist" 2>/dev/null || true
  /usr/libexec/PlistBuddy -c "Add :$1 string $2" "$plist"
}
set_key CFBundleShortVersionString "$version"
set_key CFBundleName "Equirect to UV"
set_key CFBundleDisplayName "Equirect to UV"
set_key LSMinimumSystemVersion "$oldest"
set_key ATSApplicationFontsPath fonts     # macOS loads the fonts in Resources/fonts for the app
codesign --force --sign - "$app"          # the changes above need a new signature
codesign --verify --deep --strict "$app"
"$app/Contents/Frameworks/ffmpeg" -hide_banner -version

rm -f dist/EquirectToUV-macOS.zip
ditto -c -k --keepParent "$app" dist/EquirectToUV-macOS.zip   # keeps the links; zip -r would not
echo "v$version for $(uname -m), needs macOS $oldest or later"
