# Builds dist\EquirectToUV-v<VERSION>\EquirectToUV.exe on this PC, the same way as the
# Windows build in .github\workflows\build.yml. Needs PyInstaller and ffmpeg on the PATH.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$version = [regex]::Match((Get-Content 'equirect_to_uv_gui_v2.py' -Raw), '(?m)^VERSION = "([\d.]+)"').Groups[1].Value
if (-not $version) { throw 'VERSION not found in equirect_to_uv_gui_v2.py' }
$out = Join-Path $PSScriptRoot "dist\EquirectToUV-v$version"
if (Test-Path $out) { throw "dist\EquirectToUV-v$version already exists. Raise VERSION, or delete that folder to build it again." }

# The real programs, not the small launchers some package managers put on the PATH.
$ffmpeg = foreach ($name in 'ffmpeg', 'ffprobe') {
    $exe = Get-Command "$name.exe" -ErrorAction SilentlyContinue
    if (-not $exe) { throw "$name.exe is not on the PATH." }
    $exe.Source
}

# Python tools log to stderr, which must not count as a failure here.
$ErrorActionPreference = 'Continue'
python version_info.py
python -m PyInstaller --noconfirm --windowed --log-level WARN --name EquirectToUV `
    --distpath build\dist --workpath build\work --specpath build `
    --icon "$PSScriptRoot\icon.ico" --version-file "$PSScriptRoot\version.txt" `
    --add-data "$PSScriptRoot\icon.ico;." --add-data "$PSScriptRoot\fonts;fonts" `
    --add-binary "$($ffmpeg[0]);." --add-binary "$($ffmpeg[1]);." equirect_to_uv_gui_v2.py
if ($LASTEXITCODE -or -not (Test-Path build\dist\EquirectToUV\EquirectToUV.exe)) { throw 'Build failed.' }
$ErrorActionPreference = 'Stop'

New-Item -ItemType Directory -Force dist | Out-Null
Move-Item build\dist\EquirectToUV $out
& "$out\_internal\ffmpeg.exe" -hide_banner -version | Select-Object -First 1
"Built dist\EquirectToUV-v$version\EquirectToUV.exe"
