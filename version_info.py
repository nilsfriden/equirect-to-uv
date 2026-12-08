"""Writes version.txt: the details Windows shows under Properties for EquirectToUV.exe.
The Windows build hands it to PyInstaller. A program with no such details looks more like malware to virus scanners."""
import re

version = re.search(r'^VERSION = "([0-9.]+)"', open('equirect_to_uv_gui_v2.py', encoding='utf-8').read(), re.M).group(1)
numbers = tuple(([int(n) for n in version.split('.')] + [0, 0, 0])[:4])
details = {
    'CompanyName': 'Nils Fridén',
    'FileDescription': 'Equirect to UV',
    'FileVersion': version,
    'InternalName': 'EquirectToUV',
    'LegalCopyright': 'Copyright © 2026 Nils Fridén. MIT License.',
    'OriginalFilename': 'EquirectToUV.exe',
    'ProductName': 'Equirect to UV',
    'ProductVersion': version,
}
strings = ', '.join(f'StringStruct({name!r}, {text!r})' for name, text in details.items())
with open('version.txt', 'w', encoding='utf-8') as out:
    out.write(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}),
  kids=[StringFileInfo([StringTable('040904B0', [{strings}])]),
        VarFileInfo([VarStruct('Translation', [1033, 1200])])])
""")
