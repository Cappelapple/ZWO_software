# -*- mode: python ; coding: utf-8 -*-
# Build:  .venv\Scripts\pyinstaller zwo_widefield.spec
# Output: dist\ZWO_Widefield\ZWO_Widefield.exe  (run with --sim to preselect the simulator)

a = Analysis(
    ['run_widefield.py'],
    binaries=[('ASICamera2.dll', '.')],
    hiddenimports=['astropy.io.fits'],
    excludes=['tkinter', 'matplotlib', 'IPython'],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='ZWO_Widefield',
    console=False,          # errors go to the in-app message box and ~/.zwo_widefield/logs
    upx=False,
)
coll = COLLECT(exe, a.binaries, a.datas, upx=False, name='ZWO_Widefield')
