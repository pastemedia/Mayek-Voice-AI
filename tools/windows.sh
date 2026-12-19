#!/bin/bash
set -eu
mkdir -p dist build/windows
unzip -oq "$ELECTRON_ZIP" -d build/windows
mv build/windows/electron.exe build/windows/MayekVoice.exe
mkdir -p build/windows/resources/app
cp windows/{main.js,package.json} build/windows/resources/app/
rm -rf build/windows/resources/app/web
cp -r build/web build/windows/resources/app/
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
base=Path('build/windows')
with open('windows/remove-generated.nsh','w') as f, ZipFile('dist/MayekVoice-AI-v0.5.0-Portable.zip','w',ZIP_DEFLATED,compresslevel=2) as z:
 for p in sorted(base.rglob('*'),reverse=True):
  rel=p.relative_to(base)
  if p.is_file():z.write(p,rel)
  print('Delete' if p.is_file() else 'RMDir','"$INSTDIR\\'+str(rel).replace('/','\\')+'"',file=f)
PY
"$NSISDIR/linux/makensis" -V2 windows/setup.nsi
