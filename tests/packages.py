from pathlib import Path
from zipfile import ZipFile
import hashlib, mmap, zlib,sys
def digest(f):
    return hashlib.file_digest(f,'sha256').digest()

for package,prefix in [('Android.apk','assets/'),('Portable.zip','resources/app/web/')]:
    with ZipFile('dist/MayekVoice-AI-v0.3-'+package) as z:
        for f in Path('build/web').iterdir():
            with z.open(prefix+f.name) as content, f.open('rb') as original:
                assert digest(original)==digest(content), f.name
        assert all(not x.endswith(('.jks','.parquet','.wav')) for x in z.namelist())
        assert z.testzip() is None
        print(package,'all assets matched, archive verified',flush=True)
if '--installer' in sys.argv:
    with open('dist/MayekVoice-AI-v0.3-Windows-Setup.exe','rb') as f:
        b=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        assert b[:2]==b'MZ' and b[-4:]==zlib.crc32(memoryview(b)[512:-4]).to_bytes(4,'little')
        print('Installer CRC verified')
