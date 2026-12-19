"""Stage build/web and build Windows Portable ZIP, NSIS Setup EXE, and ONNX Models ZIP."""
import hashlib
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

VERSION = "0.5.0"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # 1. Verify all model SHA-256 checksums
    models = []
    for mf in ["tools/recognizer.sha256", "tools/models.sha256"]:
        for line in Path(mf).read_text(encoding="utf-8").strip().splitlines():
            expected, fpath = line.split()
            actual = sha256(fpath)
            assert actual == expected, f"Checksum mismatch for {fpath}"
            models.append(Path(fpath))
    print(f"Verified {len(models)} asset checksums.", flush=True)

    # 2. Stage clean build/web (exact match to tools/stage.sh)
    web = Path("build/web")
    if web.exists():
        shutil.rmtree(web)
    web.mkdir(parents=True)
    files = (
        list(Path("ui").glob("*.js"))
        + [Path("ui/index.html"), Path("ui/style.css"), Path("ui/mayek.ttf")]
        + list(Path("licenses").glob("*.txt"))
        + models
        + [
            Path("node_modules/onnxruntime-web/dist/ort.wasm.min.js"),
            Path("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.mjs"),
            Path("node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.wasm"),
            Path("node_modules/lamejs/lame.min.js"),
        ]
    )
    for f in files:
        shutil.copy2(f, web / f.name)
    fft_src = Path("node_modules/fft.js/lib/fft.js").read_text(encoding="utf-8")
    fft_clean = "\n".join(l for l in fft_src.splitlines() if "module.exports = FFT" not in l) + "\n"
    (web / "fft.js").write_text(fft_clean, encoding="utf-8")
    print(f"Staged {len(list(web.iterdir()))} files in build/web.", flush=True)

    # 3. Assemble build/windows with verified Electron v39.8.10
    win_dir = Path("build/windows")
    if win_dir.exists():
        shutil.rmtree(win_dir)
    win_dir.mkdir(parents=True)
    with ZipFile("build/electron-v39.8.10-win32-x64.zip", "r") as z:
        z.extractall(win_dir)
    (win_dir / "electron.exe").replace(win_dir / "MayekVoice.exe")
    app_dir = win_dir / "resources/app"
    app_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2("windows/main.js", app_dir / "main.js")
    shutil.copy2("windows/package.json", app_dir / "package.json")
    shutil.copytree(web, app_dir / "web")
    print("Assembled build/windows.", flush=True)

    # 4. Build Portable ZIP + windows/remove-generated.nsh
    dist = Path("dist")
    dist.mkdir(exist_ok=True)
    portable_zip = dist / f"MayekVoice-AI-v{VERSION}-Portable.zip"
    with open("windows/remove-generated.nsh", "w", encoding="utf-8") as f, ZipFile(
        portable_zip, "w", ZIP_DEFLATED, compresslevel=2
    ) as z:
        for p in sorted(win_dir.rglob("*"), reverse=True):
            rel = p.relative_to(win_dir)
            if p.is_file():
                z.write(p, rel)
            rel_win = str(rel).replace("/", "\\")
            op = "Delete" if p.is_file() else "RMDir"
            f.write(f'{op} "$INSTDIR\\{rel_win}"\n')
    print(f"Built {portable_zip} ({portable_zip.stat().st_size / 1048576:.1f} MB)", flush=True)

    # 5. Build Windows Setup EXE via NSIS
    makensis = Path(r"C:\Program Files (x86)\NSIS\makensis.exe")
    if not makensis.exists():
        makensis = Path(r"C:\Program Files\NSIS\makensis.exe")
    assert makensis.exists(), "makensis.exe not found"
    subprocess.run([str(makensis), "/V2", "windows/setup.nsi"], check=True)
    setup_exe = dist / f"MayekVoice-AI-v{VERSION}-Windows-Setup.exe"
    print(f"Built {setup_exe} ({setup_exe.stat().st_size / 1048576:.1f} MB)", flush=True)

    # 6. Build Fine-tuned ONNX Models Pack ZIP
    models_zip = dist / f"MayekVoice-AI-v{VERSION}-Models-ONNX.zip"
    with ZipFile(models_zip, "w", ZIP_DEFLATED, compresslevel=2) as z:
        for m in models:
            z.write(m, f"assets/{m.name}")
        z.write("tools/models.sha256", "tools/models.sha256")
        z.write("tools/recognizer.sha256", "tools/recognizer.sha256")
    print(f"Built {models_zip} ({models_zip.stat().st_size / 1048576:.1f} MB)", flush=True)

    # 7. Write SHA256SUMS.txt
    sums = []
    for art in [portable_zip, setup_exe, models_zip]:
        sums.append(f"{sha256(art)}  {art.name}")
    (dist / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print("SHA256SUMS.txt:\n" + "\n".join(sums), flush=True)


if __name__ == "__main__":
    main()
