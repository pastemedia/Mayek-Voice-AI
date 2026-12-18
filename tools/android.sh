#!/bin/bash
set -eu
export PATH="$JAVA_HOME/bin:$BUILD_TOOLS:$PATH"
rm -rf build/classes build/dex
mkdir -p build/{classes,dex} dist
javac --release 8 -classpath "$ANDROID_JAR" -d build/classes android/MainActivity.java
d8 --min-api 26 --lib "$ANDROID_JAR" --output build/dex $(find build/classes -name '*.class')
aapt package -f -S android/res -M android/AndroidManifest.xml -I "$ANDROID_JAR" -F build/app.apk
python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile('build/app.apk','a') as apk:
 apk.write('build/dex/classes.dex','classes.dex')
 for f in Path('build/web').iterdir():
  apk.write(f,'assets/'+f.name)
PY
zipalign -f 4 build/app.apk build/aligned.apk
if [ -z "${KEYSTORE:-}" ];then
  KEYSTORE=build/preview.jks
  export SIGN_PASS=android
  test -f "$KEYSTORE" || keytool -genkeypair -alias preview -keystore "$KEYSTORE" -storepass:env SIGN_PASS -keyalg RSA -keysize 3072 -validity 3650 -dname "CN=Mayek Voice Development"
fi
apksigner sign --ks "$KEYSTORE" --ks-pass env:SIGN_PASS --out dist/MayekVoice-AI-v0.4.0-Android.apk build/aligned.apk
apksigner verify --verbose dist/MayekVoice-AI-v0.4.0-Android.apk
aapt dump badging dist/MayekVoice-AI-v0.4.0-Android.apk | head -12
