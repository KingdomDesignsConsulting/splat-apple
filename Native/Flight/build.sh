#!/bin/bash
# Build from this directory and an approved private library. No network or changes to older apps.
set -euo pipefail
umask 077
[[ $# == 3 && -d "$1" && ! -L "$1" && ! -e "$2" && ! -L "$2" && -f "$3" ]]
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir -m 700 "$2"
dest=$(cd "$2" && pwd -P)
app="$dest/Splat Apple.app"
mkdir -p "$app/Contents/MacOS" "$dest/Library" "$dest/Checks"
for f in room.bin room.json kitchen.bin kitchen.json; do
    [[ -f "$1/$f" && ! -L "$1/$f" ]]
    cp -X "$1/$f" "$dest/Library/$f"
    chmod 600 "$dest/Library/$f"
done
cp "$3" "$dest/Checks/Pins.swift"
cat > "$app/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.kingdomdesignsconsulting.splatapple.flight</string>
<key>CFBundleExecutable</key><string>SplatApple</string>
<key>CFBundleName</key><string>Splat Apple</string>
<key>CFBundleDisplayName</key><string>Splat Apple</string>
<key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>0.6</string>
<key>CFBundleVersion</key><string>550</string>
<key>LSMinimumSystemVersion</key><string>14.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PLIST
plutil -lint "$app/Contents/Info.plist"
bin="$app/Contents/MacOS/SplatApple"
xcrun swiftc -O -whole-module-optimization -parse-as-library -module-name SplatApple -target arm64-apple-macosx14.0 -sdk "$(xcrun --sdk macosx --show-sdk-path)" "$here"/*.swift "$dest/Checks/Pins.swift" -o "$bin"
codesign --sign - --timestamp=none "$app"
codesign --verify --strict --deep "$app"
[[ $(lipo -archs "$bin") == arm64 ]]
"$bin" --verify
(cd "$dest" && shasum -a 256 'Splat Apple.app/Contents/MacOS/SplatApple' 'Splat Apple.app/Contents/Info.plist' Library/* > Checks/sha256.txt)
