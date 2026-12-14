#!/bin/bash
# Local Apple Silicon build. Keep the private library outside the signed bundle.
set -euo pipefail
umask 077
[[ $# == 2 ]] || { echo 'Usage: bash build.sh <new directory> <existing library>' >&2; exit 64; }
here=$(cd -P -- "$(dirname "$0")" && pwd)
[[ -d $2 && ! -L $2 ]] || { echo 'A real library directory is required.' >&2; exit 1; }
library=$(cd -P -- "$2" && pwd)
files=(catalog.json room.splat kitchen.splat room-{0..3}.png kitchen-{0..3}.png)
for name in "${files[@]}"; do
    [[ -s $library/$name && -f $library/$name && ! -L $library/$name ]] ||
        { echo "Missing, empty or linked input $name" >&2; exit 1; }
done
# Atomic fresh destination. A failed build remains available for diagnosis.
mkdir -m 700 -- "$1"
dest=$(cd -P -- "$1" && pwd)
app="$dest/Splat Apple.app"
contents="$app/Contents"
binary="$contents/MacOS/SplatApple"
mkdir -p "$contents/MacOS" "$dest/Build/ModuleCache" "$dest/Library"
cat > "$contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleIdentifier</key><string>com.kingdomdesignsconsulting.splatapple.local</string>
    <key>CFBundleExecutable</key><string>SplatApple</string>
    <key>CFBundleName</key><string>Splat Apple</string>
    <key>CFBundleDisplayName</key><string>Splat Apple</string>
    <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
    <key>CFBundlePackageType</key><string>APPL</string>
    <key>CFBundleShortVersionString</key><string>0.1.0</string>
    <key>CFBundleVersion</key><string>476</string>
    <key>LSMinimumSystemVersion</key><string>14.0</string>
    <key>NSHighResolutionCapable</key><true/>
    <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST
/usr/bin/plutil -lint "$contents/Info.plist"
sdk=$(/usr/bin/xcrun --sdk macosx --show-sdk-path)
swiftc=$(/usr/bin/xcrun --sdk macosx --find swiftc)
sources=("$here"/*.swift)
[[ -f ${sources[0]} ]] || { echo 'Missing Swift sources.' >&2; exit 1; }
"$swiftc" --version
"$swiftc" -parse-as-library -module-name SplatApple -O -target arm64-apple-macosx14.0 \
    -sdk "$sdk" -module-cache-path "$dest/Build/ModuleCache" "${sources[@]}" -o "$binary"
/usr/bin/codesign --sign - --timestamp=none "$app"
/usr/bin/codesign --verify --strict --verbose=2 "$app"
[[ $(/usr/bin/lipo -archs "$binary") == arm64 ]]
/usr/bin/otool -L "$binary" > "$dest/Build/dependencies.txt"
for name in "${files[@]}"; do
    /bin/cp -X "$library/$name" "$dest/Library/$name"
    chmod 600 "$dest/Library/$name"
    /usr/bin/cmp "$library/$name" "$dest/Library/$name"
done
(cd "$dest" && /usr/bin/shasum -a 256 'Splat Apple.app/Contents/MacOS/SplatApple' \
    'Splat Apple.app/Contents/Info.plist' Library/* > Build/sha256.txt)
printf 'Built %s\n' "$app"
