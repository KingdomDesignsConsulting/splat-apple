#!/bin/bash
# Headless only. Never modify the adjacent verified Library or the signed app.
set -euo pipefail
umask 077
[[ $# == 1 ]] || { echo 'Usage: bash smoke.sh <build directory>' >&2; exit 64; }
dest=$(cd -P -- "$1" && pwd)
app="$dest/Splat Apple.app"
binary="$app/Contents/MacOS/SplatApple"
library="$dest/Library"
[[ -x $binary && -d $library && ! -L $library ]]
/usr/bin/plutil -lint "$app/Contents/Info.plist"
/usr/bin/codesign --verify --strict --verbose=2 "$app"
[[ $(/usr/bin/lipo -archs "$binary") == arm64 ]]
[[ -z $(/usr/bin/find "$app" \( -name '*.splat' -o -name '*.png' -o -name catalog.json -o -name '*.py' -o -type l \) -print) ]]
(cd "$dest" && /usr/bin/shasum -a 256 -c Build/sha256.txt)
logs=$(/usr/bin/mktemp -d "$dest/Build/smoke.XXXXXXXX")
tmp=$(/usr/bin/mktemp -d "$logs/negative fixtures.XXXXXXXX")
# Only the fresh private copies below are disposable. Preserve failures intact.
printf 'Smoke logs %s\n' "$logs"
"$binary" --verify "$library" > "$logs/original.log" 2>&1
cat "$logs/original.log"
/usr/bin/grep -Fxq "Verified 8 frames" "$logs/original.log"
reject() {
    local name=$1 code
    if "$binary" --verify "$tmp/$name" > "$logs/$name.log" 2>&1; then
        echo "Accepted invalid fixture $name" >&2
        exit 1
    else
        code=$?
    fi
    [[ $code == 1 ]] && /usr/bin/grep -q "^Verification failed:" "$logs/$name.log" || { echo "Expected verification failure, got exit $code on $name" >&2; exit 1; }
    printf 'Rejected %s with exit %d\n' "$name" "$code"
}
for name in corrupt-checkpoint corrupt-frame corrupt-catalog missing-frame linked-checkpoint; do
    /bin/cp -RX "$library" "$tmp/$name"
done
printf '\000' | /bin/dd of="$tmp/corrupt-checkpoint/room.splat" bs=1 count=1 conv=notrunc 2>/dev/null
printf '\000' | /bin/dd of="$tmp/corrupt-frame/kitchen-3.png" bs=1 count=1 conv=notrunc 2>/dev/null
printf ' ' >> "$tmp/corrupt-catalog/catalog.json"
mv "$tmp/missing-frame/room-0.png" "$tmp/omitted.png"
mv "$tmp/linked-checkpoint/kitchen.splat" "$tmp/real.splat"
ln -s ../real.splat "$tmp/linked-checkpoint/kitchen.splat"
for name in corrupt-checkpoint corrupt-frame corrupt-catalog missing-frame linked-checkpoint; do
    reject "$name"
done
(cd "$dest" && /usr/bin/shasum -a 256 -c Build/sha256.txt)
[[ $tmp == "$logs"/negative\ fixtures.???????? ]]
/bin/rm -r "$tmp"
echo 'PASS headless verification and five negative fixtures'
