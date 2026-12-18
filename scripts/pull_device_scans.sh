#!/bin/zsh
# Pull every saved PhotoPhantom scan from the iPhone "svin" into ~/Documents/PhotoPhantom_Scans
# and keep a timestamped copy, so scans survive reinstall / app deletion.
# Usage: scripts/pull_device_scans.sh [device]
set -u
DEV="${1:-svin}"
DEST="$HOME/Documents/PhotoPhantom_Scans"
STAMP=$(date +%Y%m%d-%H%M%S)
TMP=$(mktemp -d)
xcrun devicectl device copy from --device "$DEV" --source Documents --domain-type appDataContainer \
  --domain-identifier com.wescan.scanner --destination "$TMP/" >/dev/null 2>&1 || {
  echo "pull failed: device locked/disconnected or app not installed"; rm -rf "$TMP"; exit 1; }
if [[ ! -d "$TMP/Scans" ]]; then
  echo "no Documents/Scans folder on device (app container found at $TMP)"; ls "$TMP"; exit 0
fi
mkdir -p "$DEST"
rsync -a --ignore-existing "$TMP/Scans/" "$DEST/scans/" 2>/dev/null || cp -R "$TMP/Scans/"* "$DEST/"
mkdir -p "$DEST/snapshots"
cp -R "$TMP/Scans" "$DEST/snapshots/$STAMP"
echo "pulled $(ls "$TMP/Scans" | wc -l | tr -d ' ') scans -> $DEST/scans (snapshot $STAMP)"
rm -rf "$TMP"
