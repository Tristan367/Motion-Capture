#!/usr/bin/env bash
# PC side of the phone -> PC video sync. Run after: sudo pacman -S syncthing
# Creates one receive-only folder per phone under inbox/, starts Syncthing as a
# user service, and prints this PC's device ID to enter on each phone.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
if [ $# -gt 0 ]; then PHONES=("$@"); else PHONES=(phoneA phoneB); fi

command -v syncthing >/dev/null || { echo "syncthing not installed: sudo pacman -S syncthing"; exit 1; }
systemctl --user enable --now syncthing.service
for _ in $(seq 30); do syncthing cli show system >/dev/null 2>&1 && break; sleep 1; done

for phone in "${PHONES[@]}"; do
  dir="$ROOT/inbox/$phone"
  mkdir -p "$dir"
  id="mocap-$phone"
  if syncthing cli config folders list | grep -qx "$id"; then
    echo "folder $id already set up"
  else
    syncthing cli config folders add --id "$id" --label "Mocap $phone" --path "$dir"
    syncthing cli config folders "$id" type set receiveonly
    # Check for new files every 10 s as well as on change notifications.
    syncthing cli config folders "$id" rescan-intervals set 10
    echo "added receive-only folder $id -> $dir"
  fi
done

echo
echo "This PC's Syncthing device ID (add it on each phone):"
syncthing cli show system | python3 -c 'import sys,json;print(json.load(sys.stdin)["myID"])'
echo "Web UI: http://127.0.0.1:8384"
echo "Folder IDs to use on the phones: ${PHONES[*]/#/mocap-}"
