#!/usr/bin/env bash
# Normalize CRLF from Windows checkouts once.
if [[ -z ${BASH_EXECUTION_STRING:-} && $(head -n1 "$0") == *$'\r' ]]; then exec bash -c "$(tr -d '\r' < "$0")" "$0" "$@"; fi #
set -euo pipefail
cd "$(dirname "$0")/.."
venv="$HOME/catan-bridge-venv"
pins=scripts/wsl-constraints.txt
echo "Enter your Ubuntu password at the sudo prompt."
sudo apt-get update
sudo env DEBIAN_FRONTEND=noninteractive apt-get install -y xvfb x11-utils openbox \
  x11vnc novnc websockify fonts-noto-core fonts-liberation python3-venv wget
if ! command -v google-chrome >/dev/null; then
  deb=$(mktemp --suffix=.deb)
  trap 'rm -f "$deb"' EXIT
  wget -O "$deb" https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb
  sudo apt-get install -y "$deb"
fi
[[ -x "$venv/bin/python" ]] || python3 -m venv "$venv"
pip=("$venv/bin/python" -m pip install)
"${pip[@]}" --upgrade pip
"${pip[@]}" -c "$pins" --index-url https://download.pytorch.org/whl/cpu torch
"${pip[@]}" -c "$pins" -e '.[bridge]'
bash scripts/wsl_screen.sh --check
echo 'Ready. Refresh setup in Tidehold.'
