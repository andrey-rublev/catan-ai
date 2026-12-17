#!/usr/bin/env bash
# Normalize CRLF from Windows checkouts once.
if [[ -z ${BASH_EXECUTION_STRING:-} && $(head -n1 "$0") == *$'\r' ]]; then exec bash -c "$(tr -d '\r' < "$0")" "$0" "$@"; fi #
# Foreground supervisor. Closing the Windows parent's stdin also closes the desktop.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
venv="$HOME/catan-bridge-venv"
if [[ ${1:-} == --check ]]; then
  for tool in Xvfb xdpyinfo openbox x11vnc websockify google-chrome flock; do
    command -v "$tool" >/dev/null
  done
  test -f /usr/share/novnc/vnc.html
  "$venv/bin/python" -c 'import catan.bridge, playwright.sync_api, msgpack, torch; assert torch.version.cuda is None'
  exit
fi
[[ ${1:-} == --screen && ${2:-} =~ ^[123]$ ]] || exit 2
n=$2
dir="$HOME/.local/state/catan-bridge/$n"
mkdir -p "$dir"
export DISPLAY=":9$n" XDG_SESSION_TYPE=x11
unset WAYLAND_DISPLAY
vnc=$((5900+n))
view=$((6080+n))
cdp=$((9220+n))
# Only target processes carrying this screen's private run identifier, even on PID reuse.
cleanup() {
  [[ -s "$dir/run" ]] || return 0
  local marker
  marker=$(cat "$dir/run")
  for file in /proc/[0-9]*/environ; do
    if grep -Fzxq "TIDEHOLD_SCREEN=$marker" "$file" 2>/dev/null; then
      pid=${file#/proc/}
      kill -TERM "${pid%/*}" 2>/dev/null || true
    fi
  done
}
if [[ ${3:-} == --stop ]]; then
  cleanup
  exit
fi
exec 9>"$dir/lock"
flock -n 9 || { echo "Screen $n is busy"; exit 1; }
if [[ -s "$dir/run" ]]; then cleanup; sleep 1; fi
[[ ${3:-} != --clean ]] || exit 0
cat /proc/sys/kernel/random/uuid > "$dir/run"
export TIDEHOLD_SCREEN
TIDEHOLD_SCREEN=$(cat "$dir/run")
trap cleanup EXIT
trap 'exit 130' TERM INT HUP
# Don't inherit the supervisor lock in child processes.
start() {
  "$@" </dev/null >>"$dir/screen.log" 2>&1 9>&- &
  children+=("$!")
}
children=()
profile="$HOME/.local/share/catan-bridge/screen-$n"
mkdir -p "$profile"
start Xvfb "$DISPLAY" -screen 0 1600x900x24 -nolisten tcp
for _ in {1..50}; do xdpyinfo >/dev/null 2>&1 && break; sleep .1; done
kill -0 "${children[0]}"
xdpyinfo >/dev/null
start openbox
start x11vnc -display "$DISPLAY" -listen 127.0.0.1 -no6 -rfbport "$vnc" -forever -shared -nopw -quiet
start websockify --web /usr/share/novnc "127.0.0.1:$view" "127.0.0.1:$vnc"
start google-chrome --user-data-dir="$profile" --no-first-run --no-default-browser-check \
  --start-maximized --mute-audio --ozone-platform=x11 --remote-debugging-address=127.0.0.1 \
  --enable-unsafe-swiftshader --use-gl=angle --use-angle=swiftshader \
  --remote-debugging-port="$cdp" about:blank
while true; do
  for pid in "${children[@]}"; do kill -0 "$pid" || exit 1; done
  read -r -t 1 _ && break
  [[ $? -gt 128 ]] || break
done
