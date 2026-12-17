#!/usr/bin/env bash
# Wait for the engine agent, then run bots/rl/ui agents in parallel.
cd "$(dirname "$0")/.."
until grep -qE 'DONE|FAILED' logs/agents/engine.status.log 2>/dev/null; do sleep 60; done
grep -q DONE logs/agents/engine.status.log || { echo "engine failed; not starting phase 2"; exit 1; }
python -u tools/astra.py run tasks/02_bots.md --name bots &
sleep 30
python -u tools/astra.py run tasks/03_rl.md --name rl &
sleep 30
python -u tools/astra.py run tasks/04_ui.md --name ui &
wait
echo "phase 2 finished"; grep -h -E 'DONE|FAILED' logs/agents/{bots,rl,ui}.status.log
