#!/bin/bash
# Starts experiments/overnight.py in the background, keeps the laptop awake while it runs (also with the lid
# closed), and lets it carry on if the terminal or VSCode is closed.
#
#   ./overnight.sh                  # start, or resume
#   ./overnight.sh --skip_test_all  # options go to experiments/overnight.py
#   tail -f runs/overnight.log      # watch
#   ./overnight.sh stop             # stop after saving

cd "$(dirname "$(readlink -f "$0")")/.." || exit 1
PYTHON="${PYTHON:-python}"
LOG=runs/overnight.log
PIDFILE=runs/overnight.pid
mkdir -p runs

running() { [ -f "$PIDFILE" ] && pgrep -f "experiments/overnight.py" | grep -qx "$(cat "$PIDFILE")"; }

if [ "$1" = "stop" ]; then
    if running; then
        kill -TERM "$(cat "$PIDFILE")" && echo "stop requested; watch $LOG"
    else
        echo "nothing is running"
    fi
    exit 0
fi

if running; then
    echo "already running (process $(cat "$PIDFILE")). Watch: tail -f $LOG"
    exit 1
fi
command -v "$PYTHON" >/dev/null || { echo "Python not found at $PYTHON (set PYTHON=/path/to/python)"; exit 1; }
if [ "$(cat /sys/class/power_supply/A*/online 2>/dev/null | head -1)" = "0" ]; then
    echo "WARNING: the laptop is running on battery. Plug in the charger."
fi

# the inner shell records the Python process id, then becomes that process
setsid nohup systemd-inhibit --what=sleep:idle:handle-lid-switch --who=overnight --why="training overnight" \
    bash -c 'echo $$ > "$0"; exec "$@"' "$PIDFILE" "$PYTHON" -u experiments/overnight.py "$@" >> "$LOG" 2>&1 &

sleep 5
if running; then
    echo "started (process $(cat "$PIDFILE"))"
    echo "watch:    tail -f $LOG"
    echo "summary:  runs/overnight_summary.md"
    echo "stop:     ./overnight.sh stop"
else
    echo "it did not stay running. Last lines of $LOG:"
    tail -n 20 "$LOG"
    exit 1
fi
