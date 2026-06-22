#!/bin/bash
# Double-click to launch 2048 + AI. Serves over a local server so the browser does not
# block loading the weights (which happens with file://).
cd "$(dirname "$0")" || exit 1

PORT=8000
# If the port is busy, scan upward for a free one
while lsof -i :$PORT >/dev/null 2>&1; do
  PORT=$((PORT + 1))
done

echo "Starting local server: http://localhost:$PORT/2048.html"
echo "(close this window to stop the server)"

python3 -m http.server "$PORT" >/dev/null 2>&1 &
SRV=$!
trap 'kill $SRV 2>/dev/null' EXIT

sleep 1
open "http://localhost:$PORT/2048.html"

wait $SRV
