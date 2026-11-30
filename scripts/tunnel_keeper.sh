#!/bin/bash
# Keep an SSH tunnel localhost:8080 -> brooks:127.0.0.1:8080 alive; restart it if it drops.
while true; do
  if ! pgrep -f "L 8080:127.0.0.1:8080 brooks" >/dev/null; then
    ssh -f -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
        -L 8080:127.0.0.1:8080 brooks && echo "$(date +%H:%M:%S) tunnel (re)started"
  fi
  sleep 10
done
