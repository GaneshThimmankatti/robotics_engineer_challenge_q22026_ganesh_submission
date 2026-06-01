#!/bin/bash
set -e

source /opt/ros/humble/setup.bash

# GDK paths — set explicitly since env.sh may not cover all cases
export PYTHONPATH=/root/.cache/agibot/app/gdk/lib:${PYTHONPATH}
export LD_LIBRARY_PATH=/root/.cache/agibot/app/lib:${LD_LIBRARY_PATH}

# Also source env.sh for LOCATOR_IP / AORTA_DISCOVERY_URI if not set via compose
source /root/.cache/agibot/app/env.sh 2>/dev/null || true

exec python3 /app/safety_node.py
