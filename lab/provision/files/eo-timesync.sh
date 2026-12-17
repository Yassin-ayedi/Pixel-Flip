#!/usr/bin/env bash
# Force a fresh NTP measurement and step the clock if it is off (run every minute by
# eo-timesync.timer). chrony alone kept trusting stale measurements while the 1-vCPU VM lost
# minutes under load (receiver up to 3.5 min slow -> real products flagged META_TIME_FUTURE).
chronyc -a burst 4/4 >/dev/null 2>&1
sleep 10
chronyc -a makestep >/dev/null 2>&1
