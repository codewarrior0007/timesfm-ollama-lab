#!/usr/bin/env bash
# Collects a handful of local system metrics and appends one row per metric
# to its own CSV under ~/timesfm-lab/data/. Designed to run every 15 minutes
# via cron, building up real (if mundane) time series for TimesFM to forecast.
#
# Metrics collected:
#   disk_pct.csv         - disk usage % on /
#   mem_used_pct.csv     - memory used %
#   load1.csv            - 1-minute load average
#   failed_logins.csv    - failed/invalid SSH login attempts in the last interval
#   logged_in_users.csv  - number of active login sessions
#
# Usage: ./collect_metrics.sh
# Cron:  */15 * * * * /home/<you>/timesfm-lab/collect_metrics.sh >> /home/<you>/timesfm-lab/collect_metrics.log 2>&1

set -euo pipefail

DATA_DIR="$HOME/timesfm-lab/data"
mkdir -p "$DATA_DIR"
TS=$(date +%Y-%m-%dT%H:%M:%S)

append() {  # append <file> <header> <value>
  local file="$1" header="$2" value="$3"
  [ -f "$file" ] || echo "$header" > "$file"
  echo "$TS,$value" >> "$file"
}

# Disk usage % on /
disk_pct=$(df --output=pcent / | tail -1 | tr -dc '0-9')
append "$DATA_DIR/disk_pct.csv" "timestamp,disk_pct" "$disk_pct"

# Memory used %
mem_pct=$(free | awk '/Mem:/ {printf "%.1f", $3/$2*100}')
append "$DATA_DIR/mem_used_pct.csv" "timestamp,mem_used_pct" "$mem_pct"

# 1-minute load average
load1=$(awk '{print $1}' /proc/loadavg)
append "$DATA_DIR/load1.csv" "timestamp,load1" "$load1"

# Failed/invalid SSH login attempts in the last 15 minutes.
# Uses the systemd journal so it works even without a /var/log/secure file.
# Note: reading another unit's journal may need the user in the
# 'systemd-journal' group (sudo usermod -aG systemd-journal $USER, then re-login),
# or run this script's cron job as root.
failed=$(journalctl -u sshd --since "-15min" 2>/dev/null | grep -cE "Failed password|Invalid user" || true)
append "$DATA_DIR/failed_logins.csv" "timestamp,failed_logins" "${failed:-0}"

# Active login sessions
users=$(who | wc -l)
append "$DATA_DIR/logged_in_users.csv" "timestamp,logged_in_users" "$users"
