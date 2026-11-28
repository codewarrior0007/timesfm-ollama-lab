#!/usr/bin/env python3
"""Generate a synthetic time series CSV for testing the TimesFM + Ollama
pipeline without waiting for real data to accumulate.

Produces a series with a configurable linear trend, seasonal cycle, gaussian
noise, and occasional anomaly spikes/dips -- useful for testing forecasts and
for building a "does this value look anomalous" detector before pointing the
pipeline at real Sentinel/log data.

Examples:
    # Daily-seasonal "Sentinel ingestion GB" series, hourly for ~3 weeks
    python generate_dummy_data.py --out data/dummy_ingestion.csv \\
        --points 500 --interval-minutes 60 --base 50 --trend 0.01 \\
        --season-period 24 --season-amp 12 --noise 3 --anomaly-rate 0.02 \\
        --column daily_gb --seed 42

    # Noisy "failed logins per hour" series with occasional brute-force spikes
    python generate_dummy_data.py --out data/dummy_failed_logins.csv \\
        --points 336 --interval-minutes 60 --base 12 --noise 3 \\
        --anomaly-rate 0.03 --anomaly-mult 5 --column failed_logins --seed 7
"""
import argparse
import csv
import math
import random
from datetime import datetime, timedelta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output CSV path")
    p.add_argument("--points", type=int, default=500, help="number of rows to generate")
    p.add_argument("--interval-minutes", type=int, default=60, help="minutes between points")
    p.add_argument("--start", default=None, help="ISO start timestamp; defaults to (now - points*interval)")
    p.add_argument("--base", type=float, default=1000, help="baseline value")
    p.add_argument("--trend", type=float, default=0.0, help="linear drift added per point")
    p.add_argument("--season-period", type=int, default=24, help="points per seasonal cycle (e.g. 24 for daily cycle on hourly data)")
    p.add_argument("--season-amp", type=float, default=0.0, help="amplitude of the seasonal sine wave")
    p.add_argument("--noise", type=float, default=10.0, help="stddev of gaussian noise added to each point")
    p.add_argument("--anomaly-rate", type=float, default=0.0, help="probability per point of an anomaly spike/dip (0-1)")
    p.add_argument("--anomaly-mult", type=float, default=3.0, help="multiplier applied on an anomaly (spike = x*mult, dip = x/mult)")
    p.add_argument("--seed", type=int, default=None, help="random seed for reproducibility")
    p.add_argument("--column", default="value", help="name of the value column in the output CSV")
    args = p.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    interval = timedelta(minutes=args.interval_minutes)
    start = datetime.fromisoformat(args.start) if args.start else datetime.now() - interval * args.points

    rows = []
    for i in range(args.points):
        t = start + i * interval
        trend_component = args.trend * i
        season_component = args.season_amp * math.sin(2 * math.pi * (i % args.season_period) / args.season_period)
        noise_component = random.gauss(0, args.noise)
        value = args.base + trend_component + season_component + noise_component
        if random.random() < args.anomaly_rate:
            value *= args.anomaly_mult if random.random() < 0.5 else (1 / args.anomaly_mult)
        value = max(0, value)
        rows.append((t.strftime("%Y-%m-%dT%H:%M:%S"), round(value, 2)))

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", args.column])
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows ({rows[0][0]} .. {rows[-1][0]}) to {args.out}")


if __name__ == "__main__":
    main()
