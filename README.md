# TimesFM + Ollama Forecasting Lab

A local, fully offline time-series forecasting assistant: a local LLM (via
[Ollama](https://ollama.com)) handles the conversation and decides when to
forecast, while [Google's TimesFM 2.5](https://github.com/google-research/timesfm)
(a pretrained, zero-shot time-series foundation model) does the actual
numeric forecasting. Everything — model weights, inference, and data — runs
on the local machine. No external APIs, no cloud calls once the weights are
cached.

![Example forecast](plots/daily_gb_forecast.png)

## Why

Built as a portfolio/lab project for exploring AI-assisted SOC/IR time-series
use cases: forecasting SIEM ingestion volume, alert workload, failed-login
baselines, and log source health, with an eye toward a future anomaly-check
tool (did the latest value fall outside the forecast's expected range?).

## Stack

| Piece | Role | License |
|---|---|---|
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) (200M params) | Zero-shot numeric forecasting | Apache-2.0 |
| [Ollama](https://ollama.com) + a local model (e.g. `qwen2.5:7b`) | Conversation + tool-calling | MIT (Ollama) / model-dependent |
| Python 3.12, PyTorch (CPU) | Runtime | — |
| matplotlib | Forecast chart export | — |

> Note: TimesFM **3.0**'s weights carry a non-commercial license. This
> project intentionally pins **2.5**, which is Apache-2.0 and safe for
> commercial/client use.

## Requirements

- Linux (tested on CentOS Stream 9), Python 3.10+ (3.12 recommended)
- [Ollama](https://ollama.com) installed and running, with a tool-calling-capable
  model pulled (e.g. `ollama pull qwen2.5:7b`)
- ~2 GB free disk (model weights + dependencies), ~2 GB free RAM during inference
- No GPU required — runs CPU-only

## Setup

```bash
# Python 3.12 if not already available
sudo dnf install -y python3.12 python3.12-pip git tmux

# Project + venv
mkdir -p ~/timesfm-lab/data ~/timesfm-lab/plots && cd ~/timesfm-lab
python3.12 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip

# CPU-only torch first (avoids pulling a multi-GB CUDA build)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "timesfm[torch]" ollama numpy matplotlib

# Skip the slow per-run Hugging Face cache-check once weights are downloaded
echo 'export HF_HUB_OFFLINE=1' >> ~/.bashrc && source ~/.bashrc
```

Pull a tool-calling-capable Ollama model if you don't already have one:
```bash
ollama pull qwen2.5:7b
```

## Usage

**Interactive chat:**
```bash
python timesfm_ollama_agent.py
```
```
You> /load data/dummy_ingestion.csv daily_gb
You> Forecast the next 48 hours. Will any hour spike above 70?
You> /plot daily_gb 48
```

**One-shot (for scripts/cron):**
```bash
python timesfm_ollama_agent.py "Forecast 7 days ahead for: 1200, 1180, 1250, 1310, 990, 870, 1220"
```

**Chat commands:**

| Command | Description |
|---|---|
| `/load <file.csv> [column]` | Load a numeric CSV column as a named series |
| `/list` | Show loaded series |
| `/plot <name> [horizon]` | Forecast and save a PNG chart (history + forecast + p10-p90 band) |
| `/reset` | Clear conversation history (keeps loaded series) |
| `/quit` | Exit |

Switch the model without editing the script: `OLLAMA_MODEL=llama3.2:3b python timesfm_ollama_agent.py`

## Data tools

**`generate_dummy_data.py`** — synthetic series with configurable trend,
seasonality, noise, and anomaly spikes. Useful for testing the pipeline
instantly, without waiting for real history to accumulate.
```bash
python generate_dummy_data.py --out data/dummy_ingestion.csv --points 500 \
  --interval-minutes 60 --base 50 --trend 0.01 --season-period 24 \
  --season-amp 12 --noise 3 --anomaly-rate 0.02 --column daily_gb --seed 42
```

**`collect_metrics.sh`** — collects real local system metrics (disk %,
memory %, 1-min load average, failed SSH logins, active sessions) every run,
one CSV per metric under `data/`. Intended to run via cron:
```bash
chmod +x collect_metrics.sh
crontab -e
# add:
*/15 * * * * /home/<you>/timesfm-lab/collect_metrics.sh >> /home/<you>/timesfm-lab/collect_metrics.log 2>&1
```
Reading `sshd`'s journal as a non-root user requires:
```bash
sudo usermod -aG systemd-journal $USER   # then log out and back in
```

## Known hardware quirk

On resource-constrained machines, having other memory-heavy services (Docker,
background containers, etc.) running at the same time as inference can cause
severe slowdowns — in testing, a single LLM response went from ~6 minutes to
~20 seconds purely by stopping Docker first. If responses are unexpectedly
slow, check `free -h` before assuming the model or hardware is the problem:
```bash
sudo systemctl stop docker   # free up RAM before running inference
# ... do your TimesFM/Ollama work ...
sudo systemctl start docker
```

## Roadmap

- [ ] `check_latest(name)` tool: forecast up to yesterday and flag whether
      today's actual value falls outside the p10-p90 band (anomaly baseline)
- [ ] Multi-series forecasting (rank several hosts/tables by how far off-baseline they are)
- [ ] Wire `collect_metrics.sh` output into a daily automated "anything unusual?" summary

## License

TimesFM 2.5 weights: Apache-2.0. This repo's own code: feel free to adapt.
