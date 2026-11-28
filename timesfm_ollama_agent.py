"""
TimesFM 2.5 as a tool for a local Ollama LLM -- interactive chat.

The LLM (via Ollama) handles the conversation and decides when to forecast;
TimesFM (via PyTorch) does the actual numeric forecasting.

Setup:
    python3.12 -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install "timesfm[torch]" ollama numpy
    ollama pull qwen2.5:7b    # any Ollama model that supports tool calling

Usage:
    python timesfm_ollama_agent.py                    # interactive chat
    python timesfm_ollama_agent.py "your question"    # one-shot answer

Chat commands:
    /load <file.csv> [column]   load a numeric column as a named series
    /list                       show loaded series
    /plot <name> [horizon]      forecast + save a PNG chart (default horizon 24)
    /reset                      clear the conversation (keeps loaded series)
    /quit                       exit

Plotting requires matplotlib: pip install matplotlib
"""

import csv
import json
import os
import sys

import numpy as np
import ollama
import timesfm
import torch

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")
MAX_HORIZON = 256

SYSTEM_PROMPT = (
    "You are a forecasting assistant. When the user asks about future values, "
    "always call a tool instead of guessing: use forecast_loaded for series the "
    "user loaded by name, and forecast_series for numbers typed in the chat. "
    "Explain the forecast in plain language and mention the p10-p90 range."
)

# ---- TimesFM (loaded lazily, once) ------------------------------------------
_tfm = None


def get_model():
    global _tfm
    if _tfm is None:
        print("[loading TimesFM 2.5 ...]", flush=True)
        torch.set_float32_matmul_precision("high")
        _tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
            "google/timesfm-2.5-200m-pytorch"
        )
        _tfm.compile(
            timesfm.ForecastConfig(
                max_context=1024,
                max_horizon=MAX_HORIZON,
                normalize_inputs=True,
                use_continuous_quantile_head=True,
                force_flip_invariance=True,
                infer_is_positive=True,
                fix_quantile_crossing=True,
            )
        )
    return _tfm


def _run_forecast(values, horizon) -> str:
    values = [float(v) for v in values]
    if len(values) < 3:
        return json.dumps({"error": "need at least 3 historical values"})
    horizon = max(1, min(int(horizon), MAX_HORIZON))
    point, quantiles = get_model().forecast(
        horizon=horizon, inputs=[np.asarray(values, dtype=np.float32)]
    )
    # quantiles shape: (n_series, horizon, 10) -> index 0 = mean, 1..9 = deciles
    return json.dumps(
        {
            "history_points": len(values),
            "forecast": np.round(point[0].astype(float), 2).tolist(),
            "p10": np.round(quantiles[0, :, 1].astype(float), 2).tolist(),
            "p90": np.round(quantiles[0, :, 9].astype(float), 2).tolist(),
        }
    )


# ---- Tools exposed to the LLM -----------------------------------------------
SERIES: dict[str, list[float]] = {}


def forecast_series(values: list[float], horizon: int) -> str:
    """Forecast future values of a numeric time series typed in the chat.

    Args:
        values: Historical observations, oldest first, evenly spaced in time.
        horizon: Number of future steps to forecast (max 256).

    Returns:
        JSON string with point forecast and 10th/90th percentile bounds.
    """
    return _run_forecast(values, horizon)


def forecast_loaded(name: str, horizon: int) -> str:
    """Forecast future values of a series the user loaded from a CSV file.

    Args:
        name: Name of the loaded series (see the list of loaded series).
        horizon: Number of future steps to forecast (max 256).

    Returns:
        JSON string with point forecast and 10th/90th percentile bounds.
    """
    if name not in SERIES:
        return json.dumps({"error": f"unknown series '{name}'", "loaded": list(SERIES)})
    return _run_forecast(SERIES[name], horizon)


TOOLS = {"forecast_series": forecast_series, "forecast_loaded": forecast_loaded}


# ---- CSV loading ------------------------------------------------------------
def load_csv(path: str, column: str | None = None) -> str:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("CSV is empty")
    if column is None:  # pick the last column that is numeric
        for col in reversed(list(rows[0].keys())):
            try:
                float(rows[0][col])
                column = col
                break
            except (TypeError, ValueError):
                continue
        if column is None:
            raise ValueError("no numeric column found; pass a column name")
    if column not in rows[0]:
        raise ValueError(f"column '{column}' not found; columns: {list(rows[0])}")
    values = [float(r[column]) for r in rows if r[column] not in ("", None)]
    name = column
    SERIES[name] = values
    return name


def series_summary(name: str) -> str:
    v = SERIES[name]
    return (
        f"Series '{name}' is loaded: {len(v)} points, min {min(v):g}, "
        f"max {max(v):g}, last 10 values {v[-10:]}."
    )


# ---- Plotting -----------------------------------------------------------
def plot_forecast(name: str, horizon: int = 24, history_points: int = 100,
                   out_dir: str = "plots") -> str:
    """Forecast a loaded series and save a PNG chart: recent history, the
    point forecast, and a shaded p10-p90 band. Returns the saved file path.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless: no display needed, just saves a file
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise RuntimeError("matplotlib not installed; run: pip install matplotlib") from e

    if name not in SERIES:
        raise ValueError(f"unknown series '{name}'; loaded series: {list(SERIES)}")
    values = SERIES[name]
    if len(values) < 3:
        raise ValueError("need at least 3 historical values to forecast")

    horizon = max(1, min(int(horizon), MAX_HORIZON))
    point, quantiles = get_model().forecast(
        horizon=horizon, inputs=[np.asarray(values, dtype=np.float32)]
    )
    forecast = point[0].astype(float)
    p10 = quantiles[0, :, 1].astype(float)
    p90 = quantiles[0, :, 9].astype(float)

    recent = values[-history_points:]
    hist_x = list(range(-len(recent) + 1, 1))
    fcst_x = list(range(1, horizon + 1))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(hist_x, recent, label="history", color="#1f77b4")
    ax.plot(fcst_x, forecast, label="forecast", color="#d62728", linestyle="--")
    ax.fill_between(fcst_x, p10, p90, color="#d62728", alpha=0.15, label="p10-p90")
    ax.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_title(f"TimesFM forecast: {name}")
    ax.set_xlabel("steps (0 = now)")
    ax.set_ylabel(name)
    ax.legend()
    fig.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}_forecast.png")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


# ---- Chat loop --------------------------------------------------------------
def new_conversation() -> list:
    return [{"role": "system", "content": SYSTEM_PROMPT}]


def ask(messages: list, prompt: str) -> str:
    messages.append({"role": "user", "content": prompt})
    tools = list(TOOLS.values())
    response = ollama.chat(model=OLLAMA_MODEL, messages=messages, tools=tools)

    while response.message.tool_calls:
        messages.append(response.message)
        for call in response.message.tool_calls:
            name = call.function.name
            print(f"[tool] {name}({', '.join(call.function.arguments)})", flush=True)
            fn = TOOLS.get(name)
            try:
                result = fn(**call.function.arguments) if fn else json.dumps(
                    {"error": f"no tool named {name}"}
                )
            except Exception as e:  # report tool errors back to the model
                result = json.dumps({"error": str(e)})
            messages.append({"role": "tool", "tool_name": name, "content": result})
        response = ollama.chat(model=OLLAMA_MODEL, messages=messages, tools=tools)

    messages.append(response.message)
    return response.message.content


def repl():
    print(f"TimesFM + Ollama ({OLLAMA_MODEL}). Type /help for commands.")
    messages = new_conversation()
    while True:
        try:
            line = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, *args = line.split()
            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/help":
                print(__doc__.split("Chat commands:")[1])
            elif cmd == "/reset":
                messages = new_conversation()
                print("[conversation cleared]")
            elif cmd == "/list":
                print("\n".join(series_summary(n) for n in SERIES) or "[no series loaded]")
            elif cmd == "/plot" and args:
                name = args[0]
                horizon = int(args[1]) if len(args) > 1 else 24
                try:
                    path = plot_forecast(name, horizon)
                    print(f"[saved chart: {path}]")
                except Exception as e:
                    print(f"[plot failed: {e}]")
            elif cmd == "/load" and args:
                try:
                    name = load_csv(args[0], args[1] if len(args) > 1 else None)
                    summary = series_summary(name)
                    print(f"[{summary}]")
                    messages.append({"role": "system", "content": summary})
                except Exception as e:
                    print(f"[load failed: {e}]")
            else:
                print("[unknown command; try /help]")
            continue
        try:
            print(f"\nAssistant> {ask(messages, line)}")
        except ollama.ResponseError as e:
            print(f"[ollama error: {e}]")
        except Exception as e:
            print(f"[error: {e}]  (is Ollama running? `systemctl status ollama`)")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(ask(new_conversation(), " ".join(sys.argv[1:])))
    else:
        repl()
