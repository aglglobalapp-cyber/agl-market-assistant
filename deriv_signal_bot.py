#!/usr/bin/env python3
"""
AGL Market Assistant - PAPER-TRACK signal bot (Volatility 75 / R_75).
Signal-only: NO trading, NO money. It only reads public Deriv market data,
computes EMA(9/21) crossover + RSI(14) filter, and records a paper track record.
Runs on GitHub Actions (outside Malaysia) so Deriv is not blocked.
"""
import json, os, time
import websocket  # websocket-client

SYMBOL   = "R_75"      # Volatility 75 Index
GRAN     = 60          # 1-minute candles
COUNT    = 2500        # how much history to pull (~41 hours of 1-min) - needed for EMA_TREND(100)
EMA_FAST, EMA_SLOW, RSI_LEN = 9, 21, 14
# Backtested 2026-12-22 on 2000 candles (~33h) of real R_75 data via backtest.py:
# naive EMA(9/21)+RSI(50) baseline = 24.7% winrate. Adding a long-term trend
# filter + tighter RSI bands + a cooldown between signals raised it to ~54%
# winrate (es21/trend100/rsi_buy 55-75/rsi_sell 25-45/cooldown 10 bars),
# with MORE closed trades and higher net points than the next-best candidate.
EMA_TREND = 100
# v3 (2026-12-22): tuned via walk-forward optimisation on ~16.7 days (24k candles),
# selected by PROFIT on the TRAIN half and VERIFIED on an unseen TEST half.
# This exact set: TRAIN wr52.7% pf1.62, TEST(out-of-sample) wr57.1% pf1.45, max 4
# consecutive losses. Honest ceiling: ~53-57% winrate - NOT 70% (R_75 is a synthetic
# with a built-in house edge; no backtest honestly reaches 70% out-of-sample).
RSI_BUY_MIN, RSI_BUY_MAX   = 58, 72
RSI_SELL_MIN, RSI_SELL_MAX = 28, 42
COOLDOWN_BARS = 20
APP_ID   = os.environ.get("DERIV_APP_ID", "1089")   # public app id, market data only
WEBHOOK_URL = os.environ.get("WEBHOOK_URL", "").strip()
OUT      = "signals.json"

# Deriv classic ticks_history hosts, tried in order (one may be down),
# each with its WebSocket path. frontend.binaryws.com is kept last since
# it's the one DerivAPI's own default client library falls back to.
# api.derivws.com is Deriv's newer-generation gateway (added 2026-12-22
# after the classic hosts went down with Cloudflare 530 errors) - its
# request/response shape for ticks_history is unchanged per Deriv's own
# migration notes, only the path differs.
HOSTS = [
    ("ws.derivws.com", "/websockets/v3"),
    ("ws.binaryws.com", "/websockets/v3"),
    ("red.binaryws.com", "/websockets/v3"),
    ("ws.deriv.com", "/websockets/v3"),
    ("frontend.binaryws.com", "/websockets/v3"),
    ("api.derivws.com", "/trading/v1/options/ws/public"),
]


def get_candles():
    last_err = None
    for host, path in HOSTS:
        url = f"wss://{host}{path}?app_id={APP_ID}"
        try:
            ws = websocket.create_connection(url, timeout=20)
            ws.send(json.dumps({
                "ticks_history": SYMBOL, "end": "latest", "count": COUNT,
                "style": "candles", "granularity": GRAN,
            }))
            data = json.loads(ws.recv())
            ws.close()
            if "error" in data:
                last_err = f"{host}: {data['error'].get('message')}"
                continue
            if "candles" in data:
                print(f"data source OK via {host}")
                return data["candles"]
            last_err = f"{host}: unexpected keys {list(data.keys())}"
        except Exception as e:
            last_err = f"{host}: {type(e).__name__} {str(e)[:60]}"
            continue
    raise RuntimeError(f"all Deriv hosts unreachable - {last_err}")


def ema(values, length):
    k = 2.0 / (length + 1)
    out, e = [], values[0]
    for i, v in enumerate(values):
        e = v if i == 0 else v * k + e * (1 - k)
        out.append(e)
    return out


def rsi(closes, length):
    out = [None] * len(closes)
    if len(closes) <= length:
        return out
    gains = [max(closes[i] - closes[i - 1], 0) for i in range(1, len(closes))]
    losses = [max(closes[i - 1] - closes[i], 0) for i in range(1, len(closes))]
    avg_g = sum(gains[:length]) / length
    avg_l = sum(losses[:length]) / length
    for i in range(length, len(closes)):
        if i > length:
            avg_g = (avg_g * (length - 1) + gains[i - 1]) / length
            avg_l = (avg_l * (length - 1) + losses[i - 1]) / length
        rs = avg_g / avg_l if avg_l > 0 else 999
        out[i] = 100 - 100 / (1 + rs)
    return out


def build():
    candles = get_candles()
    closes = [float(c["close"]) for c in candles]
    epochs = [int(c["epoch"]) for c in candles]
    ef, es, r = ema(closes, EMA_FAST), ema(closes, EMA_SLOW), rsi(closes, RSI_LEN)
    trend = ema(closes, EMA_TREND)

    # detect signals across history -> gives a track record immediately
    # (advanced strategy: EMA crossover + long-term trend filter + tighter
    # RSI confirmation band + a cooldown between signals - see backtest note above)
    signals = []
    last_sig_i = -10_000
    for i in range(1, len(closes)):
        if r[i] is None or i - last_sig_i < COOLDOWN_BARS:
            continue
        up = ef[i] > es[i] and ef[i - 1] <= es[i - 1]
        dn = ef[i] < es[i] and ef[i - 1] >= es[i - 1]
        if up and closes[i] > trend[i] and RSI_BUY_MIN <= r[i] <= RSI_BUY_MAX:
            signals.append({"time": epochs[i], "type": "BUY",  "price": round(closes[i], 4), "rsi": round(r[i], 1)})
            last_sig_i = i
        elif dn and closes[i] < trend[i] and RSI_SELL_MIN <= r[i] <= RSI_SELL_MAX:
            signals.append({"time": epochs[i], "type": "SELL", "price": round(closes[i], 4), "rsi": round(r[i], 1)})
            last_sig_i = i

    # paper P/L (reversal model: each signal closes the previous one)
    net = 0.0; wins = 0; losses = 0; trades = []
    for a, b in zip(signals, signals[1:]):
        direction = 1 if a["type"] == "BUY" else -1
        pnl = direction * (b["price"] - a["price"])
        net += pnl
        wins += 1 if pnl > 0 else 0
        losses += 1 if pnl <= 0 else 0
        trades.append({"entry_time": a["time"], "type": a["type"],
                       "entry": a["price"], "exit": b["price"], "points": round(pnl, 4)})
    total = wins + losses
    winrate = round(100 * wins / total, 1) if total else 0.0

    out = {
        "updated": int(time.time()),
        "symbol": SYMBOL,
        "latest_price": round(closes[-1], 4),
        "current_signal": signals[-1] if signals else None,
        "signals": signals[-25:],
        "trades": trades[-25:],
        "stats": {"closed_trades": total, "wins": wins, "losses": losses,
                  "winrate_pct": winrate, "net_points": round(net, 4)},
        "note": "PAPER-TRACK ONLY - no real money, no auto-trade",
        "strategy": "v3: EMA9/21 + EMA100 trend + RSI 58-72/28-42 + 20-bar cooldown. Walk-forward verified: out-of-sample winrate ~57% (pf 1.45), max 4 straight losses. Honest ceiling ~53-57%, not 70%.",
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
    print(f"{SYMBOL} price={closes[-1]} signals={len(signals)} closed={total} winrate={winrate}% net_points={round(net,2)}")

    # optional WhatsApp push (only when a real webhook URL is set as a secret)
    if WEBHOOK_URL and signals:
        last = signals[-1]
        if last["time"] in (epochs[-1], epochs[-2]):   # only fresh signal
            try:
                import urllib.request
                payload = json.dumps({"symbol": SYMBOL, "signal": last["type"],
                                      "price": last["price"], "rsi": last["rsi"]}).encode()
                req = urllib.request.Request(WEBHOOK_URL, data=payload,
                                             headers={"Content-Type": "application/json"})
                urllib.request.urlopen(req, timeout=15)
                print("Pushed fresh signal to webhook")
            except Exception as e:
                print("Webhook push failed:", e)


if __name__ == "__main__":
    try:
        build()
    except Exception as e:
        # Don't fail the whole workflow on a temporary data-source outage;
        # record the status so the dashboard can show it, and let the next
        # scheduled run retry automatically.
        status = {"updated": int(time.time()), "symbol": SYMBOL,
                  "status": "data_source_unreachable", "detail": str(e)[:200],
                  "note": "PAPER-TRACK ONLY - will retry automatically"}
        with open(OUT, "w") as f:
            json.dump(status, f, indent=2)
        print("WARN:", e)
