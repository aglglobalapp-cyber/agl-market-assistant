#!/usr/bin/env python3
"""
Backtest harness for the AGL Market Assistant signal bot.
Pulls a LARGE batch of historical candles (runs only on GitHub Actions,
where Deriv's hosts are reachable), then grid-searches EMA/RSI/trend-filter
parameters to find a combination with a materially better winrate than the
naive EMA(9/21)+RSI(50) crossover currently in production.

Nothing here trades real money - it only reads public historical market
data and prints statistics. Output is read from the GitHub Actions log.
"""
import json, os, statistics
import websocket

SYMBOL = "R_75"
APP_ID = os.environ.get("DERIV_APP_ID", "1089")
HOSTS = [
    ("ws.derivws.com", "/websockets/v3"),
    ("ws.binaryws.com", "/websockets/v3"),
    ("red.binaryws.com", "/websockets/v3"),
    ("ws.deriv.com", "/websockets/v3"),
    ("frontend.binaryws.com", "/websockets/v3"),
    ("api.derivws.com", "/trading/v1/options/ws/public"),
]


def pull(granularity, count):
    last_err = None
    for host, path in HOSTS:
        url = f"wss://{host}{path}?app_id={APP_ID}"
        try:
            ws = websocket.create_connection(url, timeout=25)
            ws.send(json.dumps({
                "ticks_history": SYMBOL, "end": "latest", "count": count,
                "style": "candles", "granularity": granularity,
            }))
            data = json.loads(ws.recv())
            ws.close()
            if "candles" in data:
                print(f"pulled {len(data['candles'])} candles @ gran={granularity} via {host}")
                return data["candles"]
            last_err = f"{host}: {data.get('error', data)}"
        except Exception as e:
            last_err = f"{host}: {type(e).__name__} {str(e)[:80]}"
            continue
    raise RuntimeError(f"pull failed gran={granularity}: {last_err}")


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


def rolling_stdev(closes, window):
    out = [None] * len(closes)
    for i in range(window, len(closes)):
        out[i] = statistics.pstdev(closes[i - window:i])
    return out


def backtest(closes, params):
    ef_len, es_len, trend_len, rsi_len = params["ef"], params["es"], params["trend"], params["rsi_len"]
    rsi_buy_min, rsi_buy_max = params["rsi_buy"]
    rsi_sell_min, rsi_sell_max = params["rsi_sell"]
    gap_mult = params["gap_mult"]
    cooldown = params["cooldown"]

    ef = ema(closes, ef_len)
    es = ema(closes, es_len)
    trend = ema(closes, trend_len)
    r = rsi(closes, rsi_len)
    vol = rolling_stdev(closes, 20)

    signals = []
    last_sig_i = -10_000
    for i in range(1, len(closes)):
        if r[i] is None or vol[i] is None or i - last_sig_i < cooldown:
            continue
        up = ef[i] > es[i] and ef[i - 1] <= es[i - 1]
        dn = ef[i] < es[i] and ef[i - 1] >= es[i - 1]
        gap_ok = vol[i] > 0 and abs(ef[i] - es[i]) > gap_mult * vol[i]
        if up and gap_ok and closes[i] > trend[i] and rsi_buy_min <= r[i] <= rsi_buy_max:
            signals.append((i, "BUY", closes[i]))
            last_sig_i = i
        elif dn and gap_ok and closes[i] < trend[i] and rsi_sell_min <= r[i] <= rsi_sell_max:
            signals.append((i, "SELL", closes[i]))
            last_sig_i = i

    wins = losses = 0
    net = 0.0
    for (i1, t1, p1), (i2, t2, p2) in zip(signals, signals[1:]):
        direction = 1 if t1 == "BUY" else -1
        pnl = direction * (p2 - p1)
        net += pnl
        wins += 1 if pnl > 0 else 0
        losses += 1 if pnl <= 0 else 0
    total = wins + losses
    winrate = round(100 * wins / total, 1) if total else 0.0
    return {"signals": len(signals), "closed": total, "wins": wins,
            "winrate": winrate, "net_points": round(net, 2)}


def main():
    # ~3.5 days of 1-min candles (max single-request count on Deriv is 5000)
    candles = pull(granularity=60, count=5000)
    closes = [float(c["close"]) for c in candles]
    print(f"backtest window: {len(closes)} candles (~{len(closes)/60:.1f} hours)")

    baseline = backtest(closes, {"ef": 9, "es": 21, "trend": 21, "rsi_len": 14,
                                  "rsi_buy": (50, 100), "rsi_sell": (0, 50),
                                  "gap_mult": 0.0, "cooldown": 1})
    print(f"BASELINE (current prod, no filters): {baseline}")
    print("---")

    grid = []
    for es_len in (21, 34, 50):
        for trend_len in (50, 100, 150):
            for rsi_buy in ((50, 100), (55, 75), (55, 70)):
                for rsi_sell in ((0, 50), (25, 45), (30, 45)):
                    for gap_mult in (0.0, 0.3, 0.6):
                        for cooldown in (1, 5, 10):
                            params = {"ef": 9, "es": es_len, "trend": trend_len,
                                      "rsi_len": 14, "rsi_buy": rsi_buy,
                                      "rsi_sell": rsi_sell, "gap_mult": gap_mult,
                                      "cooldown": cooldown}
                            res = backtest(closes, params)
                            if res["closed"] >= 15:  # need enough sample size
                                grid.append((params, res))

    # rank: prioritize winrate, but require a reasonable trade count so it's
    # not just 1-2 lucky trades
    grid.sort(key=lambda x: (x[1]["winrate"], x[1]["closed"]), reverse=True)
    print(f"tested {len(grid)} parameter combinations with >=15 closed trades")
    print("TOP 10 BY WINRATE:")
    for params, res in grid[:10]:
        print(f"  winrate={res['winrate']}% closed={res['closed']} net={res['net_points']} "
              f"params=es{params['es']}/trend{params['trend']}/rsi_buy{params['rsi_buy']}/"
              f"rsi_sell{params['rsi_sell']}/gap{params['gap_mult']}/cd{params['cooldown']}")


if __name__ == "__main__":
    main()
