#!/usr/bin/env python3
"""
Walk-forward TRAIN/TEST backtest for the AGL Market Assistant signal strategy.

Honest method (anti-overfitting):
  1. Pull a LARGE history of R_75 1-min candles (paginated, ~2 weeks).
  2. Split chronologically: first 70% = TRAIN, last 30% = TEST (unseen).
  3. Grid-search parameters on TRAIN only, pick the best.
  4. Re-run that SAME best parameter set on the untouched TEST slice.
     If TEST winrate holds near TRAIN winrate -> the edge is real.
     If TEST winrate collapses -> it was curve-fitting (overfit), not edge.

Reads public market data only. No trading, no money. Output is read from the
GitHub Actions log.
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


def pull_one(granularity, count, end):
    last_err = None
    for host, path in HOSTS:
        url = f"wss://{host}{path}?app_id={APP_ID}"
        try:
            ws = websocket.create_connection(url, timeout=25)
            ws.send(json.dumps({
                "ticks_history": SYMBOL, "end": end, "count": count,
                "style": "candles", "granularity": granularity,
            }))
            data = json.loads(ws.recv())
            ws.close()
            if "candles" in data and data["candles"]:
                return data["candles"]
            last_err = f"{host}: {data.get('error', 'no candles')}"
        except Exception as e:
            last_err = f"{host}: {type(e).__name__} {str(e)[:70]}"
            continue
    raise RuntimeError(f"pull failed (end={end}): {last_err}")


def pull_history(granularity=60, batches=12, per=2000):
    """Paginate backwards in time to assemble a large candle set.
    Deriv caps a single candle request at ~2000 regardless of `count`,
    so we walk backwards via the `end` cursor and merge, stopping only
    when the window no longer moves into older data."""
    merged = {}
    end = "latest"
    prev_oldest = None
    for i in range(batches):
        c = pull_one(granularity, per, end)
        for x in c:
            merged[int(x["epoch"])] = x
        oldest = min(int(x["epoch"]) for x in c)
        print(f"  batch {i+1}: +{len(c)} candles, oldest epoch {oldest}, total unique {len(merged)}")
        if prev_oldest is not None and oldest >= prev_oldest:
            break                 # no older data available
        prev_oldest = oldest
        end = oldest - 1
    out = [merged[k] for k in sorted(merged)]
    return out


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


def stdev_roll(closes, window):
    out = [None] * len(closes)
    for i in range(window, len(closes)):
        out[i] = statistics.pstdev(closes[i - window:i])
    return out


def make_ctx(closes):
    """Precompute everything that does NOT depend on the grid, once."""
    return {"closes": closes, "ef": ema(closes, 9),
            "r": rsi(closes, 14), "vol": stdev_roll(closes, 20),
            "emacache": {}}


def _ema_cached(ctx, length):
    c = ctx["emacache"].get(length)
    if c is None:
        c = ema(ctx["closes"], length)
        ctx["emacache"][length] = c
    return c


def run(ctx, p):
    """Backtest one parameter set using precomputed context; rich metrics."""
    closes = ctx["closes"]
    ef = ctx["ef"]
    es = _ema_cached(ctx, p["es"])
    trend = _ema_cached(ctx, p["trend"])
    r = ctx["r"]
    vol = ctx["vol"]
    bmin, bmax = p["rsi_buy"]; smin, smax = p["rsi_sell"]

    signals = []
    last = -10_000
    for i in range(1, len(closes)):
        if r[i] is None or vol[i] is None or i - last < p["cooldown"]:
            continue
        up = ef[i] > es[i] and ef[i - 1] <= es[i - 1]
        dn = ef[i] < es[i] and ef[i - 1] >= es[i - 1]
        gap = vol[i] > 0 and abs(ef[i] - es[i]) > p["gap"] * vol[i]
        if up and gap and closes[i] > trend[i] and bmin <= r[i] <= bmax:
            signals.append((i, 1, closes[i])); last = i
        elif dn and gap and closes[i] < trend[i] and smin <= r[i] <= smax:
            signals.append((i, -1, closes[i])); last = i

    wins = losses = 0; net = 0.0; gw = 0.0; gl = 0.0
    cl = 0; maxcl = 0
    for (i1, d1, p1), (i2, d2, p2) in zip(signals, signals[1:]):
        pnl = d1 * (p2 - p1)
        net += pnl
        if pnl > 0:
            wins += 1; gw += pnl; cl = 0
        else:
            losses += 1; gl += -pnl; cl += 1; maxcl = max(maxcl, cl)
    total = wins + losses
    wr = round(100 * wins / total, 1) if total else 0.0
    pf = round(gw / gl, 2) if gl > 0 else (999.0 if gw > 0 else 0.0)
    return {"wr": wr, "closed": total, "net": round(net, 1),
            "pf": pf, "maxcl": maxcl}


def main():
    print("Pulling large history (paginated)...")
    candles = pull_history(granularity=60, batches=12, per=2000)
    closes = [float(c["close"]) for c in candles]
    n = len(closes)
    print(f"TOTAL: {n} candles (~{n/60/24:.1f} days)")
    if n < 4000:
        print("Not enough history to train/test reliably."); return

    cut = int(n * 0.70)
    train = make_ctx(closes[:cut])
    test = make_ctx(closes[cut:])
    print(f"TRAIN: {cut} candles  |  TEST: {n-cut} candles (out-of-sample)")
    print("=" * 70)

    # parameter grid
    grid = []
    for es_len in (21, 34, 50):
        for trend_len in (50, 100, 150):
            for rb in ((50, 100), (55, 75), (55, 70), (58, 72)):
                for rs in ((0, 50), (25, 45), (28, 42), (30, 45)):
                    for gap in (0.0, 0.3, 0.6):
                        for cd in (5, 10, 15):
                            grid.append({"es": es_len, "trend": trend_len,
                                         "rsi_buy": rb, "rsi_sell": rs,
                                         "gap": gap, "cooldown": cd})

    # baseline (current production v1 naive) on TRAIN and TEST for reference
    base = {"es": 21, "trend": 21, "rsi_buy": (50, 100), "rsi_sell": (0, 50),
            "gap": 0.0, "cooldown": 1}
    print(f"BASELINE v1 naive -> TRAIN {run(train, base)}  |  TEST {run(test, base)}")
    print("-" * 70)

    # optimise on TRAIN only (require enough trades so it's not luck)
    scored = []
    for p in grid:
        rtr = run(train, p)
        if rtr["closed"] >= 30 and rtr["net"] > 0:
            scored.append((p, rtr))
    scored.sort(key=lambda x: (x[1]["wr"], x[1]["pf"], x[1]["closed"]), reverse=True)
    print(f"Optimised on TRAIN: {len(scored)} candidates with >=30 trades & net>0")
    print("-" * 70)

    # for the TRAIN top 8, show the honest OUT-OF-SAMPLE TEST result
    print("TOP TRAIN PARAMS  ->  held up on unseen TEST?")
    for p, rtr in scored[:8]:
        rte = run(test, p)
        tag = "HOLDS" if rte["wr"] >= rtr["wr"] - 6 and rte["net"] > 0 else "OVERFIT"
        print(f"  es{p['es']}/tr{p['trend']}/rb{p['rsi_buy']}/rs{p['rsi_sell']}/gap{p['gap']}/cd{p['cooldown']}")
        print(f"      TRAIN wr{rtr['wr']}% n{rtr['closed']} pf{rtr['pf']} net{rtr['net']} maxLoss{rtr['maxcl']}"
              f"  ||  TEST wr{rte['wr']}% n{rte['closed']} pf{rte['pf']} net{rte['net']} maxLoss{rte['maxcl']}  -> {tag}")

    # also: current live v2 params, train+test, so we know if v2 still stands
    v2 = {"es": 21, "trend": 100, "rsi_buy": (55, 75), "rsi_sell": (25, 45),
          "gap": 0.0, "cooldown": 10}
    print("-" * 70)
    print(f"CURRENT LIVE v2 -> TRAIN {run(train, v2)}  |  TEST {run(test, v2)}")


if __name__ == "__main__":
    main()
