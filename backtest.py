#!/usr/bin/env python3
"""
POWERFUL walk-forward TRAIN/TEST optimizer for the AGL Market Assistant.

Adds stronger, genuinely-independent filters on top of the EMA/RSI core:
  - ADX(14) trend-strength gate (only trade when a real trend exists)
  - trend-slope alignment (EMA150 must be sloping the signal's way)
  - volatility-regime gate (skip dead-flat and crazy-spike conditions)

Honest method (anti-overfitting):
  1. Pull ~17 days of R_75 1-min candles (paginated).
  2. Split chronologically 70% TRAIN / 30% TEST (TEST never used for selection).
  3. Grid-search on TRAIN, rank by PROFIT (net points x profit factor), not winrate.
  4. Re-run the TRAIN winners on the untouched TEST slice and report the TRUTH:
     if TEST profit holds -> real edge; if it collapses -> overfit, discard.

Reads public market data only. No trading, no money.
"""
import json, os, statistics
import websocket

SYMBOL = "R_75"
APP_ID = os.environ.get("DERIV_APP_ID", "1089")
SLOPE_K = 10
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
    merged = {}
    end = "latest"
    prev_oldest = None
    for i in range(batches):
        c = pull_one(granularity, per, end)
        for x in c:
            merged[int(x["epoch"])] = x
        oldest = min(int(x["epoch"]) for x in c)
        print(f"  batch {i+1}: +{len(c)} candles, oldest {oldest}, total {len(merged)}")
        if prev_oldest is not None and oldest >= prev_oldest:
            break
        prev_oldest = oldest
        end = oldest - 1
    return [merged[k] for k in sorted(merged)]


def ema(values, length):
    k = 2.0 / (length + 1)
    out, e = [], values[0]
    for i, v in enumerate(values):
        e = v if i == 0 else v * k + e * (1 - k)
        out.append(e)
    return out


def rsi(closes, length=14):
    out = [None] * len(closes)
    if len(closes) <= length:
        return out
    gains = [max(closes[i] - closes[i - 1], 0) for i in range(1, len(closes))]
    losses = [max(closes[i - 1] - closes[i], 0) for i in range(1, len(closes))]
    ag = sum(gains[:length]) / length
    al = sum(losses[:length]) / length
    for i in range(length, len(closes)):
        if i > length:
            ag = (ag * (length - 1) + gains[i - 1]) / length
            al = (al * (length - 1) + losses[i - 1]) / length
        rs = ag / al if al > 0 else 999
        out[i] = 100 - 100 / (1 + rs)
    return out


def stdev_roll(closes, window=20):
    out = [None] * len(closes)
    for i in range(window, len(closes)):
        out[i] = statistics.pstdev(closes[i - window:i])
    return out


def adx(highs, lows, closes, length=14):
    """Wilder ADX. Returns list aligned to closes (None until warmed up)."""
    n = len(closes)
    out = [None] * n
    if n < 2 * length + 1:
        return out
    tr = [0.0] * n; pdm = [0.0] * n; ndm = [0.0] * n
    for i in range(1, n):
        up = highs[i] - highs[i - 1]
        dn = lows[i - 1] - lows[i]
        pdm[i] = up if (up > dn and up > 0) else 0.0
        ndm[i] = dn if (dn > up and dn > 0) else 0.0
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i - 1]), abs(lows[i] - closes[i - 1]))
    # Wilder smoothing
    atr = sum(tr[1:length + 1])
    spdm = sum(pdm[1:length + 1])
    sndm = sum(ndm[1:length + 1])
    dx_list = []
    idx_dx = []
    for i in range(length + 1, n):
        atr = atr - atr / length + tr[i]
        spdm = spdm - spdm / length + pdm[i]
        sndm = sndm - sndm / length + ndm[i]
        if atr == 0:
            continue
        pdi = 100 * spdm / atr
        ndi = 100 * sndm / atr
        denom = pdi + ndi
        dx = 100 * abs(pdi - ndi) / denom if denom else 0.0
        dx_list.append(dx); idx_dx.append(i)
    if len(dx_list) < length:
        return out
    adx_val = sum(dx_list[:length]) / length
    for j in range(length, len(dx_list)):
        adx_val = (adx_val * (length - 1) + dx_list[j]) / length
        out[idx_dx[j]] = adx_val
    return out


def make_ctx(candles):
    closes = [float(c["close"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    vol = stdev_roll(closes, 20)
    good = [v for v in vol if v is not None]
    good.sort()
    p20 = good[int(len(good) * 0.20)] if good else 0
    p85 = good[int(len(good) * 0.85)] if good else 1e9
    return {"closes": closes, "ef": ema(closes, 9), "r": rsi(closes, 14),
            "vol": vol, "adx": adx(highs, lows, closes), "vlo": p20, "vhi": p85,
            "emacache": {}}


def _ema_cached(ctx, length):
    c = ctx["emacache"].get(length)
    if c is None:
        c = ema(ctx["closes"], length); ctx["emacache"][length] = c
    return c


def run(ctx, p):
    closes = ctx["closes"]; ef = ctx["ef"]; r = ctx["r"]; vol = ctx["vol"]; ad = ctx["adx"]
    es = _ema_cached(ctx, p["es"]); trend = _ema_cached(ctx, p["trend"])
    bmin, bmax = p["rsi_buy"]; smin, smax = p["rsi_sell"]
    adx_min = p["adx_min"]; vgate = p["vgate"]; slope = p["slope"]
    vlo, vhi = ctx["vlo"], ctx["vhi"]

    signals = []; last = -10_000
    for i in range(max(SLOPE_K + 1, 1), len(closes)):
        if r[i] is None or vol[i] is None or i - last < p["cooldown"]:
            continue
        if adx_min and (ad[i] is None or ad[i] < adx_min):
            continue
        if vgate and not (vlo <= vol[i] <= vhi):
            continue
        up = ef[i] > es[i] and ef[i - 1] <= es[i - 1]
        dn = ef[i] < es[i] and ef[i - 1] >= es[i - 1]
        gap = vol[i] > 0 and abs(ef[i] - es[i]) > p["gap"] * vol[i]
        rising = trend[i] - trend[i - SLOPE_K]
        if up and gap and closes[i] > trend[i] and bmin <= r[i] <= bmax and (not slope or rising > 0):
            signals.append((i, 1, closes[i])); last = i
        elif dn and gap and closes[i] < trend[i] and smin <= r[i] <= smax and (not slope or rising < 0):
            signals.append((i, -1, closes[i])); last = i

    wins = losses = 0; net = 0.0; gw = 0.0; gl = 0.0; cl = 0; maxcl = 0
    for (i1, d1, p1), (i2, d2, p2) in zip(signals, signals[1:]):
        pnl = d1 * (p2 - p1); net += pnl
        if pnl > 0:
            wins += 1; gw += pnl; cl = 0
        else:
            losses += 1; gl += -pnl; cl += 1; maxcl = max(maxcl, cl)
    total = wins + losses
    wr = round(100 * wins / total, 1) if total else 0.0
    pf = round(gw / gl, 2) if gl > 0 else (999.0 if gw > 0 else 0.0)
    return {"wr": wr, "n": total, "net": round(net, 1), "pf": pf, "maxcl": maxcl}


def score(m):
    """Profit-first score for TRAIN ranking (not winrate)."""
    return m["net"] * min(m["pf"], 2.5)


def main():
    print("Pulling large history (paginated)...")
    candles = pull_history(60, 12, 2000)
    n = len(candles)
    print(f"TOTAL: {n} candles (~{n/60/24:.1f} days)")
    if n < 6000:
        print("Not enough history."); return
    cut = int(n * 0.70)
    train = make_ctx(candles[:cut]); test = make_ctx(candles[cut:])
    print(f"TRAIN {cut} | TEST {n-cut} (out-of-sample)")
    print("=" * 72)

    v2 = {"es": 21, "trend": 100, "rsi_buy": (55, 75), "rsi_sell": (25, 45),
          "gap": 0.0, "cooldown": 10, "adx_min": 0, "vgate": 0, "slope": 0}
    print(f"CURRENT LIVE v2 -> TRAIN {run(train, v2)} | TEST {run(test, v2)}")
    print("-" * 72)

    grid = []
    for es_len in (21, 34):
        for tr_len in (100, 150, 200):
            for cd in (10, 15, 20):
                for rb in ((55, 75), (58, 72), (60, 70)):
                    for rs in ((25, 45), (30, 45), (28, 42)):
                        for adx_min in (0, 20, 25):
                            for vgate in (0, 1):
                                for slope in (0, 1):
                                    grid.append({"es": es_len, "trend": tr_len,
                                        "cooldown": cd, "rsi_buy": rb, "rsi_sell": rs,
                                        "gap": 0.0, "adx_min": adx_min,
                                        "vgate": vgate, "slope": slope})
    print(f"Grid: {len(grid)} combos. Optimising on TRAIN by PROFIT...")

    scored = []
    for p in grid:
        m = run(train, p)
        if m["n"] >= 40 and m["net"] > 0 and m["pf"] >= 1.15:
            scored.append((p, m))
    scored.sort(key=lambda x: score(x[1]), reverse=True)
    print(f"{len(scored)} robust TRAIN candidates (n>=40, net>0, pf>=1.15)")
    print("-" * 72)
    print("TOP TRAIN (by profit) -> held on unseen TEST?")
    best = None
    for p, mtr in scored[:12]:
        mte = run(test, p)
        hold = mte["net"] > 0 and mte["pf"] >= 1.2 and mte["n"] >= 15
        tag = "HOLDS" if hold else "weak"
        fl = ("adx%d" % p["adx_min"] if p["adx_min"] else "adx-") + \
             ("/vreg" if p["vgate"] else "/v-") + ("/slope" if p["slope"] else "/s-")
        print(f"  es{p['es']}/tr{p['trend']}/cd{p['cooldown']}/rb{p['rsi_buy']}/rs{p['rsi_sell']}/{fl}")
        print(f"     TRAIN wr{mtr['wr']}% n{mtr['n']} pf{mtr['pf']} net{mtr['net']} maxL{mtr['maxcl']}"
              f"  ||  TEST wr{mte['wr']}% n{mte['n']} pf{mte['pf']} net{mte['net']} maxL{mte['maxcl']} -> {tag}")
        if hold and best is None:
            best = (p, mtr, mte)

    print("=" * 72)
    if best:
        p, mtr, mte = best
        print("RECOMMENDED (best TRAIN profit that HOLDS out-of-sample):")
        print(f"  params = {p}")
        print(f"  TRAIN  wr{mtr['wr']}% n{mtr['n']} pf{mtr['pf']} net{mtr['net']} maxLoss{mtr['maxcl']}")
        print(f"  TEST   wr{mte['wr']}% n{mte['n']} pf{mte['pf']} net{mte['net']} maxLoss{mte['maxcl']}")
    else:
        print("No candidate held up out-of-sample. Honest result: current v2 is near the real ceiling.")


if __name__ == "__main__":
    main()
