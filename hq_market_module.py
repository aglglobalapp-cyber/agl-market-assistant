"""
AGL-HQ dashboard module: Market Assistant.
Server-side renders the live paper-track trading signals that the
GitHub Actions bot writes to signals.json. No real money, signal-only.

Integrated into the single-file FastAPI app (app.py) via:
    import hq_market_module
    hq_market_module.register(app, layout, require_login)

Kept as a separate module so the dashboard's app.py stays mostly untouched.
"""
import datetime
import httpx
from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse

SIGNALS_URL = (
    "https://raw.githubusercontent.com/aglglobalapp-cyber/"
    "agl-market-assistant/main/signals.json"
)

# tiny in-process cache so repeated page loads don't hammer GitHub raw
_cache = {"t": 0.0, "data": None}


async def _get_signals():
    import time
    now = time.time()
    if _cache["data"] is not None and now - _cache["t"] < 30:
        return _cache["data"]
    async with httpx.AsyncClient(timeout=10, follow_redirects=True) as c:
        r = await c.get(SIGNALS_URL + "?t=" + str(int(now)))
        d = r.json()
    _cache["data"] = d
    _cache["t"] = now
    return d


def _fmt(ts):
    try:
        return datetime.datetime.utcfromtimestamp(int(ts)).strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return str(ts)


def _render_body(d):
    if d.get("status") in ("data_source_unreachable", "error"):
        inner = (
            '<p class="down">Data source temporarily unreachable &mdash; '
            'the bot auto-retries every 5 minutes.</p>'
            '<p class="muted">' + str(d.get("detail", "")) + '</p>'
        )
    else:
        s = d.get("current_signal") or {}
        st = d.get("stats") or {}
        sigs = list(reversed(d.get("signals") or []))
        rows = "".join(
            '<tr><td>' + _fmt(x.get("time")) + '</td>'
            '<td class="' + ("ok" if x.get("type") == "BUY" else "down") + '">'
            + str(x.get("type")) + '</td>'
            '<td>' + str(x.get("price")) + '</td>'
            '<td>' + str(x.get("rsi")) + '</td></tr>'
            for x in sigs
        )
        sig_cls = "ok" if s.get("type") == "BUY" else "down"
        inner = (
            '<p style="font-size:22px;margin:6px 0"><b>'
            + str(d.get("symbol", "R_75")) + '</b> &middot; Price <b>'
            + str(d.get("latest_price", "-")) + '</b></p>'
            '<p>Current signal: <span class="' + sig_cls
            + '" style="font-size:18px"><b>' + str(s.get("type", "-"))
            + '</b></span> @ ' + str(s.get("price", "-"))
            + ' (RSI ' + str(s.get("rsi", "-")) + ')</p>'
            '<p class="muted">Paper track: ' + str(st.get("closed_trades", 0))
            + ' closed &middot; winrate ' + str(st.get("winrate_pct", 0))
            + '% &middot; net ' + str(st.get("net_points", 0)) + ' pts</p>'
            '<h3>Recent signals</h3>'
            '<table><thead><tr><th>Time</th><th>Signal</th><th>Price</th>'
            '<th>RSI</th></tr></thead><tbody>' + rows + '</tbody></table>'
        )
    updated = _fmt(d.get("updated")) if d.get("updated") else "-"
    return (
        '<div class="card"><h2 style="margin-top:0">AGL Market Assistant '
        '<span class="muted" style="font-size:14px">&middot; Volatility 75 '
        '&middot; paper-track (no real money)</span></h2>'
        + inner +
        '<p class="muted" style="margin-top:14px">Updated ' + updated
        + ' &middot; auto-refreshes every 60s &middot; signals from the '
        'GitHub Actions bot</p></div>'
        '<meta http-equiv="refresh" content="60">'
    )


def register(app, layout, require_login):
    @app.get("/market", response_class=HTMLResponse)
    async def market(request: Request):
        user = require_login(request)
        if not user:
            return RedirectResponse("/login")
        try:
            d = await _get_signals()
        except Exception as e:  # noqa: BLE001
            d = {"status": "error", "detail": str(e)[:200]}
        return HTMLResponse(layout("Market Assistant", user, _render_body(d)))
