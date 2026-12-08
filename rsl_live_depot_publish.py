#!/usr/bin/env python3
"""Berechnet das stündliche JSON-Abbild für das RSL90-Live-Depot."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import math
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

BERLIN = ZoneInfo("Europe/Berlin")
MAX_HISTORY_POINTS = 1500
REGION_OPEN_CLOSE_UTC = {
    "DE": ("Europe/Berlin", dt.time(9, 0), dt.time(17, 30)),
    "US": ("America/New_York", dt.time(9, 30), dt.time(16, 0)),
}


def load_strategy(script_path: Path):
    spec = importlib.util.spec_from_file_location("rsl90_strategy", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Strategiedatei {script_path} kann nicht geladen werden.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_de_date(value: str) -> dt.date:
    return dt.datetime.strptime(str(value).strip(), "%d.%m.%Y").date()


def to_berlin_iso(ts: int | float | dt.datetime) -> str:
    if isinstance(ts, dt.datetime):
        stamp = ts.astimezone(BERLIN) if ts.tzinfo else ts.replace(tzinfo=BERLIN)
    else:
        stamp = dt.datetime.fromtimestamp(int(round(float(ts))), tz=dt.timezone.utc).astimezone(BERLIN)
    return stamp.replace(microsecond=0).isoformat()


def close_iso(day: dt.date, region: str = "US") -> str:
    tz_name, _, close_time = REGION_OPEN_CLOSE_UTC[region]
    closed = dt.datetime.combine(day, close_time, tzinfo=ZoneInfo(tz_name)).astimezone(BERLIN)
    return closed.replace(microsecond=0).isoformat()


def fetch_quote_meta(symbol: str, session: requests.Session | None = None) -> dict[str, Any]:
    client = session or requests
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=5d&interval=1d"
    response = client.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    if response.status_code != 200:
        raise RuntimeError(f"Yahoo-Quote {symbol}: HTTP {response.status_code}")
    result = ((response.json().get("chart") or {}).get("result") or [None])[0] or {}
    return result.get("meta") or {}


def usd_to_eur_rate(out: dict[str, Any], now: dt.datetime, session: requests.Session | None = None) -> dict[str, Any]:
    fallback = float((out.get("fx_today") or {}).get("USD") or 0.0)
    now_ts = int(now.timestamp())
    try:
        meta = fetch_quote_meta("EURUSD=X", session=session)
        eur_usd = float(meta.get("regularMarketPrice") or 0.0)
        quote_ts = int(meta.get("regularMarketTime") or now_ts)
        if 0.5 < eur_usd < 2.0 and quote_ts <= now_ts + 60:
            rate = 1.0 / eur_usd
            if fallback <= 0 or abs(rate / fallback - 1.0) < 0.08:
                return {"rate": round(rate, 6), "at": to_berlin_iso(min(quote_ts, now_ts))}
    except Exception:
        pass
    if fallback <= 0:
        raise RuntimeError("Kein gültiger USD/EUR-Umrechnungskurs verfügbar.")
    return {"rate": round(fallback, 6), "at": to_berlin_iso(now)}


def fx_rate_for(currency: str, out: dict[str, Any], usd_eur: dict[str, Any]) -> float:
    cur = str(currency).strip().upper()
    if cur == "EUR":
        return 1.0
    if cur == "USD":
        return float(usd_eur["rate"])
    fx = float((out.get("fx_today") or {}).get(cur) or 0.0)
    if fx <= 0:
        raise RuntimeError(f"Fehlender EUR-Wechselkurs für {cur}.")
    return fx


def market_state(region: str, strategy, quotes: list[dict[str, Any]], now: dt.datetime) -> str:
    now_ts = int(now.timestamp())
    for quote in quotes:
        st, en = quote.get("regular_start"), quote.get("regular_end")
        if st and en:
            return "open" if int(st) <= now_ts < int(en) else "closed"
    tz_name, start_t, end_t = REGION_OPEN_CLOSE_UTC[region]
    local_now = now.astimezone(ZoneInfo(tz_name))
    if local_now.weekday() >= 5 or strategy._holiday_name(region, local_now.date()):
        return "closed"
    return "open" if start_t <= local_now.time() < end_t else "closed"


def position_entry_price(row: dict[str, Any], bar: dict[str, Any] | None) -> float:
    close_nat = float(row["Close_Heute"])
    close_eur = float(row["Close_EUR"])
    entry_eur = float(row["Einstieg_EUR"])
    if close_nat <= 0 or close_eur <= 0 or entry_eur <= 0:
        raise RuntimeError(f"Ungültige Bestandsdaten für {row.get('Ticker')}.")
    fx_sim = close_eur / close_nat
    entry_adj = entry_eur / fx_sim
    if bar and float(bar.get("adj_close") or 0.0) > 0 and float(bar.get("raw_close") or 0.0) > 0:
        entry_raw = entry_adj * (float(bar["raw_close"]) / float(bar["adj_close"]))
    else:
        entry_raw = entry_adj
    return round(entry_raw, 2)


def position_quote(
    row: dict[str, Any],
    bar: dict[str, Any] | None,
    quote: dict[str, Any] | None,
    region: str,
    last_region_close: dt.date,
    now: dt.datetime,
) -> tuple[float, str, str]:
    close_px = float((bar or {}).get("raw_close") or row["Close_Heute"])
    if close_px <= 0:
        raise RuntimeError(f"Ungültiger Schlusskurs für {row['Ticker']}.")
    now_ts = int(now.timestamp())
    if quote:
        px = float(quote.get("px") or 0.0)
        ts = int(quote.get("ts") or 0)
        st = int(quote.get("regular_start") or 0)
        en = int(quote.get("regular_end") or 0)
        in_session = bool(quote.get("open")) or bool(st and en and st <= now_ts < en)
        fresh = bool(st and ts >= st - 900) or (now_ts - ts <= 8 * 3600)
        if px > 0 and ts > 0 and ts <= now_ts + 60 and abs(px / close_px - 1.0) < 0.35:
            if in_session and fresh:
                return round(px, 2), to_berlin_iso(min(ts, now_ts)), "last"
            quote_day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).astimezone(BERLIN).date()
            if quote_day >= last_region_close:
                return round(px, 2), to_berlin_iso(min(ts, now_ts)), "close"
    return round(close_px, 2), close_iso(last_region_close, region), "close"


def merge_history(
    existing: dict[str, Any] | None,
    eq_df: pd.DataFrame,
    updated_at: str,
    total_eur: float,
    start_iso: str,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    points: dict[str, float] = {}
    start_cut = dt.datetime.fromisoformat(f"{start_iso}T00:00:00+01:00")
    now_dt = dt.datetime.fromisoformat(updated_at)

    if isinstance(existing, dict) and isinstance(existing.get("history"), list):
        for item in existing["history"]:
            try:
                at = str(item["at"])
                stamp = dt.datetime.fromisoformat(at)
                val = round(float(item["equity_eur"]), 2)
            except Exception:
                continue
            if stamp.tzinfo and start_cut <= stamp <= now_dt and math.isfinite(val) and val > 0:
                points[stamp.astimezone(BERLIN).replace(microsecond=0).isoformat()] = val

    eod_points: list[tuple[dt.date, str, float]] = []
    if eq_df is not None and not eq_df.empty:
        for rec in eq_df.to_dict("records"):
            day = parse_de_date(rec["Datum"])
            val = round(float(rec["Depotwert_EUR"]), 2)
            at = close_iso(day, "US")
            stamp = dt.datetime.fromisoformat(at)
            if stamp <= now_dt and math.isfinite(val) and val > 0:
                points[at] = val
                eod_points.append((day, at, val))

    points[updated_at] = round(total_eur, 2)
    ordered = sorted(points.items(), key=lambda item: dt.datetime.fromisoformat(item[0]))
    if len(ordered) > MAX_HISTORY_POINTS:
        ordered = [ordered[0], *ordered[-(MAX_HISTORY_POINTS - 1) :]]

    today_berlin = now_dt.astimezone(BERLIN).date()
    prev_candidates = [item for item in eod_points if item[0] < today_berlin]
    if not prev_candidates and len(eod_points) >= 2:
        prev_candidates = [eod_points[-2]]
    previous_close = (
        {"at": prev_candidates[-1][1], "equity_eur": prev_candidates[-1][2]}
        if prev_candidates
        else None
    )
    history = [{"at": at, "equity_eur": val} for at, val in ordered]
    return history, previous_close


def build_snapshot(
    out: dict[str, Any],
    strategy,
    now: dt.datetime | None = None,
    existing: dict[str, Any] | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    now_berlin = (now or dt.datetime.now(BERLIN)).astimezone(BERLIN).replace(microsecond=0)
    updated_at = now_berlin.isoformat()
    start_iso = strategy._parse_date_input(strategy.START_DATUM, is_end=False)
    start_eur = round(float(out.get("eff_start_cap", strategy.START_KAPITAL_EUR)), 2)
    cash_eur = round(float(out["cash_eur"]), 2)
    if start_iso != "2026-12-01" or abs(start_eur - 10000.0) > 0.01 or cash_eur < 0:
        raise RuntimeError("Unerwartete Basisparameter des RSL90-Depots.")

    usd_eur = usd_to_eur_rate(out, now_berlin, session=session)
    bars = out.get("stop_session_bars") or {}
    quotes = getattr(strategy, "LIVE_QUOTES", {}) or {}
    close_by_region = out.get("close_by_region") or {}
    holds_df: pd.DataFrame = out["holds_df"]

    positions: list[dict[str, Any]] = []
    entry_dates: list[dt.date] = []
    region_quotes: dict[str, list[dict[str, Any]]] = {"DE": [], "US": []}

    for symbol, q in quotes.items():
        reg = strategy._stock_exchange_region(symbol)
        if reg in region_quotes and isinstance(q, dict):
            region_quotes[reg].append(q)

    for row in holds_df.to_dict("records"):
        ticker = str(row["Ticker"]).strip()
        region = strategy._stock_exchange_region(ticker)
        market = "HDAX" if region == "DE" else "NDX"
        currency = str(row["Whg"]).strip().upper()
        quantity = round(float(row["Stueck"]), 4)
        cost_eur = round(float(row["Kauf_EUR"]), 4)
        bar = bars.get(ticker)
        quote = (bar or {}).get("quote") or quotes.get(ticker)
        reg_close_str = close_by_region.get(region) or out["last_date"]
        reg_close_date = parse_de_date(reg_close_str)
        entry_dates.append(parse_de_date(row["Kaufdatum"]))

        entry_price = position_entry_price(row, bar)
        quote_price, quote_at, quote_type = position_quote(
            row, bar, quote, region, reg_close_date, now_berlin
        )
        fx = fx_rate_for(currency, out, usd_eur)
        value_eur = round(quantity * quote_price * fx, 2)
        if min(quantity, cost_eur, entry_price, quote_price, value_eur) <= 0:
            raise RuntimeError(f"Ungültige Bewertung für {ticker}.")

        positions.append({
            "ticker": ticker,
            "name": str(row.get("Name") or ticker).strip(),
            "market": market,
            "currency": currency,
            "quantity": quantity,
            "entry_price": entry_price,
            "cost_eur": cost_eur,
            "quote_price": quote_price,
            "quote_at": quote_at,
            "quote_type": quote_type,
            "value_eur": value_eur,
        })

    positions.sort(key=lambda item: (-item["value_eur"], item["ticker"]))
    total_eur = round(cash_eur + sum(p["value_eur"] for p in positions), 2)
    positions_as_of = max(entry_dates, default=parse_de_date(out["last_date"])).isoformat()
    history, previous_close = merge_history(existing, out.get("eq_df"), updated_at, total_eur, start_iso)

    return {
        "schema": 1,
        "start_date": start_iso,
        "start_eur": 10000,
        "positions_as_of": positions_as_of,
        "updated_at": updated_at,
        "cash_eur": cash_eur,
        "previous_close": previous_close,
        "markets": {
            "NDX": market_state("US", strategy, region_quotes["US"], now_berlin),
            "HDAX": market_state("DE", strategy, region_quotes["DE"], now_berlin),
        },
        "usd_eur": usd_eur,
        "history": history,
        "positions": positions,
    }


def load_existing_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", type=Path, default=Path("NDX-HDAX_RSL90.py"))
    parser.add_argument("--output", type=Path, default=Path("depot.json"))
    parser.add_argument("--existing", type=Path, default=None)
    args = parser.parse_args(argv)

    now = dt.datetime.now(BERLIN)
    strategy = load_strategy(args.strategy.resolve())
    out = strategy.run_rsl126_depot(
        show_plot=False,
        render_dashboard=False,
        stop_alert_session=now.date(),
    )
    existing = load_existing_json(args.existing or args.output)
    snapshot = build_snapshot(out, strategy, now=now, existing=existing)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    total = snapshot["cash_eur"] + sum(p["value_eur"] for p in snapshot["positions"])
    print(
        f"✅ depot.json aktualisiert ({snapshot['updated_at']}): "
        f"{len(snapshot['positions'])} Positionen, Gesamt €{total:,.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
