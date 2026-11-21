"""Dated foreign-exchange rates from the European Central Bank reference feed (free, no key).

Cross rates go through EUR. The feed date and URL are kept so every conversion is traceable.
"""
from __future__ import annotations

import json
import re
import time
from decimal import Decimal

import httpx

from .. import config

URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
CACHE = config.DATA_DIR / "cache" / "fx"


def rates(offline: bool = False) -> dict:
    """{"date": "YYYY-MM-DD", "source": URL, "eur": {"USD": Decimal, ...}} (cached per day)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    today = time.strftime("%Y-%m-%d")
    cached = sorted(CACHE.glob("ecb_*.json"))
    if cached and (offline or cached[-1].stem.endswith(today)):
        d = json.loads(cached[-1].read_text())
        return {**d, "eur": {k: Decimal(v) for k, v in d["eur"].items()}}
    if offline:
        raise LookupError("no cached FX rates")
    r = httpx.get(URL, timeout=20, headers={"User-Agent": "LibraryClaimAgent/0.1 (fx)"})
    r.raise_for_status()
    date = re.search(r"time=['\"]([\d-]+)", r.text).group(1)
    eur = {c: v for c, v in re.findall(r"currency=['\"]([A-Z]{3})['\"] rate=['\"]([\d.]+)", r.text)}
    eur["EUR"] = "1"
    (CACHE / f"ecb_{date}_{today}.json").write_text(json.dumps({"date": date, "source": URL, "eur": eur, "retrieved_at": today}))
    return {"date": date, "source": URL, "eur": {k: Decimal(v) for k, v in eur.items()}, "retrieved_at": today}


def convert(amount: Decimal, frm: str, to: str, offline: bool = False) -> dict:
    fx = rates(offline)
    rate = fx["eur"][to] / fx["eur"][frm]
    return {"amount": str((amount * rate).quantize(Decimal("0.01"))), "rate": str(rate.quantize(Decimal("0.000001"))),
            "from": frm, "to": to, "rate_date": fx["date"], "source": "ECB euro foreign exchange reference rates (cross via EUR)",
            "url": fx["source"]}
