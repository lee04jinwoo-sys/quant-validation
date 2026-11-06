#!/usr/bin/env python3
"""바이낸스 공개 아카이브에서 현물 USDT 쌍 일봉을 받는다 (PROTOCOL.md 6.1, 6.2). 표준 라이브러리만 쓴다.

- 상장폐지 코인 포함, 제외 목록 적용, 2025-09까지만 (봉인 구간은 받지 않음)
- 월별 zip을 .CHECKSUM(SHA-256)으로 확인하고, 이미 받은 파일은 다시 받지 않는다 (중단 후 재실행 가능)
- 끝나면 data/daily.csv.gz (symbol,date,open,high,low,close,quote_volume)와 data/manifest.json을 만든다
- TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID가 있으면 끝났을 때 quant bot으로 요약을 보낸다

실행: python3 fetch_binance.py [--workers 8]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision/"
KLINE_PREFIX = "data/spot/monthly/klines/"
LAST_MONTH = "2025-09"          # 2025-10 이후는 봉인 (PROTOCOL 1장)
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

STABLE_FIAT_GOLD = {"AEUR", "AUD", "BFUSD", "BUSD", "DAI", "EUR", "EURI", "FDUSD", "GBP", "PAX", "PAXG", "RLUSD",
                    "SUSD", "TUSD", "USD1", "USDC", "USDE", "USDP", "USDS", "USDSB", "UST", "USTC", "XAUT", "XUSD"}
LEVERAGED_BASES = {"1INCH", "AAVE", "ADA", "BCH", "BNB", "BTC", "DOT", "EOS", "ETH", "FIL", "LINK", "LTC",
                   "SUSHI", "SXP", "TRX", "UNI", "XLM", "XRP", "XTZ", "YFI"}
_LEV = re.compile(r"^(.+?)(UP|DOWN|BULL|BEAR)$")


class ChecksumError(Exception):
    pass


def is_excluded(symbol):
    if not symbol.endswith("USDT"):
        return True
    base = symbol[:-4]
    if base in STABLE_FIAT_GOLD or base in {"BULL", "BEAR"}:
        return True
    m = _LEV.match(base)
    return bool(m and m.group(1) in LEVERAGED_BASES)


def allowed_months(months):
    return [m for m in months if m <= LAST_MONTH]


def parse_prefixes(xml, prefix):
    names = re.findall(rf"<Prefix>{re.escape(prefix)}([^/<]+)/</Prefix>", xml)
    return names, "<IsTruncated>true</IsTruncated>" in xml


def parse_months(xml):
    return sorted(set(re.findall(r"-1d-(\d{4}-\d{2})\.zip</Key>", xml)))


def list_url(prefix, marker="", delimiter=False):
    # 한자 이름 심볼이 있어 쿼리를 인코딩한다 (2026-10-11 서버에서 UnicodeEncodeError)
    params = {"prefix": prefix}
    if delimiter:
        params["delimiter"] = "/"
    if marker:
        params["marker"] = marker
    return f"{LIST_URL}?{urllib.parse.urlencode(params)}"


def file_url(symbol, month):
    return FILE_URL + urllib.parse.quote(f"{KLINE_PREFIX}{symbol}/1d/{symbol}-1d-{month}.zip")


def _get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            err = e
        except (urllib.error.URLError, OSError) as e:
            err = e
        time.sleep(2 ** i)
    raise err


def list_all(prefix, fetch=None):
    fetch = fetch or (lambda marker: _get(list_url(prefix, marker, delimiter=True)).decode())
    names, marker = [], ""
    while True:
        got, truncated = parse_prefixes(fetch(marker), prefix)
        names += got
        if not truncated or not got:
            return names
        marker = f"{prefix}{got[-1]}/"


def list_months(symbol):
    keys, marker = [], ""
    prefix = f"{KLINE_PREFIX}{symbol}/1d/"
    while True:
        xml = _get(list_url(prefix, marker)).decode()
        keys.append(xml)
        last = re.findall(r"<Key>([^<]+)</Key>", xml)
        if "<IsTruncated>true</IsTruncated>" not in xml or not last:
            break
        marker = last[-1]
    return parse_months("".join(keys))


def download_verified(url, dest, get=_get):
    expected = get(url + ".CHECKSUM").decode().split()[0].lower()
    if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
        return False
    data = get(url)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ChecksumError(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.rename(dest)
    return True


def parse_kline_zip(data):
    rows = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for name in z.namelist():
            for line in z.read(name).decode().splitlines():
                f = line.split(",")
                if not f or not f[0].strip().isdigit():
                    continue        # 헤더 줄
                ts = int(f[0])
                if ts > 10 ** 14:   # 2025-01부터 마이크로초
                    ts //= 1000
                day = dt.datetime.fromtimestamp(ts / 1000, tz=dt.timezone.utc).date().isoformat()
                rows.append((day, float(f[1]), float(f[2]), float(f[3]), float(f[4]), float(f[7])))
    return rows


def notify(text):
    token, chat = os.environ.get("TELEGRAM_BOT_TOKEN"), os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat:
        return
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/sendMessage",
                                 data=json.dumps({"chat_id": int(chat), "text": text}).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=30).read()
    except (urllib.error.URLError, OSError) as e:
        print(f"telegram failed ({type(e).__name__})", file=sys.stderr)


def main():
    # systemd 임시 서비스에는 로케일이 없어 한글 출력이 ASCII로 실패한다
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    started = time.time()
    raw = DATA / "raw"

    symbols = sorted(s for s in list_all(KLINE_PREFIX) if s.endswith("USDT"))
    targets = [s for s in symbols if not is_excluded(s)]
    print(f"USDT {len(symbols)}개, 제외 후 {len(targets)}개", flush=True)

    with cf.ThreadPoolExecutor(args.workers) as ex:
        months = dict(zip(targets, ex.map(lambda s: allowed_months(list_months(s)), targets)))
    jobs = [(s, m) for s in targets for m in months[s]]
    print(f"월별 파일 {len(jobs)}개", flush=True)

    failures = []

    def fetch(job):
        s, m = job
        url = file_url(s, m)
        try:
            return download_verified(url, raw / s / f"{s}-1d-{m}.zip")
        except Exception as e:
            failures.append({"symbol": s, "month": m, "error": f"{type(e).__name__}: {e}"[:200]})
            return False

    new = 0
    with cf.ThreadPoolExecutor(args.workers) as ex:
        for i, got in enumerate(ex.map(fetch, jobs), 1):
            new += bool(got)
            if i % 2000 == 0:
                print(f"{i}/{len(jobs)}", flush=True)

    out = DATA / "daily.csv.gz"
    n_rows, first_day = 0, {}
    with gzip.open(out, "wt", newline="") as g:
        w = csv.writer(g)
        w.writerow(["symbol", "date", "open", "high", "low", "close", "quote_volume"])
        for s in targets:
            for m in months[s]:
                p = raw / s / f"{s}-1d-{m}.zip"
                if not p.exists():
                    continue
                for r in parse_kline_zip(p.read_bytes()):
                    w.writerow((s,) + r)
                    n_rows += 1
                    first_day[s] = min(first_day.get(s, r[0]), r[0])

    manifest = {
        "run_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "last_month": LAST_MONTH, "usdt_symbols": len(symbols), "targets": len(targets),
        "excluded": sorted(set(symbols) - set(targets)), "monthly_files": len(jobs),
        "downloaded_now": new, "failures": failures, "rows": n_rows,
        "symbols_with_data": len(first_day), "minutes": round((time.time() - started) / 60, 1),
    }
    (DATA / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    summary = (f"📦 크립토 횡단면 데이터 수집 끝: 코인 {len(first_day)}개, 일봉 {n_rows:,}행, "
               f"월별 파일 {len(jobs)}개 중 실패 {len(failures)}개, {manifest['minutes']}분")
    print(summary, flush=True)
    notify(summary)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
