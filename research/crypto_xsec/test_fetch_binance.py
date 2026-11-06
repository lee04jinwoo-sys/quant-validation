"""바이낸스 아카이브 수집 테스트 (PROTOCOL.md 6.1, 6.2). 네트워크는 쓰지 않는다.

실행: python3 -m unittest research/crypto_xsec/test_fetch_binance.py
"""
import hashlib
import io
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_binance as fb


class TestExclusion(unittest.TestCase):
    def test_stable_fiat_gold_excluded(self):
        for s in ["USDCUSDT", "BUSDUSDT", "FDUSDUSDT", "USTUSDT", "USTCUSDT", "PAXGUSDT", "XAUTUSDT", "EURUSDT", "GBPUSDT"]:
            self.assertTrue(fb.is_excluded(s), s)

    def test_leveraged_tokens_excluded_but_lookalikes_kept(self):
        for s in ["BTCUPUSDT", "ETHDOWNUSDT", "BNBBULLUSDT", "XRPBEARUSDT", "1INCHUPUSDT", "BULLUSDT", "BEARUSDT"]:
            self.assertTrue(fb.is_excluded(s), s)
        for s in ["JUPUSDT", "SYRUPUSDT", "BTCUSDT", "AUDIOUSDT", "RONINUSDT", "FRONTUSDT"]:
            self.assertFalse(fb.is_excluded(s), s)

    def test_only_usdt_quote(self):
        self.assertTrue(fb.is_excluded("BTCBUSD"))
        self.assertTrue(fb.is_excluded("ETHBTC"))


class TestUrls(unittest.TestCase):
    def test_non_ascii_symbol_gives_ascii_url(self):
        """2026-10-11 서버 실행: 한자 이름 심볼에서 UnicodeEncodeError로 멈췄다."""
        url = fb.list_url(prefix="data/spot/monthly/klines/币安人生USDT/1d/", marker="")
        url.encode("ascii")
        self.assertIn("prefix=data%2Fspot", url)
        url2 = fb.file_url("币安人生USDT", "2025-09")
        url2.encode("ascii")


class TestMonths(unittest.TestCase):
    def test_sealed_months_are_dropped(self):
        months = ["2019-01", "2025-09", "2025-10", "2026-03"]
        self.assertEqual(fb.allowed_months(months), ["2019-01", "2025-09"])


class TestListing(unittest.TestCase):
    def test_parse_prefixes_and_truncation(self):
        xml = ("<ListBucketResult><IsTruncated>true</IsTruncated>"
               "<CommonPrefixes><Prefix>data/spot/monthly/klines/AAAUSDT/</Prefix></CommonPrefixes>"
               "<CommonPrefixes><Prefix>data/spot/monthly/klines/BBBUSDT/</Prefix></CommonPrefixes>"
               "</ListBucketResult>")
        names, truncated = fb.parse_prefixes(xml, "data/spot/monthly/klines/")
        self.assertEqual(names, ["AAAUSDT", "BBBUSDT"])
        self.assertTrue(truncated)

    def test_parse_month_keys(self):
        xml = ("<Contents><Key>data/spot/monthly/klines/X/1d/X-1d-2019-01.zip</Key></Contents>"
               "<Contents><Key>data/spot/monthly/klines/X/1d/X-1d-2019-01.zip.CHECKSUM</Key></Contents>"
               "<Contents><Key>data/spot/monthly/klines/X/1d/X-1d-2019-02.zip</Key></Contents>")
        self.assertEqual(fb.parse_months(xml), ["2019-01", "2019-02"])

    def test_list_all_follows_pages(self):
        pages = {
            "": ("<IsTruncated>true</IsTruncated><Prefix>p/A/</Prefix><Prefix>p/B/</Prefix>"),
            "p/B/": ("<IsTruncated>false</IsTruncated><Prefix>p/C/</Prefix>"),
        }
        self.assertEqual(fb.list_all("p/", fetch=lambda marker: pages[marker]), ["A", "B", "C"])


def _zip(csv_text, name="X-1d-2025-01.csv"):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, csv_text)
    return buf.getvalue()


ROW_MS = "1546300800000,3700,3800,3650,3750,100,1546387199999,375000,500,50,187500,0"           # 2019-01-01
ROW_US = "1735689600000000,93000,94000,92000,93500,10,1735775999999999,935000,500,5,467500,0"  # 2025-01-01


class TestParse(unittest.TestCase):
    def test_ms_and_us_timestamps_and_header(self):
        rows = fb.parse_kline_zip(_zip("open_time,open,high,low,close,volume,close_time,quote_volume,count,tbb,tbq,ignore\n"
                                       + ROW_MS + "\n" + ROW_US + "\n"))
        self.assertEqual([r[0] for r in rows], ["2019-01-01", "2025-01-01"])
        self.assertEqual(rows[0][4], 3750.0)        # close
        self.assertEqual(rows[1][5], 935000.0)      # quote volume


class TestDownload(unittest.TestCase):
    def test_checksum_mismatch_raises_and_leaves_no_file(self):
        data = _zip(ROW_MS + "\n")
        good = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "X-1d-2019-01.zip"
            with self.assertRaises(fb.ChecksumError):
                fb.download_verified("u", dest, get=lambda url: data if url == "u" else b"0" * 64 + b"  X.zip")
            self.assertFalse(dest.exists())
            fb.download_verified("u", dest, get=lambda url: data if url == "u" else (good + "  X.zip").encode())
            self.assertTrue(dest.exists())

    def test_existing_verified_file_is_not_downloaded_again(self):
        data = _zip(ROW_MS + "\n")
        good = hashlib.sha256(data).hexdigest()
        calls = []

        def get(url):
            calls.append(url)
            return data if url == "u" else (good + "  X.zip").encode()

        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "X.zip"
            fb.download_verified("u", dest, get=get)
            n = len(calls)
            fb.download_verified("u", dest, get=get)
            self.assertEqual(len(calls), n + 1)   # 체크섬만 다시 받고 zip은 안 받는다


if __name__ == "__main__":
    unittest.main()
