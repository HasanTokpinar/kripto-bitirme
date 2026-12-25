"""
live/bot/bybit_client.py — Bybit'ten kapanmış saatlik mumları çeker     [spec 1.2, 1.3, 7.2]
==========================================================================================

Bu dosya ne yapar?
  Bybit'in herkese açık kline uç noktasından son N saatlik BTC/USDT SPOT mumunu alır ve
  bot için kullanılabilir hale getirir.

Şartnamedeki üç tuzak burada kapatılır:
  1) category=spot MUTLAKA gönderilir (varsayılan "linear" = vadeli piyasa).
  2) Bybit listeyi YENİDEN ESKİYE gönderir -> eskiden yeniye sıralanır.
  3) Son satırdaki henüz KAPANMAMIŞ mum atılır (bitmemiş mumla karar verilmez).

Neden yalnızca standart kütüphane (urllib)?
  Lambda paketini küçük tutmak için. "requests" gibi ek bir kütüphaneye gerek yok.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

TABAN_URL = "https://api.bybit.com"
SEMBOL = "BTCUSDT"
KATEGORI = "spot"
ARALIK = "60"                 # 1 saatlik mum
SAAT_MS = 3_600_000
KULLANICI_AJANI = "kripto-bitirme/0.1"


class BybitHatasi(Exception):
    """Bybit beklenmeyen bir cevap döndürdüğünde fırlatılır."""


def _varsayilan_get(url: str, zaman_asimi: float = 5.0) -> dict:
    """Gerçek HTTP isteği. Testlerde bunun yerine sahte bir fonksiyon verilir."""
    istek = urllib.request.Request(url, headers={"User-Agent": KULLANICI_AJANI})
    with urllib.request.urlopen(istek, timeout=zaman_asimi) as cevap:
        return json.loads(cevap.read().decode())


def kline_url(limit: int = 1000) -> str:
    sorgu = urllib.parse.urlencode({"category": KATEGORI, "symbol": SEMBOL,
                                    "interval": ARALIK, "limit": limit})
    return f"{TABAN_URL}/v5/market/kline?{sorgu}"


def kapanmis_mumlari_al(limit: int = 1000, simdi_ms: int | None = None,
                        http_get=_varsayilan_get, deneme: int = 3,
                        bekleme_sn: float = 1.0) -> list[dict]:
    """Son `limit` mumu çeker; KAPANMIŞ olanları eskiden yeniye sıralı döndürür.

    Dönüş: [{"t": açılış zamanı (ms, UTC), "o", "h", "l", "c", "v"}, ...]

    Hata olursa `deneme` kez, artan beklemeyle (1 sn, 2 sn, ...) yeniden dener (spec 7.2).
    """
    simdi_ms = int(time.time() * 1000) if simdi_ms is None else simdi_ms
    url = kline_url(limit)

    son_hata = None
    for i in range(deneme):
        try:
            veri = http_get(url)
            break
        except Exception as hata:            # ağ hatası, zaman aşımı vb.
            son_hata = hata
            if i < deneme - 1:
                time.sleep(bekleme_sn * (i + 1))
    else:
        raise BybitHatasi(f"{deneme} denemede de cevap alınamadı: {son_hata}")

    if veri.get("retCode") != 0:
        raise BybitHatasi(f"Bybit hata kodu {veri.get('retCode')}: {veri.get('retMsg')}")

    mumlar = []
    for satir in veri["result"]["list"]:
        # Bybit sırası: [startTime, open, high, low, close, volume, turnover] — hepsi metin
        t = int(satir[0])
        if t + SAAT_MS > simdi_ms:          # bitiş zamanı henüz gelmemiş -> kapanmamış mum
            continue
        mumlar.append({"t": t, "o": float(satir[1]), "h": float(satir[2]),
                       "l": float(satir[3]), "c": float(satir[4]), "v": float(satir[5])})

    mumlar.sort(key=lambda m: m["t"])        # yeniden eskiye -> eskiden yeniye
    return mumlar
