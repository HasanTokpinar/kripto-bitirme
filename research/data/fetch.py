"""
research/data/fetch.py — Eğitim verisini Bybit'ten çeker, kontrol eder ve DONDURUR   [spec 1.2-1.5]
=====================================================================================================

Ne yapar?
  1) 2024-01-01 00:00 -> 2026-11-30 23:00 (UTC) arasındaki saatlik BTC/USDT SPOT mumlarını
     1000'erli parçalar halinde Bybit'ten çeker (~26 istek, birkaç saniye-dakika).
  2) shared/candles.py ile kalite kontrolü yapar (yinelenen, eksik, mantıksız satır).
  3) Temiz veriyi TEK dosyaya yazar ve "dondurur":
        data/btcusdt_1h_frozen.parquet   -> veri
        data/FROZEN_HASH.txt             -> dosyanın SHA-256 parmak izi
        data/quality_report.json         -> kalite raporu
     Eğitim betikleri veriyi donmus_veriyi_yukle() ile açar; parmak izi tutmazsa ÇALIŞMAZ.
     Böylece bütün modellerin birebir aynı veriyle eğitildiği kanıtlanabilir.

Nasıl çalıştırılır? (proje klasöründe, venv açıkken)
    python -m research.data.fetch
  Dondurulmuş veri zaten varsa üzerine YAZMAZ (yanlışlıkla değişmesin diye).
  Bilerek yenilemek için:  python -m research.data.fetch --zorla
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path

from live.bot.bybit_client import TABAN_URL, BybitHatasi, _varsayilan_get
from shared.candles import (ARALIK, KATEGORI, SAAT_MS, SEMBOL, VERI_BASLANGIC_MS,
                            VERI_BITIS_MS, bybit_listesini_coz, kalite_kontrolu, ms_metin)

PARCA_BOYU = 1000                                   # Bybit tek istekte en fazla 1000 mum verir
PROJE_KOKU = Path(__file__).resolve().parents[2]
VARSAYILAN_KLASOR = PROJE_KOKU / "data"
VERI_DOSYASI = "btcusdt_1h_frozen.parquet"
OZET_DOSYASI = "FROZEN_HASH.txt"
RAPOR_DOSYASI = "quality_report.json"


class VeriButunlukHatasi(Exception):
    """Dondurulmuş verinin parmak izi tutmuyor ya da dosya eksik."""


# ---------------------------------------------------------------- çekme
def parca_araliklari(baslangic_ms: int, bitis_ms: int,
                     boy: int = PARCA_BOYU) -> list[tuple[int, int]]:
    """[baslangic, bitis] aralığını en fazla `boy` saatlik parçalara böler (uçlar dahil)."""
    parcalar = []
    s = baslangic_ms
    while s <= bitis_ms:
        e = min(s + (boy - 1) * SAAT_MS, bitis_ms)
        parcalar.append((s, e))
        s = e + SAAT_MS
    return parcalar


def aralik_url(baslangic_ms: int, bitis_ms: int, limit: int = PARCA_BOYU) -> str:
    sorgu = urllib.parse.urlencode({"category": KATEGORI, "symbol": SEMBOL, "interval": ARALIK,
                                    "start": baslangic_ms, "end": bitis_ms, "limit": limit})
    return f"{TABAN_URL}/v5/market/kline?{sorgu}"


def parca_cek(baslangic_ms: int, bitis_ms: int, http_get=_varsayilan_get,
              deneme: int = 3, bekleme_sn: float = 1.0) -> list[dict]:
    """Tek parçayı çeker. Hata olursa artan beklemeyle yeniden dener."""
    url = aralik_url(baslangic_ms, bitis_ms)
    son_hata = None
    for i in range(deneme):
        try:
            veri = http_get(url)
            if veri.get("retCode") != 0:
                raise BybitHatasi(f"Bybit hata kodu {veri.get('retCode')}: {veri.get('retMsg')}")
            return bybit_listesini_coz(veri["result"]["list"])
        except Exception as hata:
            son_hata = hata
            if i < deneme - 1:
                time.sleep(bekleme_sn * (i + 1))
    raise BybitHatasi(f"{ms_metin(baslangic_ms)} parçası {deneme} denemede alınamadı: {son_hata}")


def tum_veriyi_cek(baslangic_ms: int = VERI_BASLANGIC_MS, bitis_ms: int = VERI_BITIS_MS,
                   http_get=_varsayilan_get, istek_arasi_sn: float = 0.2,
                   ilerleme=print) -> list[dict]:
    """Bütün parçaları sırayla çeker; mumları GELİŞ SIRASIYLA döndürür (sıralama kalite adımında)."""
    parcalar = parca_araliklari(baslangic_ms, bitis_ms)
    hepsi: list[dict] = []
    for i, (s, e) in enumerate(parcalar, 1):
        mumlar = parca_cek(s, e, http_get=http_get)
        hepsi.extend(mumlar)
        if ilerleme:
            ilerleme(f"  [{i:2d}/{len(parcalar)}] {ms_metin(s)} -> {ms_metin(e)} : {len(mumlar)} mum")
        if istek_arasi_sn and i < len(parcalar):
            time.sleep(istek_arasi_sn)          # Bybit'i yormamak için kısa ara
    return hepsi


# ---------------------------------------------------------------- dondurma
def sha256_dosya(yol: Path) -> str:
    h = hashlib.sha256()
    with open(yol, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def dondur(mumlar: list[dict], rapor: dict, klasor: Path = VARSAYILAN_KLASOR,
           zorla: bool = False) -> str:
    """Temiz mumları parquet olarak yazar, parmak izini ve raporu kaydeder. Dönüş: SHA-256."""
    import pandas as pd

    klasor = Path(klasor)
    veri_yolu = klasor / VERI_DOSYASI
    if veri_yolu.exists() and not zorla:
        raise FileExistsError(f"{veri_yolu} zaten var. Bilerek yenilemek için --zorla kullan.")
    klasor.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(mumlar, columns=["t", "o", "h", "l", "c", "v"])
    df = df.astype({"t": "int64", "o": "float64", "h": "float64", "l": "float64",
                    "c": "float64", "v": "float64"})
    df.to_parquet(veri_yolu, index=False)

    ozet = sha256_dosya(veri_yolu)
    (klasor / OZET_DOSYASI).write_text(f"{ozet}  {VERI_DOSYASI}\n", encoding="utf-8")
    rapor = dict(rapor, sha256=ozet, dosya=VERI_DOSYASI)
    (klasor / RAPOR_DOSYASI).write_text(json.dumps(rapor, ensure_ascii=False, indent=2),
                                        encoding="utf-8")
    return ozet


def donmus_veriyi_yukle(klasor: Path = VARSAYILAN_KLASOR):
    """Dondurulmuş veriyi açar. Parmak izi tutmazsa VeriButunlukHatasi fırlatır.

    Her eğitim betiği veriyi YALNIZCA bu fonksiyonla açmalıdır (spec 1.5).
    """
    import pandas as pd

    klasor = Path(klasor)
    veri_yolu, ozet_yolu = klasor / VERI_DOSYASI, klasor / OZET_DOSYASI
    if not veri_yolu.exists() or not ozet_yolu.exists():
        raise VeriButunlukHatasi(f"Dondurulmuş veri bulunamadı: {klasor}. "
                                 "Önce: python -m research.data.fetch")
    beklenen = ozet_yolu.read_text(encoding="utf-8").split()[0]
    gercek = sha256_dosya(veri_yolu)
    if gercek != beklenen:
        raise VeriButunlukHatasi(f"Veri dosyası değişmiş! beklenen {beklenen[:12]}…, "
                                 f"bulunan {gercek[:12]}…")
    return pd.read_parquet(veri_yolu)


# ---------------------------------------------------------------- komut satırı
def main(argv=None, http_get=_varsayilan_get, simdi_ms: int | None = None,
         klasor: Path = VARSAYILAN_KLASOR) -> dict:
    ap = argparse.ArgumentParser(description="Bybit'ten eğitim verisini çek ve dondur.")
    ap.add_argument("--zorla", action="store_true", help="var olan dondurulmuş verinin üzerine yaz")
    args = ap.parse_args(argv)

    simdi_ms = int(time.time() * 1000) if simdi_ms is None else simdi_ms
    if simdi_ms < VERI_BITIS_MS + SAAT_MS:
        raise SystemExit("Son mum (30.11.2026 23:00 UTC) henüz kapanmadı; veri dondurulamaz.")

    if (Path(klasor) / VERI_DOSYASI).exists() and not args.zorla:
        raise SystemExit(f"Dondurulmuş veri zaten var ({klasor}). Bilerek yenilemek için --zorla.")

    print(f"Bybit'ten çekiliyor: {SEMBOL} {KATEGORI} 1s, "
          f"{ms_metin(VERI_BASLANGIC_MS)} -> {ms_metin(VERI_BITIS_MS)} UTC")
    ham = tum_veriyi_cek(http_get=http_get)
    temiz, rapor = kalite_kontrolu(ham, VERI_BASLANGIC_MS, VERI_BITIS_MS)
    ozet = dondur(temiz, rapor, klasor=klasor, zorla=args.zorla)

    print("\nKALİTE RAPORU")
    print(f"  beklenen satır : {rapor['beklenen_satir']}")
    print(f"  toplam satır   : {rapor['toplam_satir']}")
    print(f"  yinelenen      : {rapor['yinelenen_silinen']} (silindi)")
    print(f"  eksik saat     : {rapor['eksik_saat_sayisi']} (doldurulmadı)")
    if rapor["eksik_saatler"]:
        print("    ilk eksikler:", ", ".join(rapor["eksik_saatler"][:5]))
    print(f"  işaretli satır : {rapor['isaretli_satir_sayisi']}")
    print(f"\nDONDURULDU -> {Path(klasor) / VERI_DOSYASI}")
    print(f"  SHA-256: {ozet}")
    return rapor


if __name__ == "__main__":
    try:
        main()
    except (BybitHatasi, FileExistsError) as hata:
        print(f"HATA: {hata}", file=sys.stderr)
        sys.exit(1)
