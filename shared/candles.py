"""
shared/candles.py — Mum (OHLCV) sabitleri, Bybit cevabını çözme ve kalite kontrolü   [spec 1.1-1.4]
=====================================================================================================

Bu dosya ne yapar?
  1) Projenin veri sabitlerini tek yerde tutar (sembol, aralık, veri tarihleri).
  2) Bybit'in ham cevabını ([startTime, open, high, low, close, volume, turnover], hepsi METİN)
     sayılara çevirir ve eskiden yeniye sıralar.
  3) Şartnamedeki kalite kontrollerini yapar:
       - yinelenen saatleri siler (ilk gelen kayıt tutulur),
       - eksik saatleri bulur (DOLDURMAZ, yalnızca raporlar),
       - mantıksız satırları işaretler (H < L, O/C [L, H] dışında, V < 0, fiyat <= 0).

Neden "shared/"?
  Aynı kurallar hem araştırmada (eğitim verisi) hem canlıda (bot) kullanılabilsin diye.
  Bu yüzden burada pandas YOK; yalnızca saf Python (Lambda paketi küçük kalsın).
"""

from __future__ import annotations

from datetime import datetime, timezone

# ---------------------------------------------------------------- sabitler (spec 1.1)
SEMBOL = "BTCUSDT"
KATEGORI = "spot"           # MUTLAKA gönderilir; Bybit'in varsayılanı "linear" (vadeli)
ARALIK = "60"               # 1 saatlik mum
SAAT_MS = 3_600_000


def utc_ms(yil: int, ay: int, gun: int, saat: int = 0) -> int:
    """UTC tarihini milisaniye zaman damgasına çevirir."""
    return int(datetime(yil, ay, gun, saat, tzinfo=timezone.utc).timestamp() * 1000)


def ms_metin(t_ms: int) -> str:
    """Zaman damgasını okunur UTC metnine çevirir: '2024-01-01 00:00'."""
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")


VERI_BASLANGIC_MS = utc_ms(2024, 1, 1, 0)        # ilk mumun açılış saati
VERI_BITIS_MS = utc_ms(2026, 11, 30, 23)         # son mumun açılış saati (dondurma noktası)
KILITLI_TEST_BASLANGIC_MS = utc_ms(2026, 9, 1, 0)  # kilitli test: 01.09.2026 -> 30.11.2026 23:00

ALANLAR = ("t", "o", "h", "l", "c", "v")


# ---------------------------------------------------------------- çözme (spec 1.2)
def bybit_satirini_coz(satir: list) -> dict:
    """['1704067200000', '42283.5', ...] -> {'t': 1704067200000, 'o': 42283.5, ...}"""
    return {"t": int(satir[0]), "o": float(satir[1]), "h": float(satir[2]),
            "l": float(satir[3]), "c": float(satir[4]), "v": float(satir[5])}


def bybit_listesini_coz(liste: list) -> list[dict]:
    """Bybit listesini (yeniden eskiye) çözer; geliş sırasını KORUR (sıralama ayrı adım)."""
    return [bybit_satirini_coz(s) for s in liste]


# ---------------------------------------------------------------- kalite kontrolü (spec 1.4)
def yinelenenleri_sil(mumlar: list[dict]) -> tuple[list[dict], list[int]]:
    """Aynı 't' iki kez varsa İLK gelen tutulur. Dönüş: (temiz liste, silinen t'ler)."""
    gorulen: set[int] = set()
    temiz, silinen = [], []
    for m in mumlar:
        if m["t"] in gorulen:
            silinen.append(m["t"])
            continue
        gorulen.add(m["t"])
        temiz.append(m)
    return temiz, silinen


def eksik_saatler(t_degerleri, baslangic_ms: int, bitis_ms: int) -> list[int]:
    """[baslangic, bitis] aralığında olması gerekip olmayan saatleri döndürür."""
    var = set(t_degerleri)
    return [t for t in range(baslangic_ms, bitis_ms + 1, SAAT_MS) if t not in var]


def hata_nedenleri(m: dict) -> list[str]:
    """Bir mumda mantıksız bir şey varsa nedenlerini döndürür (boş liste = sorun yok)."""
    nedenler = []
    if min(m["o"], m["h"], m["l"], m["c"]) <= 0:
        nedenler.append("fiyat<=0")
    if m["h"] < m["l"]:
        nedenler.append("H<L")
    if not (m["l"] <= m["o"] <= m["h"]):
        nedenler.append("O_aralik_disi")
    if not (m["l"] <= m["c"] <= m["h"]):
        nedenler.append("C_aralik_disi")
    if m["v"] < 0:
        nedenler.append("V<0")
    if m["t"] % SAAT_MS != 0:
        nedenler.append("saat_basi_degil")
    return nedenler


def kalite_kontrolu(mumlar: list[dict], baslangic_ms: int,
                    bitis_ms: int) -> tuple[list[dict], dict]:
    """Şartname 1.4'teki kontrolleri SIRASIYLA uygular.

    Dönüş: (temiz mumlar — eskiden yeniye sıralı, rapor sözlüğü)
    Eksik saatler DOLDURULMAZ; işaretli satırlar SİLİNMEZ, yalnızca raporlanır.
    """
    # Aralık dışı mumlar atılır (Bybit sınır saatlerinde fazladan mum gönderebilir)
    aralikta = [m for m in mumlar if baslangic_ms <= m["t"] <= bitis_ms]
    aralik_disi = len(mumlar) - len(aralikta)

    temiz, silinen = yinelenenleri_sil(aralikta)
    temiz.sort(key=lambda m: m["t"])

    eksik = eksik_saatler((m["t"] for m in temiz), baslangic_ms, bitis_ms)
    isaretli = [{"t": m["t"], "zaman": ms_metin(m["t"]), "nedenler": n}
                for m in temiz if (n := hata_nedenleri(m))]

    beklenen = (bitis_ms - baslangic_ms) // SAAT_MS + 1
    rapor = {
        "baslangic": ms_metin(baslangic_ms),
        "bitis": ms_metin(bitis_ms),
        "beklenen_satir": beklenen,
        "gelen_satir": len(mumlar),
        "aralik_disi_atilan": aralik_disi,
        "yinelenen_silinen": len(silinen),
        "toplam_satir": len(temiz),
        "eksik_saat_sayisi": len(eksik),
        "eksik_saatler": [ms_metin(t) for t in eksik],
        "isaretli_satir_sayisi": len(isaretli),
        "isaretli_satirlar": isaretli,
    }
    return temiz, rapor
