"""
shared/performans.py — Canlı performans özeti (getiri, Sharpe, MDD) ve "ya olsaydı" hesabı  [spec 7.3, 7.5]
=========================================================================================================

Backtest'teki ölçütlerin (research/metrics.py) canlıdaki karşılığı. numpy gerektirmez.

Saatlik strateji getirisi r (backtest ile aynı tanım):
  * O saat boyunca pozisyondaysak  r = log(fiyat_t / fiyat_{t-1}), değilsek 0
  * Alış yapılan saatte  r += log(1 / alış çarpanı)   (komisyon + kayma)
  * Satış yapılan saatte r += log(satış çarpanı)
Sharpe = ortalama(r) / std(r, ddof=1) * sqrt(8760);  MDD = sermayenin zirveden en büyük düşüşü.

"Birikim": her şeyi baştan hesaplamamak için tutulan toplamlar (n, Σr, Σr², birikimli getiri,
zirve, MDD). Bot her saat bir r ekler ve Firestore'daki performance/{model} belgesini günceller
(1 okuma + 1 yazma). /whatif aynı fonksiyonları bir döngüde kullanır -> iki yerde aynı formül.
"""

from __future__ import annotations

import math

from shared.trading_rule import AL, SAT, Maliyet, simule_et

YILLIK_SAAT = 8760


def bos_birikim() -> dict:
    return {"n": 0, "s1": 0.0, "s2": 0.0, "kum": 0.0, "tepe": 0.0, "mdd": 0.0, "islem_sayisi": 0}


def ekle(b: dict, r: float, satis_oldu: bool = False) -> dict:
    """Birikime bir saatlik getiri ekler (yeni sözlük döndürür)."""
    b = dict(b)
    b["n"] += 1
    b["s1"] += r
    b["s2"] += r * r
    b["kum"] += r
    b["tepe"] = max(b["tepe"], b["kum"])
    b["mdd"] = max(b["mdd"], 1.0 - math.exp(b["kum"] - b["tepe"]))
    if satis_oldu:
        b["islem_sayisi"] += 1
    return b


def ozet(b: dict) -> dict:
    """Birikimden panelde gösterilecek özet: /performance yanıt biçimi."""
    n = b["n"]
    sharpe = 0.0
    if n >= 2:
        ort = b["s1"] / n
        var = (b["s2"] - n * ort * ort) / (n - 1)
        if var > 1e-18:
            sharpe = ort / math.sqrt(var) * math.sqrt(YILLIK_SAAT)
    return {"getiri": math.exp(b["kum"]) - 1.0, "getiri_log": b["kum"], "sharpe": sharpe,
            "mdd": b["mdd"], "islem_sayisi": b["islem_sayisi"], "gun_sayisi": n / 24}


def saatlik_getiri(pozisyondaydi: bool, onceki_fiyat: float | None, fiyat: float,
                   eylem: str, maliyet: Maliyet = Maliyet()) -> float:
    """Bir saatin strateji getirisi (canlı bot için)."""
    r = 0.0
    if pozisyondaydi and onceki_fiyat:
        r += math.log(fiyat / onceki_fiyat)
    if eylem == AL:
        r -= math.log(maliyet.alis_carpani)
    elif eylem == SAT:
        r += math.log(maliyet.satis_carpani)
    return r


def ya_olsaydi(acilis: list[float], p_dusus: list[float], p_yukselis: list[float],
               p_star: float, maliyet: Maliyet) -> dict:
    """Kayıtlı olasılıklar üzerinde kuralı yeni ayarlarla yeniden işletir (/whatif).

    acilis[i]: i. saatin açılışı; i. saatteki karar acilis[i+1]'den gerçekleşir (spec 3.3).
    Saatlik seri: [i, i+1) aralığında pozisyondaysak log(acilis[i+1]/acilis[i]).
    """
    sim = simule_et(acilis, p_dusus, p_yukselis, p_star, maliyet)
    eylem = {t: e for t, e, _ in sim.eylemler}
    b, pozisyonda = bos_birikim(), False
    for k in range(1, len(acilis)):
        # k. dolum anı: k-1. saatin kararı burada gerçekleşir
        r = math.log(acilis[k] / acilis[k - 1]) if pozisyonda else 0.0
        e = eylem.get(k - 1)
        if e == AL:
            r -= math.log(maliyet.alis_carpani)
            pozisyonda = True
        elif e == SAT:
            r += math.log(maliyet.satis_carpani)
            pozisyonda = False
        b = ekle(b, r, satis_oldu=(e == SAT))
    return {"ozet": ozet(b), "islemler": sim.islemler}
