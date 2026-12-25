"""
research/metrics.py — Tahmin ve işlem ölçütleri, p* seçimi                          [spec 5.5, 6.1, 6.2]
=====================================================================================================

Tahmin : Macro-F1, MCC, karışıklık matrisi.
İşlem  : strateji SAATLİK log getiri serisi -> Sharpe (×√8760), azami düşüş (MDD), işlem sayısı...

Saatlik seri nasıl kurulur? (spec 6.2)
  a = açılış fiyatları (dönemin her saati). "Saat j" = a[j] -> a[j+1] aralığı, getirisi ln(a[j+1]/a[j]).
  t'de AL kararı -> a[t+1]'den alınır -> t+1. saatten itibaren pozisyondayız.
  t'de SAT kararı -> a[t+1]'den satılır -> son tutulan saat t.
  Alış maliyeti ilk tutulan saate, satış maliyeti son tutulan saate yazılır.
  => Bir işlemin saatlik getirileri toplamı = o işlemin maliyet sonrası log getirisi (testle doğrulanır).
  Dönem sonunda açık pozisyon son açılış fiyatından kapatılmış sayılır (satış maliyeti dahil).
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef

from shared.labels import TEK_YON_MALIYET
from shared.trading_rule import AL, SAT, simule_et

YILLIK_SAAT = 8760
P_STAR_ADAYLARI = tuple(round(0.40 + 0.05 * i, 2) for i in range(7))   # 0,40 ... 0,70
P_STAR_YEDEK = 0.50
EN_AZ_ISLEM = 10

ALIS_LOG = math.log(1 + TEK_YON_MALIYET)
SATIS_LOG = math.log(1 - TEK_YON_MALIYET)


# ---------------------------------------------------------------- tahmin ölçütleri
def tahmin_olcutleri(y_gercek, y_tahmin) -> dict:
    y_gercek, y_tahmin = np.asarray(y_gercek), np.asarray(y_tahmin)
    return {
        "macro_f1": float(f1_score(y_gercek, y_tahmin, average="macro", labels=[0, 1, 2],
                                   zero_division=0)),
        "mcc": float(matthews_corrcoef(y_gercek, y_tahmin)),
        "karisiklik": confusion_matrix(y_gercek, y_tahmin, labels=[0, 1, 2]).tolist(),
        "n": int(len(y_gercek)),
    }


# ---------------------------------------------------------------- işlem ölçütleri
def strateji_serisi(acilis, p_dusus, p_yukselis, p_star) -> tuple[np.ndarray, int]:
    """Alım-satım kuralını işletir. Dönüş: (saatlik log getiri serisi [n-1], işlem sayısı)."""
    a = np.asarray(acilis, float)
    n = len(a)
    r = np.zeros(max(n - 1, 0))
    if n < 2:
        return r, 0
    bar = np.log(a[1:] / a[:-1])
    sim = simule_et(a, p_dusus, p_yukselis, p_star)
    islem_sayisi, giris = 0, None
    for t, eylem, _ in sim.eylemler:
        if eylem == AL:
            giris = t + 1
            islem_sayisi += 1
        elif eylem == SAT:
            r[giris:t + 1] += bar[giris:t + 1]
            r[giris] -= ALIS_LOG
            r[t] += SATIS_LOG
            giris = None
    if giris is not None:                       # dönem sonunda açık pozisyon -> kapat
        son = n - 2
        if giris <= son:
            r[giris:] += bar[giris:]
            r[giris] -= ALIS_LOG
        else:                                    # son saatte alındı, hiç tutulmadı
            r[son] -= ALIS_LOG
        r[son] += SATIS_LOG
    return r, islem_sayisi


def al_ve_tut_serisi(acilis) -> np.ndarray:
    """B0: dönemin ilk açılışında al, son açılışında sat (tek tur maliyet)."""
    a = np.asarray(acilis, float)
    r = np.log(a[1:] / a[:-1])
    if len(r):
        r[0] -= ALIS_LOG
        r[-1] += SATIS_LOG
    return r


def sharpe(r) -> float:
    r = np.asarray(r, float)
    if len(r) < 2 or r.std(ddof=1) == 0:
        return 0.0
    return float(r.mean() / r.std(ddof=1) * math.sqrt(YILLIK_SAAT))


def azami_dusus(r) -> float:
    """Sermaye eğrisinin önceki zirvesinden en büyük yüzde düşüş (0..1)."""
    sermaye = np.exp(np.cumsum(np.r_[0.0, np.asarray(r, float)]))
    return float(np.max(1.0 - sermaye / np.maximum.accumulate(sermaye)))


def islem_olcutleri(r, islem_sayisi: int) -> dict:
    r = np.asarray(r, float)
    return {
        "sharpe": sharpe(r),
        "toplam_log_getiri": float(r.sum()),
        "mdd": azami_dusus(r),
        "islem_sayisi": int(islem_sayisi),
        "piyasada_kalma": float(np.mean(r != 0)) if len(r) else 0.0,
        "saat": int(len(r)),
    }


# ---------------------------------------------------------------- p* seçimi
def p_star_sec(acilis, p_dusus, p_yukselis) -> tuple[float, list[dict]]:
    """Doğrulama diliminde 0,40-0,70 denenir; en az 10 işlemle Sharpe'ı en yüksek olan seçilir.
    Şartı sağlayan yoksa 0,50 (spec 5.5, Günlük #11)."""
    sonuclar = []
    for p in P_STAR_ADAYLARI:
        r, k = strateji_serisi(acilis, p_dusus, p_yukselis, p)
        sonuclar.append({"p_star": p, "sharpe": sharpe(r), "islem": k})
    uygun = [s for s in sonuclar if s["islem"] >= EN_AZ_ISLEM]
    if not uygun:
        return P_STAR_YEDEK, sonuclar
    en_iyi = max(uygun, key=lambda s: (s["sharpe"], -abs(s["p_star"] - 0.5)))
    return en_iyi["p_star"], sonuclar
