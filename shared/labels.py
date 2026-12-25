"""
shared/labels.py — Tahmin hedefi (etiket)          [spec Bölüm 2]
=================================================================

Bu dosya ne yapar?
  Her saat için "sonraki 4 saatte fiyat ne yaptı?" sorusunu 3 sınıfla cevaplar:
      0 = DÜŞÜŞ    1 = YATAY    2 = YÜKSELİŞ
  Modeller bu etiketleri "doğru cevap" olarak görüp eğitilir.

Neden ortak (shared) klasörde?
  Etiket tanımı ile alım-satım kuralı aynı eşikleri ve aynı maliyeti kullanır.
  Tek yerde yazılırsa iki yer birbirinden habersiz değişemez.

DİKKAT — gelecek bilgisi:
  * Etiket TANIMI GEREĞİ geleceğe bakar (t+1 ... t+4). Bu normal: etiket
    "sınav kâğıdının cevap anahtarı"dır, modele GİRDİ olarak verilmez.
  * Eşik θ(t) ise modelin karar anında bildiği bir şey gibi davranmalı:
    yalnızca t'ye kadar kapanmış mumlardan hesaplanır (σ geçmişe bakar).
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Sabitler (spec 2.3 ve 3.1)
# ---------------------------------------------------------------------------
DUSUS, YATAY, YUKSELIS = 0, 1, 2
GECERSIZ = -1                 # etiket hesaplanamayan satırlar (başta σ yok, sonda gelecek yok)

UFUK = 4                      # tahmin ufku: 4 saat
SIGMA_PENCERE = 168           # σ için geriye bakılan saat (7 gün)
K_VARSAYILAN = 0.5            # θ = max(k · 2 · σ, c) içindeki k

KOMISYON = 0.0010             # her yönde %0,10
KAYMA = 0.0005                # her yönde %0,05
TEK_YON_MALIYET = KOMISYON + KAYMA                                   # %0,15
# Tam turun log cinsinden maliyeti: 1,0015'ten alıp 0,9985'ten satmak.
# ln(1,0015 / 0,9985) ≈ 0,0030 -> tam olarak başa baş noktası.
TUR_MALIYETI_LOG = math.log((1 + TEK_YON_MALIYET) / (1 - TEK_YON_MALIYET))


def saatlik_log_getiri(kapanis: np.ndarray) -> np.ndarray:
    """g(i) = ln(C(i) / C(i-1)). İlk eleman hesaplanamaz -> NaN."""
    kapanis = np.asarray(kapanis, dtype=float)
    g = np.full(kapanis.shape, np.nan)
    g[1:] = np.log(kapanis[1:] / kapanis[:-1])
    return g


def gecmis_sigma(kapanis: np.ndarray, pencere: int = SIGMA_PENCERE) -> np.ndarray:
    """σ(t): g(t-pencere+1) ... g(t) değerlerinin standart sapması (ddof=1).

    Yalnızca t'ye kadar kapanmış mumları kullanır -> geleceğe bakmaz.
    İlk `pencere` satırda yeterli geçmiş yoktur -> NaN.
    """
    g = saatlik_log_getiri(kapanis)
    sigma = np.full(g.shape, np.nan)
    if len(g) <= pencere:
        return sigma
    # g[0] NaN olduğu için ilk geçerli pencere g[1..pencere] -> t = pencere
    pencereler = np.lib.stride_tricks.sliding_window_view(g[1:], pencere)
    sigma[pencere:] = pencereler.std(axis=1, ddof=1)
    return sigma


def esik(sigma: np.ndarray, k: float = K_VARSAYILAN,
         c: float = TUR_MALIYETI_LOG) -> np.ndarray:
    """θ(t) = max(k · 2 · σ(t), c).   2 = √4: saatlik oynaklık -> 4 saatlik."""
    sigma = np.asarray(sigma, dtype=float)
    theta = np.maximum(k * 2.0 * sigma, c)
    theta[np.isnan(sigma)] = np.nan
    return theta


def ileri_getiri(acilis: np.ndarray, kapanis: np.ndarray, ufuk: int = UFUK) -> np.ndarray:
    """r(t) = ln( C(t+ufuk) / O(t+1) ).  Son `ufuk` satırın geleceği yok -> NaN."""
    acilis = np.asarray(acilis, dtype=float)
    kapanis = np.asarray(kapanis, dtype=float)
    r = np.full(acilis.shape, np.nan)
    n = len(acilis)
    if n > ufuk:
        r[: n - ufuk] = np.log(kapanis[ufuk:] / acilis[1 : n - ufuk + 1])
    return r


def siniflandir(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """r > θ -> YÜKSELİŞ, r < -θ -> DÜŞÜŞ, aksi YATAY; hesaplanamayan -> GECERSIZ."""
    r = np.asarray(r, dtype=float)
    theta = np.asarray(theta, dtype=float)
    etiket = np.full(r.shape, YATAY, dtype=np.int8)
    etiket[r > theta] = YUKSELIS
    etiket[r < -theta] = DUSUS
    etiket[np.isnan(r) | np.isnan(theta)] = GECERSIZ
    return etiket


def etiket_uret(acilis: np.ndarray, kapanis: np.ndarray,
                k: float = K_VARSAYILAN) -> np.ndarray:
    """Tüm adımları birleştirir: mumlar -> 3 sınıflı etiket dizisi."""
    theta = esik(gecmis_sigma(kapanis), k=k)
    r = ileri_getiri(acilis, kapanis)
    return siniflandir(r, theta)
