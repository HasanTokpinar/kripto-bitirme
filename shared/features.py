"""
shared/features.py — Gösterge havuzu: 33 gösterge (bağımsız değişkenler)            [spec Bölüm 4]
=====================================================================================================

Bu dosya ne yapar?
  Saatlik mumlardan (O, H, L, C, V) modele verilecek 33 göstergeyi hesaplar.
  (Şartnamedeki 35'lik havuzdan pilot sonrası willr_14 ve roc_12 çıkarıldı: spec 4.4, Günlük #26.)
  Eğitim, backtest ve canlı bot AYNI fonksiyonu çağırır -> iki yerde aynı sayılar çıkar.

Şartnamedeki kurallar (4.1):
  1) Yalnızca geçmiş: t satırı yalnızca t ve öncesindeki mumlarla hesaplanır.
     (tests/test_features.py "gelecek sızıntısı" testi bunu kontrol eder.)
  2) Fiyat düzeyinden bağımsız: ham fiyat YOK; hepsi oran, getiri ya da 0-100 ölçeği.
  3) Yalnızca numpy (Lambda paketi küçük kalsın). Harici kütüphane yalnızca testlerde.
  4) Isınma: ilk ISINMA = 600 satır kullanılmaz (EMA-200'ün oturması için).

Yumuşatma kuralları (bilinçli seçimler):
  - EMA_n   : alfa = 2/(n+1), ilk değer = serinin ilk değeri (pandas ewm(adjust=False) ile aynı).
  - Wilder_n: alfa = 1/n, aynı başlangıç (RSI, ATR, ADX için klasik Wilder yumuşatması).
  Başlangıç değerinin etkisi her saat küçülür; 600 satırlık ısınmadan sonra ihmal edilebilir.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ISINMA = 600

GOSTERGE_ADLARI = (
    # Getiri
    "ret_1", "ret_4", "ret_12", "ret_24", "ret_72",
    # Fiyat/Trend
    "dist_ema_9", "dist_ema_21", "dist_ema_50", "dist_ema_200", "ema_9_21",
    "macd", "macd_signal", "macd_hist", "keltner_pos",
    # Momentum
    "rsi_7", "rsi_14", "stoch_k", "stoch_d", "cci_20",
    # Oynaklık
    "atr_14", "bb_pctb", "bb_width", "vol_24", "vol_168", "range_1",
    # Hacim
    "vol_ratio_24", "obv_slope_24", "mfi_14", "cmf_20", "dist_vwap_24",
    # Trend gücü
    "adx_14", "plus_di_14", "minus_di_14",
)
assert len(GOSTERGE_ADLARI) == 33


# ================================================================ yardımcılar
def _kaydir(x: np.ndarray, n: int) -> np.ndarray:
    """x(t-n): ilk n değer NaN (geçmişi olmayan yer)."""
    y = np.full_like(x, np.nan, dtype=float)
    if n < len(x):
        y[n:] = x[:-n] if n > 0 else x
    return y


def _ustel(x: np.ndarray, alfa: float) -> np.ndarray:
    """Üssel ortalama: y0 = x0, y(t) = alfa*x(t) + (1-alfa)*y(t-1). NaN'ler atlanır."""
    y = np.full(len(x), np.nan)
    onceki = np.nan
    for i, xi in enumerate(x):
        if np.isnan(xi):
            y[i] = onceki
            continue
        onceki = xi if np.isnan(onceki) else alfa * xi + (1.0 - alfa) * onceki
        y[i] = onceki
    return y


def ema(x: np.ndarray, n: int) -> np.ndarray:
    return _ustel(x, 2.0 / (n + 1))


def wilder(x: np.ndarray, n: int) -> np.ndarray:
    return _ustel(x, 1.0 / n)


def _kayan(x: np.ndarray, n: int, islem) -> np.ndarray:
    """Son n değer üzerinde işlem (t dahil, geçmişe doğru). İlk n-1 değer NaN."""
    y = np.full(len(x), np.nan)
    if len(x) >= n:
        y[n - 1:] = islem(sliding_window_view(x, n), axis=1)
    return y


def kayan_toplam(x, n):
    return _kayan(x, n, np.sum)


def kayan_ortalama(x, n):
    return _kayan(x, n, np.mean)


def kayan_max(x, n):
    return _kayan(x, n, np.max)


def kayan_min(x, n):
    return _kayan(x, n, np.min)


def kayan_std(x, n, ddof=0):
    return _kayan(x, n, lambda a, axis: np.std(a, axis=axis, ddof=ddof))


def _bol(pay, payda, bos=np.nan):
    """Sıfıra bölmeye karşı güvenli bölme; payda 0 ise `bos` döner."""
    pay, payda = np.asarray(pay, float), np.asarray(payda, float)
    sonuc = np.full(np.broadcast(pay, payda).shape, bos, dtype=float)
    np.divide(pay, payda, out=sonuc, where=(payda != 0) & ~np.isnan(payda))
    sonuc[np.isnan(pay) | np.isnan(payda)] = np.nan
    return sonuc


def gercek_aralik(h, l, c):
    """True Range: max(H-L, |H-C(t-1)|, |L-C(t-1)|). İlk satırda yalnızca H-L."""
    onceki_c = _kaydir(c, 1)
    tr = np.maximum(h - l, np.maximum(np.abs(h - onceki_c), np.abs(l - onceki_c)))
    tr[0] = h[0] - l[0]
    return tr


def atr(h, l, c, n):
    return wilder(gercek_aralik(h, l, c), n)


def rsi(c, n):
    fark = np.diff(c, prepend=np.nan)
    kazanc = np.where(fark > 0, fark, 0.0)
    kayip = np.where(fark < 0, -fark, 0.0)
    kazanc[0] = kayip[0] = np.nan                  # ilk satırda fark yok
    ort_k, ort_y = wilder(kazanc, n), wilder(kayip, n)
    rs = _bol(ort_k, ort_y, bos=np.inf)
    return np.where(np.isinf(rs), 100.0, 100.0 - 100.0 / (1.0 + rs))


def adx(h, l, c, n=14):
    """ADX, +DI, -DI (Wilder). Hepsi 0-100."""
    yukari = h - _kaydir(h, 1)
    asagi = _kaydir(l, 1) - l
    arti_dm = np.where((yukari > asagi) & (yukari > 0), yukari, 0.0)
    eksi_dm = np.where((asagi > yukari) & (asagi > 0), asagi, 0.0)
    arti_dm[0] = eksi_dm[0] = np.nan
    tr = gercek_aralik(h, l, c)
    tr[0] = np.nan
    atr_n = wilder(tr, n)
    arti_di = 100.0 * _bol(wilder(arti_dm, n), atr_n, bos=0.0)
    eksi_di = 100.0 * _bol(wilder(eksi_dm, n), atr_n, bos=0.0)
    dx = 100.0 * _bol(np.abs(arti_di - eksi_di), arti_di + eksi_di, bos=0.0)
    return wilder(dx, n), arti_di, eksi_di


# ================================================================ ana fonksiyon
def gostergeleri_hesapla(o, h, l, c, v) -> np.ndarray:
    """33 göstergeyi hesaplar. Dönüş: (N, 33) dizi, sütun sırası = GOSTERGE_ADLARI.

    İlk satırlarda NaN olabilir; ISINMA satırdan sonrası kullanılır.
    """
    o, h, l, c, v = (np.asarray(x, dtype=float) for x in (o, h, l, c, v))
    s = {}
    log_c = np.log(c)
    g = np.diff(log_c, prepend=np.nan)             # saatlik log getiri

    # --- Getiri
    for n in (1, 4, 12, 24, 72):
        s[f"ret_{n}"] = log_c - _kaydir(log_c, n)

    # --- Fiyat/Trend
    ema_n = {n: ema(c, n) for n in (9, 12, 20, 21, 26, 50, 200)}
    for n in (9, 21, 50, 200):
        s[f"dist_ema_{n}"] = c / ema_n[n] - 1.0
    s["ema_9_21"] = ema_n[9] / ema_n[21] - 1.0
    macd_ham = ema_n[12] - ema_n[26]
    sinyal_ham = ema(macd_ham, 9)
    s["macd"] = macd_ham / c
    s["macd_signal"] = sinyal_ham / c
    s["macd_hist"] = (macd_ham - sinyal_ham) / c
    # Keltner(20, ATR10, 2): orta = EMA20, üst = orta + 2*ATR10
    s["keltner_pos"] = _bol(c - ema_n[20], 2.0 * atr(h, l, c, 10))

    # --- Momentum
    s["rsi_7"], s["rsi_14"] = rsi(c, 7), rsi(c, 14)
    en_yuksek14, en_dusuk14 = kayan_max(h, 14), kayan_min(l, 14)
    aralik14 = en_yuksek14 - en_dusuk14
    s["stoch_k"] = 100.0 * _bol(c - en_dusuk14, aralik14, bos=0.5)
    s["stoch_d"] = kayan_ortalama(s["stoch_k"], 3)
    tp = (h + l + c) / 3.0                          # tipik fiyat
    tp_ort = kayan_ortalama(tp, 20)
    mad = _kayan(tp, 20, lambda a, axis: np.mean(np.abs(a - a.mean(axis=1, keepdims=True)),
                                                  axis=1))
    s["cci_20"] = _bol(tp - tp_ort, 0.015 * mad, bos=0.0)

    # --- Oynaklık
    s["atr_14"] = atr(h, l, c, 14) / c
    bb_orta = kayan_ortalama(c, 20)
    bb_sd = kayan_std(c, 20, ddof=0)
    bb_ust, bb_alt = bb_orta + 2 * bb_sd, bb_orta - 2 * bb_sd
    s["bb_pctb"] = _bol(c - bb_alt, bb_ust - bb_alt, bos=0.5)
    s["bb_width"] = (bb_ust - bb_alt) / bb_orta
    s["vol_24"] = kayan_std(g, 24, ddof=1)          # etiketteki σ ile aynı tanım (ddof=1)
    s["vol_168"] = kayan_std(g, 168, ddof=1)
    s["range_1"] = (h - l) / c

    # --- Hacim
    v_top24 = kayan_toplam(v, 24)
    s["vol_ratio_24"] = np.log(_bol(v, kayan_ortalama(v, 24)))
    # OBV(t) - OBV(t-24) = son 24 saatte işaret(ΔC)*V toplamı -> başlangıç noktasından bağımsız
    isaret = np.sign(np.diff(c, prepend=np.nan))
    isaret[0] = 0.0
    s["obv_slope_24"] = _bol(kayan_toplam(isaret * v, 24), v_top24, bos=0.0)
    para_akisi = tp * v
    tp_fark = np.diff(tp, prepend=np.nan)
    pozitif = np.where(tp_fark > 0, para_akisi, 0.0)
    negatif = np.where(tp_fark < 0, para_akisi, 0.0)
    pozitif[0] = negatif[0] = np.nan
    oran = _bol(kayan_toplam(pozitif, 14), kayan_toplam(negatif, 14), bos=np.inf)
    s["mfi_14"] = np.where(np.isinf(oran), 100.0, 100.0 - 100.0 / (1.0 + oran))
    carpan = _bol((c - l) - (h - c), h - l, bos=0.0)    # para akışı çarpanı (-1..1)
    s["cmf_20"] = _bol(kayan_toplam(carpan * v, 20), kayan_toplam(v, 20), bos=0.0)
    s["dist_vwap_24"] = c / _bol(kayan_toplam(tp * v, 24), v_top24) - 1.0

    # --- Trend gücü
    s["adx_14"], s["plus_di_14"], s["minus_di_14"] = adx(h, l, c, 14)

    return np.column_stack([s[ad] for ad in GOSTERGE_ADLARI])


def mumlardan_hesapla(mumlar: list[dict]) -> np.ndarray:
    """Canlı bot için: [{"t","o","h","l","c","v"}, ...] listesinden (N, 33) dizi."""
    return gostergeleri_hesapla(*(np.array([m[k] for m in mumlar], dtype=float)
                                  for k in ("o", "h", "l", "c", "v")))
