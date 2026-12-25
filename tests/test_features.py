"""shared/features.py testleri (spec 4.5).

(a) Doğruluk: numpy göstergeleri harici kütüphaneyle (`ta`) ya da pandas ile aynı sonucu veriyor mu?
(b) Gelecek sızıntısı: veri t'de kesilip yeniden hesaplandığında t satırı DEĞİŞMEMELİ.
(c) Fiyat düzeyinden bağımsızlık: fiyatlar 2 katına, hacim 3 katına çıkınca göstergeler değişmemeli.

Veri: tohumlu rastgele yürüyüşle üretilmiş sentetik mumlar (gerçek veriye bağlı değil).
"""

import numpy as np
import pandas as pd
import pytest

from shared.features import (GOSTERGE_ADLARI, ISINMA, gostergeleri_hesapla,
                             mumlardan_hesapla)
from shared.labels import gecmis_sigma

ta = pytest.importorskip("ta")          # yalnızca testlerde gereken kütüphane

N = 1500


@pytest.fixture(scope="module")
def mumlar():
    rng = np.random.default_rng(42)
    c = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.005, N)))
    o = np.r_[c[0], c[:-1]]                                 # açılış = önceki kapanış
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, N)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, N)))
    v = rng.lognormal(5, 0.5, N)
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v})


@pytest.fixture(scope="module")
def X(mumlar):
    m = mumlar
    return pd.DataFrame(gostergeleri_hesapla(m.o, m.h, m.l, m.c, m.v), columns=GOSTERGE_ADLARI)


def ayni(bizim, referans, tol=1e-6):
    a, b = np.asarray(bizim)[ISINMA:], np.asarray(referans)[ISINMA:]
    olcek = max(np.nanstd(b), 1e-12)
    assert np.nanmax(np.abs(a - b)) / olcek < tol


def test_33_gosterge_ve_isinmadan_sonra_bosluk_yok(X):
    assert X.shape == (N, 33) and len(set(GOSTERGE_ADLARI)) == 33
    assert "willr_14" not in GOSTERGE_ADLARI and "roc_12" not in GOSTERGE_ADLARI   # pilot, #26
    sonrasi = X.values[ISINMA:]
    assert not np.isnan(sonrasi).any() and not np.isinf(sonrasi).any()


def test_ta_kutuphanesiyle_ayni(mumlar, X):
    o, h, l, c, v = mumlar.o, mumlar.h, mumlar.l, mumlar.c, mumlar.v
    st = ta.momentum.StochasticOscillator(h, l, c, 14, 3)
    bb = ta.volatility.BollingerBands(c, 20, 2)
    macd = ta.trend.MACD(c, 26, 12, 9)
    adx = ta.trend.ADXIndicator(h, l, c, 14)
    kc = ta.volatility.KeltnerChannel(h, l, c, 20, 10, original_version=False, multiplier=2)
    vwap = ta.volume.VolumeWeightedAveragePrice(h, l, c, v, 24).volume_weighted_average_price()
    referans = {
        "rsi_7": ta.momentum.RSIIndicator(c, 7).rsi(),
        "rsi_14": ta.momentum.RSIIndicator(c, 14).rsi(),
        "stoch_k": st.stoch(), "stoch_d": st.stoch_signal(),
        "cci_20": ta.trend.CCIIndicator(h, l, c, 20).cci(),
        "atr_14": ta.volatility.AverageTrueRange(h, l, c, 14).average_true_range() / c,
        "bb_pctb": bb.bollinger_pband(), "bb_width": bb.bollinger_wband() / 100,
        "mfi_14": ta.volume.MFIIndicator(h, l, c, v, 14).money_flow_index(),
        "cmf_20": ta.volume.ChaikinMoneyFlowIndicator(h, l, c, v, 20).chaikin_money_flow(),
        "macd": macd.macd() / c, "macd_signal": macd.macd_signal() / c,
        "macd_hist": macd.macd_diff() / c,
        "adx_14": adx.adx(), "plus_di_14": adx.adx_pos(), "minus_di_14": adx.adx_neg(),
        "dist_vwap_24": c / vwap - 1,
        "keltner_pos": (c - kc.keltner_channel_mband())
                       / (kc.keltner_channel_hband() - kc.keltner_channel_mband()),
    }
    for ad, ref in referans.items():
        ayni(X[ad], ref)


def test_pandas_ile_ayni(mumlar, X):
    c, h, l, v = mumlar.c, mumlar.h, mumlar.l, mumlar.v
    log_c = np.log(c)
    for n in (1, 4, 12, 24, 72):
        ayni(X[f"ret_{n}"], log_c - log_c.shift(n))
    for n in (9, 21, 50, 200):
        ayni(X[f"dist_ema_{n}"], c / c.ewm(span=n, adjust=False).mean() - 1)
    ayni(X["ema_9_21"], c.ewm(span=9, adjust=False).mean()
         / c.ewm(span=21, adjust=False).mean() - 1)
    g = log_c.diff()
    ayni(X["vol_24"], g.rolling(24).std())
    ayni(X["vol_168"], g.rolling(168).std())
    ayni(X["vol_168"], gecmis_sigma(c.values))             # etiketteki σ ile birebir aynı
    ayni(X["range_1"], (h - l) / c)
    ayni(X["vol_ratio_24"], np.log(v / v.rolling(24).mean()))
    obv = ta.volume.OnBalanceVolumeIndicator(c, v).on_balance_volume()
    ayni(X["obv_slope_24"], (obv - obv.shift(24)) / v.rolling(24).sum())


@pytest.mark.parametrize("k", [ISINMA, 777, 1100, N - 1])
def test_gelecek_sizintisi_yok(mumlar, X, k):
    m = mumlar.iloc[: k + 1]                               # t = k anında kes
    kesik = gostergeleri_hesapla(m.o, m.h, m.l, m.c, m.v)
    np.testing.assert_allclose(kesik[k], X.values[k], rtol=1e-10, atol=1e-12)


def test_fiyat_ve_hacim_duzeyinden_bagimsiz(mumlar, X):
    m = mumlar
    olcekli = gostergeleri_hesapla(2 * m.o, 2 * m.h, 2 * m.l, 2 * m.c, 3 * m.v)
    np.testing.assert_allclose(olcekli[ISINMA:], X.values[ISINMA:], rtol=1e-8, atol=1e-9)


def test_canli_bot_mum_listesiyle_ayni_sonuc(mumlar, X):
    liste = [{"t": i, "o": r.o, "h": r.h, "l": r.l, "c": r.c, "v": r.v}
             for i, r in enumerate(mumlar.itertuples())]
    np.testing.assert_array_equal(mumlardan_hesapla(liste), X.values)


def test_canlidaki_1000_mum_egitimle_ayni_sonucu_verir(mumlar, X):
    """Canlı bot yalnızca son 1000 mumu görür; eğitim 2024'ten beri tüm veriyi.
    Son satırdaki göstergeler pratikte aynı olmalı (fark < 0,001 standart sapma)."""
    m = mumlar.iloc[-1000:]
    canli = gostergeleri_hesapla(m.o, m.h, m.l, m.c, m.v)[-1]
    olcek = np.nanstd(X.values[ISINMA:], axis=0)
    assert np.max(np.abs(canli - X.values[-1]) / olcek) < 1e-3
