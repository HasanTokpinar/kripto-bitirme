"""Walk-forward düzeni, ön işleme, ölçütler ve çalıştırıcı testleri (spec 4.3, 5, 6.1-6.2)."""

import math

import numpy as np
import pandas as pd
import pytest

from research import run_wf
from research.metrics import (ALIS_LOG, SATIS_LOG, al_ve_tut_serisi, azami_dusus, p_star_sec,
                              sharpe, strateji_serisi)
from research.preprocess import OnIsleme, sinif_agirliklari
from research.walkforward import BOSLUK_MS, pencereler, tablo_hazirla
from shared.candles import KILITLI_TEST_BASLANGIC_MS, SAAT_MS, ms_metin, utc_ms
from shared.trading_rule import simule_et


# ---------------------------------------------------------------- pencere düzeni
def test_20_pencere_ocak2025_agustos2026():
    p = pencereler()
    assert len(p) == 20
    assert ms_metin(p[0].test_bas) == "2025-01-01 00:00"
    assert ms_metin(p[-1].test_bas) == "2026-08-01 00:00"
    assert p[-1].test_bit == KILITLI_TEST_BASLANGIC_MS          # kilitli teste değmez


def test_dilimler_sirali_bosluklu_ve_12_ay():
    for p in pencereler():
        assert p.fit_bas < p.fit_bit < p.dog_bas < p.dog_bit < p.test_bas < p.test_bit
        assert p.dog_bas - p.fit_bit == BOSLUK_MS               # 24 saat boşluk
        assert p.test_bas - p.dog_bit == BOSLUK_MS
        # FIT + DOĞRULAMA = test ayından önceki 12 ay
        assert ms_metin(p.fit_bas)[5:7] == ms_metin(p.test_bas)[5:7]
        assert int(ms_metin(p.test_bas)[:4]) - int(ms_metin(p.fit_bas)[:4]) == 1


def test_ayar_aramasi_her_3_pencerede_bir():
    p = pencereler()
    assert [x.no for x in p if x.arama_yapilir] == [1, 4, 7, 10, 13, 16, 19]
    assert p[1].arama_penceresi == 1 and p[5].arama_penceresi == 4
    assert p[19].arama_penceresi == 19


# ---------------------------------------------------------------- ön işleme
def test_on_isleme_yalnizca_fitten_ogrenir():
    rng = np.random.default_rng(0)
    fit = rng.normal(5, 2, (1000, 3))
    on = OnIsleme().ogren(fit)
    z = on.uygula(fit)
    assert np.allclose(z.mean(0), 0, atol=1e-9) and np.allclose(z.std(0), 1, atol=1e-9)
    uc = on.uygula(np.full((1, 3), 1e9))                       # uç değer FIT'in %99'una çekilir
    assert np.allclose(uc, on.uygula(on.ust[None, :]))
    kopya = OnIsleme.sozlukten(on.sozluk())
    assert np.allclose(kopya.uygula(fit), z)
    with pytest.raises(RuntimeError):
        OnIsleme().uygula(fit)


def test_sinif_agirliklari_formulu():
    y = np.array([0] * 10 + [1] * 70 + [2] * 20)
    w = sinif_agirliklari(y)
    assert np.allclose(w, [100 / 30, 100 / 210, 100 / 60])        # N / (3 · N_c)


# ---------------------------------------------------------------- işlem ölçütleri
def test_saatlik_seri_islem_getirileriyle_tutarli():
    rng = np.random.default_rng(1)
    a = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 300)))
    p_yuk = rng.uniform(0, 1, 300)
    p_dus = rng.uniform(0, 1, 300)
    r, k = strateji_serisi(a, p_dus, p_yuk, 0.6)
    sim = simule_et(a, p_dus, p_yuk, 0.6)
    beklenen = sum(i["getiri_log"] for i in sim.islemler)
    if sim.son_durum.konum == "POZISYON":                       # dönem sonu zorunlu kapanış
        beklenen += math.log(a[-1] * math.exp(SATIS_LOG) / sim.son_durum.giris_fiyati)
    assert k >= len(sim.islemler) > 5
    assert math.isclose(r.sum(), beklenen, rel_tol=1e-9, abs_tol=1e-12)


def test_al_ve_tut():
    a = np.array([100.0, 110.0, 105.0, 120.0])
    r = al_ve_tut_serisi(a)
    assert math.isclose(r.sum(), math.log(120 / 100) - ALIS_LOG + SATIS_LOG)


def test_sharpe_ve_dusus():
    assert sharpe(np.zeros(50)) == 0.0
    assert sharpe([0.01, 0.02, 0.01, 0.02]) > 0
    assert math.isclose(azami_dusus(np.log([1.0, 0.5, 2.0])), 0.5)   # 1 -> 0,5 -> 1


def test_p_star_yetersiz_islemde_050():
    a = np.linspace(100, 101, 50)
    p, tablo = p_star_sec(a, np.zeros(50), np.zeros(50))       # hiç sinyal yok -> 0 işlem
    assert p == 0.50 and all(s["islem"] == 0 for s in tablo)


def test_b1_kurali():
    d = pd.DataFrame({"ret_4": [0.02, -0.02, 0.001], "theta": [0.01, 0.01, 0.01]})
    assert run_wf.b1_olasilik(d).argmax(1).tolist() == [2, 0, 1]


# ---------------------------------------------------------------- çalıştırıcı (küçük duman testi)
@pytest.fixture(scope="module")
def kucuk_tablo():
    rng = np.random.default_rng(7)
    t = np.arange(utc_ms(2024, 1, 1), utc_ms(2025, 3, 1), SAAT_MS)
    n = len(t)
    c = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.005, n)))
    o = np.r_[c[0], c[:-1]]
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
    return tablo_hazirla(pd.DataFrame({"t": t, "o": o, "h": h, "l": l, "c": c,
                                       "v": rng.lognormal(5, 0.5, n)}))


def test_kilitli_test_verisi_tabloya_girmez():
    t = np.arange(utc_ms(2026, 8, 1), utc_ms(2026, 9, 3), SAAT_MS)
    df = pd.DataFrame({"t": t, "o": 1.0, "h": 1.0, "l": 1.0, "c": 1.0, "v": 1.0})
    assert tablo_hazirla(df).t.max() < KILITLI_TEST_BASLANGIC_MS


def test_m1_calisir_ve_kaldigi_yerden_devam_eder(kucuk_tablo, tmp_path, monkeypatch):
    monkeypatch.setattr(run_wf.xgb, "ayar_ornekle",
                        lambda rng: {"max_depth": 3, "learning_rate": float(rng.uniform(.05, .3)),
                                     "n_estimators": 20, "subsample": 0.8})
    pens = pencereler()[:2]
    ozet = run_wf.calistir("M1", kucuk_tablo, tmp_path, pens, deneme_sayisi=2, yaz=lambda s: None)
    assert ozet["pencere_sayisi"] == 2 and "birlesik_tahmin" in ozet
    assert (tmp_path / "arama_P01" / "deneme_01.json").exists()
    assert (tmp_path / "P02.json").exists() and (tmp_path / "P02_tahmin.parquet").exists()

    sayac = {"n": 0}
    gercek = run_wf.xgb.egit
    monkeypatch.setattr(run_wf.xgb, "egit", lambda *a, **k: (sayac.__setitem__("n", sayac["n"] + 1),
                                                             gercek(*a, **k))[1])
    run_wf.calistir("M1", kucuk_tablo, tmp_path, pens, deneme_sayisi=2, yaz=lambda s: None)
    assert sayac["n"] == 0                                       # her şey diskteydi -> yeniden eğitim yok
