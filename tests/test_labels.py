"""shared/labels.py testleri — spec Bölüm 2'nin koda doğru aktarıldığını kanıtlar.

Çalıştırma (proje klasöründe, .venv açıkken):   pytest -v
"""

import math

import numpy as np
import pytest

from shared.labels import (DUSUS, GECERSIZ, SIGMA_PENCERE, TUR_MALIYETI_LOG,
                           UFUK, YATAY, YUKSELIS, esik, etiket_uret,
                           gecmis_sigma, ileri_getiri, saatlik_log_getiri,
                           siniflandir)


def rastgele_fiyatlar(n=600, tohum=0):
    """Sahte ama gerçekçi fiyat serisi (rastgele yürüyüş)."""
    rng = np.random.default_rng(tohum)
    kapanis = 60_000 * np.exp(np.cumsum(rng.normal(0, 0.004, n)))
    acilis = np.concatenate([[kapanis[0]], kapanis[:-1]])   # açılış ≈ önceki kapanış
    return acilis, kapanis


# --- spec 2.3: maliyet eşiği -------------------------------------------------
def test_tur_maliyeti_yaklasik_yuzde_0_30():
    # ln(1,0015/0,9985) başa baş noktası ≈ 0,0030
    assert TUR_MALIYETI_LOG == pytest.approx(0.0030, abs=1e-5)


# --- spec 2.5: şartnamedeki örnek birebir -----------------------------------
def test_spec_ornegi_yukselis_ve_yatay():
    theta = esik(np.array([0.0040]))                 # σ = %0,40
    assert theta[0] == pytest.approx(0.0040)         # max(0,5·2·0,004 ; 0,003)

    r_yukari = np.array([math.log(60_300 / 60_000)])  # ≈ +%0,50
    r_az = np.array([math.log(59_880 / 60_000)])      # ≈ -%0,20
    assert siniflandir(r_yukari, theta)[0] == YUKSELIS
    assert siniflandir(r_az, theta)[0] == YATAY


def test_esik_maliyetin_altina_inmez():
    # Çok sakin piyasa: σ çok küçük -> θ yine de maliyet kadar olmalı
    theta = esik(np.array([0.0001]))
    assert theta[0] == pytest.approx(TUR_MALIYETI_LOG)


def test_dusus_sinifi():
    theta = esik(np.array([0.0040]))
    r = np.array([math.log(59_600 / 60_000)])         # ≈ -%0,67
    assert siniflandir(r, theta)[0] == DUSUS


# --- spec 2.3: σ yalnızca geçmişe bakar --------------------------------------
def test_sigma_elle_hesapla_ayni():
    _, kapanis = rastgele_fiyatlar()
    sigma = gecmis_sigma(kapanis)
    g = saatlik_log_getiri(kapanis)
    t = 400
    beklenen = np.std(g[t - SIGMA_PENCERE + 1 : t + 1], ddof=1)
    assert sigma[t] == pytest.approx(beklenen)


def test_sigma_ilk_168_satir_yok():
    _, kapanis = rastgele_fiyatlar()
    sigma = gecmis_sigma(kapanis)
    assert np.isnan(sigma[:SIGMA_PENCERE]).all()
    assert not np.isnan(sigma[SIGMA_PENCERE])


def test_sigma_gelecege_bakmiyor():
    """SIZINTI TESTİ: veri t noktasında kesilince geçmiş σ değerleri DEĞİŞMEMELİ.
    Değişseydi, σ hesaplanırken gelecekteki mumlar kullanılıyor demekti."""
    _, kapanis = rastgele_fiyatlar(n=600)
    tam = gecmis_sigma(kapanis)
    kesik = gecmis_sigma(kapanis[:350])
    np.testing.assert_allclose(tam[:350], kesik, equal_nan=True)


# --- spec 2.2: getiri ve geçersiz satırlar -----------------------------------
def test_ileri_getiri_formulu():
    acilis, kapanis = rastgele_fiyatlar()
    r = ileri_getiri(acilis, kapanis)
    assert r[0] == pytest.approx(math.log(kapanis[4] / acilis[1]))
    assert np.isnan(r[-UFUK:]).all()                # son 4 saatin geleceği yok


def test_etiket_basi_ve_sonu_gecersiz():
    acilis, kapanis = rastgele_fiyatlar()
    etiket = etiket_uret(acilis, kapanis)
    assert (etiket[:SIGMA_PENCERE] == GECERSIZ).all()
    assert (etiket[-UFUK:] == GECERSIZ).all()
    gecerli = etiket[SIGMA_PENCERE:-UFUK]
    assert set(np.unique(gecerli)) <= {DUSUS, YATAY, YUKSELIS}
