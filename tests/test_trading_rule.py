"""shared/trading_rule.py testleri — spec Bölüm 3 ve S1/S2 kararlarının kanıtı.

Senaryolarda saatler (t) şöyle okunur: "t mumu kapandı, karar veriliyor,
emir t+1'in açılışında gerçekleşiyor". Fiyatları sabit 100 tutuyoruz ki
yalnızca kuralı test edelim.
"""

import math

import pytest

from shared.labels import TUR_MALIYETI_LOG
from shared.trading_rule import (AL, BEKLE, NAKIT, POZISYON, SAT, TUT, Durum,
                                 Maliyet, karar, simule_et)

YUKARI = (0.10, 0.80)   # (p_dusus, p_yukselis): güçlü yükseliş sinyali
YATAY_ = (0.10, 0.20)   # sinyal yok
ASAGI = (0.80, 0.10)    # güçlü düşüş sinyali


def senaryo(sinyaller, fiyat=100.0):
    """Sinyal listesinden simülasyon çalıştırır. Son saat için dolum fiyatı eklenir."""
    n = len(sinyaller) + 1
    p_dusus = [s[0] for s in sinyaller] + [0.0]
    p_yukselis = [s[1] for s in sinyaller] + [0.0]
    return simule_et([fiyat] * n, p_dusus, p_yukselis, p_star=0.50)


# --- Temel kural (spec 3.3) --------------------------------------------------
def test_nakitte_yukselis_gelince_al():
    assert karar(Durum(), *YUKARI)[0] == AL


def test_nakitte_dusus_hicbir_sey_yaptirmaz():
    # Spot işlem, açığa satış yok: elde BTC yokken düşüş sinyali boşa gider
    assert karar(Durum(), *ASAGI)[0] == BEKLE


def test_esik_kesin_buyuktur():
    # p = p* ise işlem YOK (kural ">" diyor, ">=" değil)
    assert karar(Durum(), 0.0, 0.50, p_star=0.50)[0] == BEKLE


def test_pozisyonda_dusus_gelince_hemen_sat():
    s = senaryo([YUKARI, ASAGI, YATAY_])
    assert len(s.islemler) == 1
    assert s.islemler[0]["neden"] == "dusus_sinyali"
    assert s.islemler[0]["tutulan_saat"] == 1


# --- S1: sayaç sıfırlanmaz ----------------------------------------------------
def test_S1_yeni_yukselis_sayaci_sifirlamaz():
    """Günlük #7 örneği: 10:00 AL -> 11:00 yine YÜKSELİŞ -> yine de 14:00'te SAT.
    Burada t=0 '10:00 kararı', t=1 '11:00 kararı' ... t=4 '14:00 kararı'."""
    s = senaryo([YUKARI, YUKARI, YATAY_, YATAY_, YATAY_, YATAY_])
    eylemler = [e for _, e, _ in s.eylemler]
    assert eylemler[:5] == [AL, TUT, TUT, TUT, SAT]
    assert s.islemler[0]["neden"] == "sure_doldu"
    assert s.islemler[0]["tutulan_saat"] == 4          # en fazla 4 saat


def test_S1_hep_yukselis_olsa_bile_4_saatte_satar():
    s = senaryo([YUKARI] * 5)
    assert s.islemler[0]["tutulan_saat"] == 4


# --- S2: satılan saatte yeniden alım yok -------------------------------------
def test_S2_sure_dolunca_ayni_saatte_alim_yok():
    """Günlük #8 örneği: süre dolan saatte model 'yükseliş' dese de ALIM YOK;
    bir sonraki saatte hâlâ yükseliş varsa alınır."""
    s = senaryo([YUKARI, YATAY_, YATAY_, YATAY_, YUKARI, YUKARI])
    eylemler = [e for _, e, _ in s.eylemler]
    assert eylemler[4] == SAT          # süre doldu, 'yükseliş' sinyaline rağmen
    assert eylemler[5] == AL           # yeni alım ancak bir sonraki saatte


def test_S2_sinyal_sonraki_saate_tasinmaz():
    """Günlük #8 örneği: 15:00'te DÜŞÜŞ, 16:00'da YATAY -> alma; 17:00 YÜKSELİŞ -> al."""
    s = senaryo([YUKARI, YATAY_, YATAY_, YATAY_, YUKARI,   # t=4 süre doldu, sat
                 ASAGI, YATAY_, YUKARI])                   # t=5,6 bekle; t=7 al
    eylemler = [e for _, e, _ in s.eylemler]
    assert eylemler[5:8] == [BEKLE, BEKLE, AL]


# --- Maliyet (spec 3.1) -------------------------------------------------------
def test_fiyat_degismezse_kayip_tam_tur_maliyeti():
    """Aynı fiyattan alıp satmak = yalnızca masraf ödemek (≈ -%0,30)."""
    s = senaryo([YUKARI, ASAGI])
    assert s.islemler[0]["getiri_log"] == pytest.approx(-TUR_MALIYETI_LOG)


def test_maliyet_carpanlari():
    m = Maliyet()
    assert m.alis_carpani == pytest.approx(1.0015)
    assert m.satis_carpani == pytest.approx(0.9985)


def test_whatif_maliyet_degisince_getiri_degisir():
    """Paneldeki 'masraf farklı olsaydı' hesabının temeli."""
    acilis = [100, 100, 101, 101]
    p_d, p_y = [0.1, 0.8, 0.1, 0.0], [0.8, 0.1, 0.1, 0.0]
    ucuz = simule_et(acilis, p_d, p_y, maliyet=Maliyet(0.0, 0.0))
    pahali = simule_et(acilis, p_d, p_y, maliyet=Maliyet(0.002, 0.001))
    assert ucuz.islemler[0]["getiri_log"] == pytest.approx(math.log(101 / 100))
    assert pahali.islemler[0]["getiri_log"] < ucuz.islemler[0]["getiri_log"]


def test_karar_durumu_degistirmez():
    """karar() yalnızca söyler; durumu değiştiren uygula()'dır (canlı botta önemli)."""
    d = Durum(POZISYON, 2, 100.0, 0)
    karar(d, *ASAGI)
    assert d.konum == POZISYON and d.sayac == 2
    assert NAKIT != POZISYON
