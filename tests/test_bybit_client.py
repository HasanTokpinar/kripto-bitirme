"""live/bot/bybit_client.py testleri. Gerçek Bybit'e BAĞLANMAZ; sahte cevaplar kullanır.

Neden sahte cevap? Testler her zaman aynı sonucu vermeli ve internet olmadan da
çalışmalı (GitHub Actions ABD sunucularında çalışır). Sahte cevaplar, Lambda testinde
Bybit'ten gelen gerçek cevabın biçimiyle aynıdır.
"""

import pytest

from live.bot.bybit_client import (SAAT_MS, BybitHatasi, kapanmis_mumlari_al,
                                   kline_url)

SAAT_10 = 1_795_600_800_000          # bir saat başı (ms)
SAAT_11 = SAAT_10 + SAAT_MS
SAAT_12 = SAAT_11 + SAAT_MS


def bybit_cevabi(satirlar, kod=0, mesaj="OK"):
    return {"retCode": kod, "retMsg": mesaj,
            "result": {"category": "spot", "symbol": "BTCUSDT", "list": satirlar}}


def satir(t, fiyat):
    return [str(t), str(fiyat), str(fiyat + 50), str(fiyat - 50), str(fiyat + 10), "12.5", "740000"]


# Bybit'in gerçek davranışı: YENİDEN ESKİYE sıralı ve en üstte henüz bitmemiş mum
ORNEK = bybit_cevabi([satir(SAAT_12, 60200), satir(SAAT_11, 60100), satir(SAAT_10, 60000)])


def test_url_spot_ve_saatlik():
    url = kline_url(1000)
    assert "category=spot" in url            # tuzak 1: unutulursa vadeli piyasa gelir
    assert "interval=60" in url and "symbol=BTCUSDT" in url and "limit=1000" in url


def test_eskiden_yeniye_siralar():
    simdi = SAAT_12 + SAAT_MS + 60_000       # 13:01 -> üç mum da kapanmış
    mumlar = kapanmis_mumlari_al(simdi_ms=simdi, http_get=lambda url: ORNEK)
    assert [m["t"] for m in mumlar] == [SAAT_10, SAAT_11, SAAT_12]   # tuzak 2


def test_kapanmamis_mumu_atar():
    simdi = SAAT_12 + 60_000                 # 12:01 -> 12:00 mumu henüz bitmedi
    mumlar = kapanmis_mumlari_al(simdi_ms=simdi, http_get=lambda url: ORNEK)
    assert [m["t"] for m in mumlar] == [SAAT_10, SAAT_11]           # tuzak 3


def test_metinleri_sayiya_cevirir():
    mumlar = kapanmis_mumlari_al(simdi_ms=SAAT_12 + SAAT_MS, http_get=lambda url: ORNEK)
    m = mumlar[0]
    assert m == {"t": SAAT_10, "o": 60000.0, "h": 60050.0, "l": 59950.0, "c": 60010.0, "v": 12.5}


def test_bybit_hata_kodu_yakalanir():
    hatali = bybit_cevabi([], kod=10001, mesaj="params error")
    with pytest.raises(BybitHatasi, match="10001"):
        kapanmis_mumlari_al(http_get=lambda url: hatali)


def test_ag_hatasinda_yeniden_dener():
    """İlk iki istek başarısız, üçüncüsü başarılı -> sonuç gelmeli."""
    sayac = {"n": 0}

    def bazen_bozuk(url):
        sayac["n"] += 1
        if sayac["n"] < 3:
            raise TimeoutError("zaman aşımı")
        return ORNEK

    mumlar = kapanmis_mumlari_al(simdi_ms=SAAT_12 + SAAT_MS, http_get=bazen_bozuk, bekleme_sn=0)
    assert sayac["n"] == 3 and len(mumlar) == 3


def test_hep_hata_verirse_vazgecer():
    def hep_bozuk(url):
        raise TimeoutError("zaman aşımı")

    with pytest.raises(BybitHatasi, match="3 denemede"):
        kapanmis_mumlari_al(http_get=hep_bozuk, bekleme_sn=0)
