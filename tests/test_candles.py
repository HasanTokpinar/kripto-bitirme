"""shared/candles.py testleri — Bybit cevabını çözme ve kalite kontrolü (spec 1.2-1.4)."""

from shared.candles import (SAAT_MS, VERI_BASLANGIC_MS, VERI_BITIS_MS, bybit_listesini_coz,
                            eksik_saatler, hata_nedenleri, kalite_kontrolu, ms_metin, utc_ms)

T0 = utc_ms(2024, 1, 1, 0)


def mum(i, o=100.0, h=110.0, l=90.0, c=105.0, v=1.0):
    return {"t": T0 + i * SAAT_MS, "o": o, "h": h, "l": l, "c": c, "v": v}


def test_sabitler_sartnameyle_ayni():
    assert ms_metin(VERI_BASLANGIC_MS) == "2024-01-01 00:00"
    assert ms_metin(VERI_BITIS_MS) == "2026-11-30 23:00"
    beklenen = (VERI_BITIS_MS - VERI_BASLANGIC_MS) // SAAT_MS + 1
    assert 25_500 < beklenen < 25_600          # şartname: ≈ 25.550 saat


def test_metinler_sayiya_cevrilir():
    ham = [["1704070800000", "42.5", "43", "42", "42.8", "10.25", "999"],
           ["1704067200000", "42", "42.6", "41.9", "42.5", "5", "999"]]
    mumlar = bybit_listesini_coz(ham)
    assert mumlar[0] == {"t": 1704070800000, "o": 42.5, "h": 43.0, "l": 42.0,
                         "c": 42.8, "v": 10.25}
    assert isinstance(mumlar[1]["t"], int) and isinstance(mumlar[1]["c"], float)


def test_eskiden_yeniye_siralanir():
    ters = [mum(2), mum(1), mum(0)]                # Bybit yeniden eskiye gönderir
    temiz, _ = kalite_kontrolu(ters, T0, T0 + 2 * SAAT_MS)
    assert [m["t"] for m in temiz] == [T0, T0 + SAAT_MS, T0 + 2 * SAAT_MS]


def test_yinelenen_silinir_ilk_kayit_tutulur():
    ilk, ikinci = mum(1, c=101.0), mum(1, c=102.0)
    temiz, rapor = kalite_kontrolu([mum(0), ilk, ikinci], T0, T0 + SAAT_MS)
    assert len(temiz) == 2 and temiz[1]["c"] == 101.0
    assert rapor["yinelenen_silinen"] == 1


def test_eksik_saat_bulunur_ama_doldurulmaz():
    temiz, rapor = kalite_kontrolu([mum(0), mum(1), mum(3)], T0, T0 + 3 * SAAT_MS)
    assert len(temiz) == 3                          # doldurma YOK
    assert rapor["eksik_saat_sayisi"] == 1
    assert rapor["eksik_saatler"] == [ms_metin(T0 + 2 * SAAT_MS)]
    assert eksik_saatler([T0], T0, T0 + SAAT_MS) == [T0 + SAAT_MS]


def test_aralik_disi_mum_atilir():
    temiz, rapor = kalite_kontrolu([mum(-1), mum(0), mum(1), mum(2)], T0, T0 + SAAT_MS)
    assert [m["t"] for m in temiz] == [T0, T0 + SAAT_MS]
    assert rapor["aralik_disi_atilan"] == 2


def test_mantiksiz_satirlar_isaretlenir_silinmez():
    assert hata_nedenleri(mum(0)) == []
    assert "H<L" in hata_nedenleri(mum(0, h=80.0, l=90.0, o=85.0, c=85.0))
    assert "O_aralik_disi" in hata_nedenleri(mum(0, o=120.0))
    assert "C_aralik_disi" in hata_nedenleri(mum(0, c=80.0))
    assert "V<0" in hata_nedenleri(mum(0, v=-1.0))
    assert "fiyat<=0" in hata_nedenleri(mum(0, o=0.0, l=0.0))

    temiz, rapor = kalite_kontrolu([mum(0), mum(1, v=-5.0)], T0, T0 + SAAT_MS)
    assert len(temiz) == 2                          # işaretlenir ama SİLİNMEZ
    assert rapor["isaretli_satir_sayisi"] == 1
    assert rapor["isaretli_satirlar"][0]["nedenler"] == ["V<0"]
