"""live/bot/handler.py testleri: botun saatlik akışı, BELLEKTE çalışan sahte bir Firestore ile.

Gerçek Bybit ya da Firestore'a bağlanmaz. Sahte Firestore, gerçeğinin üç işlemini
(olustur / alan_guncelle / oku) aynı kurallarla taklit eder.
"""

import pytest

from live.bot.firestore_rest import BelgeZatenVar, _yolu_ac
from live.bot.handler import calistir, gun_ve_saat, sahte_model, sahte_tahmin

SAAT_MS = 3_600_000
T0 = 1_795_701_600_000          # 2026-11-26 14:00 UTC


class BellekFirestore:
    def __init__(self):
        self.belgeler = {}

    def olustur(self, koleksiyon, kimlik, veri):
        yol = f"{koleksiyon}/{kimlik}"
        if yol in self.belgeler:
            raise BelgeZatenVar(yol)
        self.belgeler[yol] = dict(veri)

    def alan_guncelle(self, yol, alanlar):
        belge = self.belgeler.setdefault(yol, {})
        for alan, deger in alanlar.items():
            parcalar = _yolu_ac(alan)
            dugum = belge
            for p in parcalar[:-1]:
                dugum = dugum.setdefault(p, {})
            dugum[parcalar[-1]] = deger

    def oku(self, yol):
        return self.belgeler.get(yol)

    def listele(self, koleksiyon):
        on = koleksiyon + "/"
        return [(y[len(on):], v) for y, v in sorted(self.belgeler.items())
                if y.startswith(on) and "/" not in y[len(on):]]


def mumlar_uret(son_t, n=5, fiyat=60_000.0):
    return [{"t": son_t - (n - 1 - i) * SAAT_MS, "o": fiyat, "h": fiyat + 50,
             "l": fiyat - 50, "c": fiyat, "v": 10.0} for i in range(n)]


def kaynak(son_t):
    return lambda limit, simdi: mumlar_uret(son_t)


def sabit_tahmin(p_dusus, p_yukselis):
    def tahmin(model, mumlar):
        return {"p_dusus": p_dusus, "p_yatay": round(1 - p_dusus - p_yukselis, 6),
                "p_yukselis": p_yukselis, "sinif": "TEST"}
    return tahmin


# --- Yardımcılar ----------------------------------------------------------------
def test_gun_ve_saat_utc():
    assert gun_ve_saat(T0) == ("2026-11-26", "14")


def test_sahte_model_tekrarlanabilir_ve_toplam_1():
    m = mumlar_uret(T0)
    p1, p2 = sahte_model(m), sahte_model(m)
    assert p1 == p2                                            # aynı saat -> aynı tahmin
    assert sum(p1.values()) == pytest.approx(1.0, abs=1e-5)


# --- Akış -------------------------------------------------------------------------
def test_normal_calisma_her_seyi_yazar():
    fs = BellekFirestore()
    sonuc = calistir(fs, kaynak(T0), simdi_ms=T0 + SAAT_MS + 60_000, tahmin=sahte_tahmin)
    assert sonuc["sonuc"] == "tamam"
    assert fs.oku("candles/2026-11-26")["mumlar"]["14"]["t"] == T0
    assert "SAHTE" in fs.oku("predictions/2026-11-26")["tahminler"]["14"]
    assert fs.oku(f"runs/{T0}")["durum"] == "tamam"
    assert fs.oku("bot/status")["last_candle_t"] == T0


def test_ayni_saat_ikinci_kez_islenmez():
    """Çift çalışma kilidi: AWS Lambda'yı aynı saatte iki kez tetiklese bile tek işlem."""
    fs = BellekFirestore()
    calistir(fs, kaynak(T0), simdi_ms=T0 + SAAT_MS + 60_000, tahmin=sahte_tahmin)
    ikinci = calistir(fs, kaynak(T0), simdi_ms=T0 + SAAT_MS + 120_000, tahmin=sahte_tahmin)
    assert ikinci == {"sonuc": "zaten_islendi", "t": T0}


def test_bot_kapaliysa_hicbir_sey_yapmaz():
    fs = BellekFirestore()
    fs.alan_guncelle("bot/status", {"enabled": False})
    assert calistir(fs, kaynak(T0), simdi_ms=T0 + SAAT_MS, tahmin=sahte_tahmin)["sonuc"] == "kapali"
    assert not any(y.startswith("runs/") for y in fs.belgeler)


def test_kagit_uzerinde_al_ve_4_saat_sonra_sat():
    """Kuralın canlı akışta da aynı çalıştığı: AL -> 3 saat TUT -> 4. saatte SAT + trades kaydı."""
    fs = BellekFirestore()
    calistir(fs, kaynak(T0), T0 + SAAT_MS, tahmin=sabit_tahmin(0.1, 0.8))      # AL
    assert fs.oku("paper_state/SAHTE")["konum"] == "POZISYON"
    for i in range(1, 4):                                                      # TUT x3
        calistir(fs, kaynak(T0 + i * SAAT_MS), T0 + (i + 1) * SAAT_MS,
                 tahmin=sabit_tahmin(0.1, 0.2))
    assert fs.oku("paper_state/SAHTE")["sayac"] == 3
    t4 = T0 + 4 * SAAT_MS
    sonuc = calistir(fs, kaynak(t4), t4 + SAAT_MS, tahmin=sabit_tahmin(0.1, 0.2))  # SAT
    assert sonuc["eylemler"]["SAHTE"] == {"eylem": "SAT", "neden": "sure_doldu"}
    islem = fs.oku(f"trades/SAHTE-{t4}")
    assert islem["tutulan_saat"] == 4 and islem["demo"] is False
    assert fs.oku("paper_state/SAHTE")["konum"] == "NAKIT"


def test_hata_olursa_kayda_gecer():
    fs = BellekFirestore()

    def bozuk_model(model, mumlar):
        raise RuntimeError("model yüklenemedi")

    with pytest.raises(RuntimeError):
        calistir(fs, kaynak(T0), T0 + SAAT_MS, tahmin=bozuk_model)
    kayit = fs.oku(f"runs/{T0}")
    assert kayit["durum"] == "hata" and "model yüklenemedi" in kayit["hata"]


# --- 7 model (karar #28) ----------------------------------------------------------
def test_her_model_kendi_p_star_ile_karar_verir():
    fs = BellekFirestore()
    sonuc = calistir(fs, kaynak(T0), T0 + SAAT_MS, tahmin=sabit_tahmin(0.1, 0.6),
                     modeller=["X", "Y"], p_starlar={"X": 0.7, "Y": 0.5})
    assert sonuc["eylemler"]["X"]["eylem"] == "BEKLE"            # 0,6 > 0,7 değil
    assert sonuc["eylemler"]["Y"]["eylem"] == "AL"               # 0,6 > 0,5


def test_al_tut_modeli_hic_satmaz():
    fs = BellekFirestore()
    for i in range(8):                                          # 4 saat kuralı ona uygulanmaz
        t = T0 + i * SAAT_MS
        sonuc = calistir(fs, kaynak(t), t + SAAT_MS, tahmin=sabit_tahmin(0.9, 0.0),
                         modeller=["B0"], al_tut={"B0"})
        assert sonuc["eylemler"]["B0"]["eylem"] == ("AL" if i == 0 else "TUT")
    assert fs.oku("paper_state/B0")["konum"] == "POZISYON"


def test_bot_status_model_listesini_yazar():
    fs = BellekFirestore()
    calistir(fs, kaynak(T0), T0 + SAAT_MS, tahmin=sahte_tahmin, modeller=["A", "B"])
    st = fs.oku("bot/status")
    assert st["models"] == ["A", "B"] and st["model_version"] == "test" and "selected_model" not in st


def test_karsilastirma_tablosu_yuklenir_ve_api_okur():
    from live.bot.handler import karsilastirma_yukle
    fs = BellekFirestore()
    tablo = {"sutunlar": [{"anahtar": "model", "ad": "Model"}, {"anahtar": "mcc", "ad": "MCC"}],
             "satirlar": [{"model": "M1", "mcc": "+0,083"}], "not": "deneme"}
    assert karsilastirma_yukle(fs, tablo, 5)["satir"] == 1
    belge = fs.oku("comparison/backtest")
    assert belge["satirlar"][0]["mcc"] == "+0,083" and belge["not"] == "deneme"
    with pytest.raises(ValueError):
        karsilastirma_yukle(fs, {"sutunlar": [{"anahtar": "model", "ad": "M"}],
                                 "satirlar": [{"model": "x", "fazla": 1}]}, 5)
