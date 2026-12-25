"""live/bot/firestore_rest.py ve gizli.py testleri. Gerçek Firestore/AWS'ye BAĞLANMAZ."""

import pytest

from live.bot import gizli
from live.bot.firestore_rest import (BelgeZatenVar, FirestoreHatasi, FirestoreIstemci,
                                     alan_yolu, belgeden, belgeye)


# --- Tercüman -----------------------------------------------------------------
def test_tercuman_gidis_donus_ayni():
    veri = {"fiyat": 60874.3, "zaman": 1795701600000, "konum": "NAKIT", "acik": True,
            "bos": None, "liste": [1, 2.5, "a"], "ic": {"o": 1.0, "c": 2.0}}
    assert belgeden(belgeye(veri)) == veri


def test_tam_sayi_metin_olarak_gider():
    # Firestore REST, 64 bitlik tam sayıları JSON'da metin olarak ister
    assert belgeye({"t": 1795701600000})["fields"]["t"] == {"integerValue": "1795701600000"}


def test_bool_tam_sayi_sanilmaz():
    # Python'da True aynı zamanda int'tir; tercüman bunu karıştırmamalı
    assert belgeye({"x": True})["fields"]["x"] == {"booleanValue": True}


def test_alan_yolu_rakamla_baslayani_tirnaklar():
    assert alan_yolu("mumlar", "14") == "mumlar.`14`"
    assert alan_yolu("durum", "konum") == "durum.konum"


# --- İstemci (sahte HTTP ile) -------------------------------------------------
class SahteSunucu:
    """Gönderilen istekleri kaydeder, önceden belirlenen cevabı döndürür."""
    def __init__(self, cevaplar):
        self.cevaplar = list(cevaplar)
        self.istekler = []

    def __call__(self, yontem, url, govde):
        self.istekler.append((yontem, url, govde))
        return self.cevaplar.pop(0)


def test_olustur_dogru_istegi_gonderir():
    s = SahteSunucu([(200, {})])
    FirestoreIstemci("kripto-bitirme", s).olustur("runs", "1795701600000", {"durum": "basladi"})
    yontem, url, govde = s.istekler[0]
    assert yontem == "POST"
    assert url.endswith("/projects/kripto-bitirme/databases/(default)/documents/runs?documentId=1795701600000")
    assert govde == {"fields": {"durum": {"stringValue": "basladi"}}}


def test_olustur_varsa_kilit_hatasi():
    """Çift çalışma kilidinin temeli: aynı saat ikinci kez işlenemez."""
    s = SahteSunucu([(409, {"error": {"status": "ALREADY_EXISTS"}})])
    with pytest.raises(BelgeZatenVar):
        FirestoreIstemci("p", s).olustur("runs", "1795701600000", {})


def test_alan_guncelle_sadece_o_alani_degistirir():
    s = SahteSunucu([(200, {})])
    mum = {"o": 1.0, "h": 2.0, "l": 0.5, "c": 1.5, "v": 10.0}
    FirestoreIstemci("p", s).alan_guncelle("candles/2026-11-26", {alan_yolu("mumlar", "14"): mum})
    yontem, url, govde = s.istekler[0]
    assert yontem == "PATCH"
    assert "updateMask.fieldPaths=mumlar.%6014%60" in url       # yalnızca mumlar.`14`
    assert belgeden(govde) == {"mumlar": {"14": mum}}


def test_oku_yoksa_none():
    s = SahteSunucu([(404, {"error": {"status": "NOT_FOUND"}})])
    assert FirestoreIstemci("p", s).oku("bot/status") is None


def test_oku_belgeyi_cevirir():
    s = SahteSunucu([(200, belgeye({"enabled": True, "konum": "NAKIT"}))])
    assert FirestoreIstemci("p", s).oku("bot/status") == {"enabled": True, "konum": "NAKIT"}


def test_sunucu_hatasi_yakalanir():
    s = SahteSunucu([(403, {"error": {"status": "PERMISSION_DENIED"}})])
    with pytest.raises(FirestoreHatasi, match="403"):
        FirestoreIstemci("p", s).alan_guncelle("bot/status", {"x": 1})


# --- Kasa (SSM) -----------------------------------------------------------------
def test_kasa_bir_kez_sorulur():
    """Aynı anahtar ikinci kez istendiğinde SSM'e tekrar gidilmez (bellekten gelir)."""
    gizli.onbellegi_temizle()
    sayac = {"n": 0}

    class SahteSSM:
        def get_parameter(self, Name, WithDecryption):
            sayac["n"] += 1
            assert WithDecryption is True            # şifre çözülmeden okunmamalı
            return {"Parameter": {"Value": '{"project_id": "kripto-bitirme"}'}}

    ssm = SahteSSM()
    assert gizli.firebase_servis_hesabi(ssm)["project_id"] == "kripto-bitirme"
    gizli.firebase_servis_hesabi(ssm)
    assert sayac["n"] == 1
    gizli.onbellegi_temizle()
