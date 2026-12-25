"""live/bot/bybit_demo.py ve handler'ın Demo kısmı testleri. Gerçek Bybit'e BAĞLANILMAZ:
SahteDemo, Bybit Demo'yu taklit eder (imzayı doğrular, cüzdanı ve emir geçmişini tutar)."""

import hashlib
import hmac
import json
import math
import urllib.parse

import pytest

from live.bot import handler
from live.bot.bybit_demo import BybitDemo, DemoHatasi, asagi_yuvarla, imza
from shared.candles import SAAT_MS
from tests.test_bot_handler import BellekFirestore, kaynak

ANAHTAR, GIZLI = "test-anahtar", "test-gizli"
FIYAT = 60_000.0
KOMISYON = 0.001


class SahteDemo:
    def __init__(self, btc=0.5, usdt=100_000.0, reddet=False, gecmis_gecikmesi=0):
        self.cuzdan = {"BTC": btc, "USDT": usdt}
        self.emirler, self.istekler, self.reddet = {}, [], reddet
        self.gecmis_gecikmesi, self.gecmis_sorgu = gecmis_gecikmesi, 0   # geçmiş listesi kaç sorgu geç görünsün

    def __call__(self, yontem, url, basliklar, govde):
        self.istekler.append((yontem, url, basliklar, govde))
        u = urllib.parse.urlparse(url)
        if u.path == "/v5/market/instruments-info":
            return {"retCode": 0, "result": {"list": [{"lotSizeFilter": {"basePrecision": "0.000001"}}]}}
        # imza kontrolü: Bybit'in yapacağı gibi
        yuk = u.query if yontem == "GET" else govde
        beklenen = hmac.new(GIZLI.encode(), (basliklar["X-BAPI-TIMESTAMP"] + ANAHTAR +
                                             basliklar["X-BAPI-RECV-WINDOW"] + yuk).encode(),
                            hashlib.sha256).hexdigest()
        if basliklar["X-BAPI-SIGN"] != beklenen or basliklar["X-BAPI-API-KEY"] != ANAHTAR:
            return {"retCode": 10004, "retMsg": "imza hatalı"}
        q = dict(urllib.parse.parse_qsl(u.query))
        if u.path == "/v5/account/wallet-balance":
            return {"retCode": 0, "result": {"list": [{"coin": [
                {"coin": q["coin"], "walletBalance": str(self.cuzdan[q["coin"]])}]}]}}
        if u.path == "/v5/order/create":
            g = json.loads(govde)
            if self.reddet:
                return {"retCode": 170131, "retMsg": "Insufficient balance"}
            if g["orderLinkId"] in self.emirler:
                return {"retCode": 170141, "retMsg": "Duplicate clientOrderId"}
            if g["side"] == "Buy":
                assert g["marketUnit"] == "quoteCoin"
                usdt = float(g["qty"]); btc = usdt / FIYAT; fee = btc * KOMISYON
                self.cuzdan["USDT"] -= usdt; self.cuzdan["BTC"] += btc - fee
            else:
                assert g["marketUnit"] == "baseCoin"
                btc = float(g["qty"]); usdt = btc * FIYAT; fee = usdt * KOMISYON
                self.cuzdan["BTC"] -= btc; self.cuzdan["USDT"] += usdt - fee
            self.emirler[g["orderLinkId"]] = {"orderId": f"id-{len(self.emirler)}", "orderStatus": "Filled",
                                              "avgPrice": str(FIYAT), "cumExecQty": str(btc),
                                              "cumExecValue": str(usdt), "cumExecFee": str(fee)}
            return {"retCode": 0, "result": {"orderId": "x", "orderLinkId": g["orderLinkId"]}}
        if u.path == "/v5/order/history":
            self.gecmis_sorgu += 1
            e = self.emirler.get(q["orderLinkId"]) if self.gecmis_sorgu > self.gecmis_gecikmesi else None
            return {"retCode": 0, "result": {"list": [e] if e else []}}
        if u.path == "/v5/order/realtime" and getattr(self, "anlik", True):
            e = self.emirler.get(q["orderLinkId"])
            return {"retCode": 0, "result": {"list": [e] if e else []}}
        return {"retCode": 404, "retMsg": u.path}


def istemci(sahte):
    return BybitDemo(ANAHTAR, GIZLI, istek=sahte, saat=lambda: 1_700_000_000_000, uyku=lambda s: None)


def test_imza_bybit_kuralina_uygun():
    beklenen = hmac.new(b"s", b"1658384314791k5000category=spot", hashlib.sha256).hexdigest()
    assert imza("s", "1658384314791", "k", "5000", "category=spot") == beklenen


def test_asagi_yuvarlar_fazla_satmaz():
    assert asagi_yuvarla(0.0123456789, "0.000001") == "0.012345"
    assert asagi_yuvarla(1000, "0.01") == "1000"


def test_al_ve_sat_dogru_birimlerle():
    s = SahteDemo(btc=0.5)
    d = istemci(s)
    a = d.al(1000, "kb-T-1-AL")
    assert abs(a["net_btc"] - 1000 / FIYAT * (1 - KOMISYON)) < 1e-12     # önceden duran 0,5 BTC'ye dokunmaz
    assert a["ort_fiyat"] == FIYAT
    govde = json.loads(s.istekler[1][3])                                   # [0] bakiye, [1] emir
    assert govde["side"] == "Buy" and govde["qty"] == "1000" and govde["category"] == "spot"
    sat = d.sat(a["net_btc"], "kb-T-1-SAT")
    assert sat["btc"] == float(asagi_yuvarla(a["net_btc"], "0.000001"))
    assert s.cuzdan["BTC"] >= 0.5                                          # eski BTC yerinde


def test_ayni_kimlikle_ikinci_emir_reddedilir():
    d = istemci(SahteDemo())
    d.al(100, "kb-T-2-AL")
    with pytest.raises(DemoHatasi):
        d.al(100, "kb-T-2-AL")


def test_yanlis_anahtar_hata_verir():
    d = BybitDemo(ANAHTAR, "yanlis-gizli", istek=SahteDemo(), saat=lambda: 1, uyku=lambda s: None)
    with pytest.raises(DemoHatasi):
        d.bakiye("USDT")


# ---------------------------------------------------------------- handler entegrasyonu
T0 = 1796652000000


def _calistir(fs, t, demo, p, modeller=None):
    return handler.calistir(fs, kaynak(t), simdi_ms=t + SAAT_MS + 60_000, modeller=modeller,
                            tahmin=lambda m, mumlar: {**p, "sinif": "x"}, demo=demo)


AL_P = {"p_dusus": 0.1, "p_yatay": 0.1, "p_yukselis": 0.8}
SAT_P = {"p_dusus": 0.8, "p_yatay": 0.1, "p_yukselis": 0.1}


def test_demo_varsayilan_kapali():
    fs, s = BellekFirestore(), SahteDemo()
    sonuc = _calistir(fs, T0, lambda: istemci(s), AL_P)
    assert sonuc["eylemler"]["SAHTE"]["eylem"] == "AL"
    assert s.istekler == [] and "demo" not in sonuc                       # hiç emir gitmedi


def test_demo_acikken_al_sonra_sat_islem_kaydi():
    fs, s = BellekFirestore(), SahteDemo()
    fs.alan_guncelle("bot/status", {"enabled": True, "demo_emir": True})
    d = istemci(s)
    r1 = _calistir(fs, T0, lambda: d, AL_P)
    assert r1["demo"]["SAHTE"]["islem"] == "AL"
    assert fs.oku("demo_state/SAHTE")["konum"] == "POZISYON"
    r2 = _calistir(fs, T0 + SAAT_MS, lambda: d, SAT_P)
    assert r2["demo"]["SAHTE"]["islem"] == "SAT"
    islem = fs.oku(f"trades/SAHTE-demo-{T0 + SAAT_MS}")
    assert islem["demo"] is True and islem["giris_fiyati"] == FIYAT
    beklenen = math.log((1 - KOMISYON) ** 2)                              # fiyat sabit: yalnızca komisyon
    assert abs(islem["getiri_log"] - beklenen) < 1e-3
    assert fs.oku("demo_state/SAHTE")["konum"] == "NAKIT"


def test_demo_hatasi_botu_durdurmaz():
    fs = BellekFirestore()
    fs.alan_guncelle("bot/status", {"enabled": True, "demo_emir": True})
    sonuc = _calistir(fs, T0, lambda: istemci(SahteDemo(reddet=True)), AL_P)
    assert sonuc["sonuc"] == "tamam" and "hata" in sonuc["demo"]["SAHTE"]
    assert "SAHTE" in fs.oku(f"runs/{T0}")["demo_hata"]
    assert fs.oku("paper_state/SAHTE")["konum"] == "POZISYON"           # kâğıt üzerindeki akış sürdü


def test_demo_testi_al_sat_kaydeder():
    fs, s = BellekFirestore(), SahteDemo()
    sonuc = handler.demo_testi(fs, istemci(s), 123)
    assert sonuc["sonuc"] == "demo_test_tamam"
    assert 0.001 < fs.oku("demo_tests/123")["tur_maliyeti"] < 0.003      # ~%0,2 (iki komisyon)
    assert "usdt_bakiye" in fs.oku("demo_tests/123") or "usdt_bakiye_hata" in fs.oku("demo_tests/123")


def test_demo_tum_modeller_ayri_kayitla():
    fs, s = BellekFirestore(), SahteDemo()
    fs.alan_guncelle("bot/status", {"enabled": True, "demo_emir": True})
    d = istemci(s)
    r = _calistir(fs, T0, lambda: d, AL_P, modeller=["M1", "M2", "A1"])
    assert set(r["demo"]) == {"M1", "M2", "A1"}
    for m in ("M1", "M2", "A1"):
        assert fs.oku(f"demo_state/{m}")["konum"] == "POZISYON"


def test_gecmis_gecikse_de_anlik_listeden_dolum_gorulur():
    s = SahteDemo(gecmis_gecikmesi=100)                 # geçmiş listesi hiç yetişmiyor
    sonuc = istemci(s).al(20.0, "kb-X-1-AL")
    assert sonuc["durum"] == "Filled" and sonuc["net_btc"] > 0


def test_anlik_liste_yoksa_gecmise_bakar_ve_bekler():
    s = SahteDemo(gecmis_gecikmesi=6)                   # geçmiş ancak 7. sorguda görünür
    s.anlik = False
    assert istemci(s).al(20.0, "kb-X-2-AL")["durum"] == "Filled"


def test_hic_dolmazsa_son_durumu_soyler():
    s = SahteDemo(gecmis_gecikmesi=10_000)
    s.anlik = False
    with pytest.raises(DemoHatasi, match="son durum"):
        istemci(s).al(20.0, "kb-X-3-AL")


def test_al_tut_kagitta_pozisyondaysa_demoda_da_alir_ve_bir_kez_alir():
    fs, s = BellekFirestore(), SahteDemo()
    fs.alan_guncelle("paper_state/B0", {"konum": "POZISYON", "sayac": 5, "giris_fiyati": 1.0, "giris_t": 0})
    fs.alan_guncelle("bot/status", {"enabled": True, "demo_emir": True})
    d = istemci(s)
    for i in range(3):
        t = T0 + i * SAAT_MS
        handler.calistir(fs, kaynak(t), simdi_ms=t + SAAT_MS + 60_000, modeller=["B0"], al_tut={"B0"},
                         tahmin=lambda m, mumlar: {**SAT_P, "sinif": "x"}, demo=lambda: d)
    assert fs.oku("demo_state/B0")["konum"] == "POZISYON"
    alimlar = [g for (y, u, b, g) in s.istekler if "order/create" in u and '"Buy"' in (g or "")]
    assert len(alimlar) == 1 and fs.oku("paper_state/B0")["konum"] == "POZISYON"
