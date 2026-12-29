"""live/api/handler.py ve shared/performans.py testleri (sahte Firestore, gerçek ağ yok)."""

import json
import math

import numpy as np
import pytest

from live.api import handler as api
from live.bot.handler import calistir
from research.metrics import azami_dusus, sharpe
from shared import performans
from shared.trading_rule import Maliyet
from tests.test_bot_handler import BellekFirestore

SAAT = 3_600_000
G0 = 1_796_688_000_000            # 2026-12-08 00:00 UTC


def olay(rota, q=None, govde=None, uid=None):
    o = {"routeKey": rota, "queryStringParameters": q, "requestContext": {}}
    if govde is not None:
        o["body"] = json.dumps(govde)
    if uid:
        o["requestContext"]["authorizer"] = {"jwt": {"claims": {"sub": uid}}}
    return o


def cevap(r):
    return r["statusCode"], json.loads(r["body"])


def doldur(fs, n=30, model="M3", p_yuk=None):
    """n saatlik mum + tahmin yazar (bot gibi günlük belgelere)."""
    for i in range(n):
        t = G0 + i * SAAT
        gun, saat = "2026-12-08" if i < 24 else "2026-12-09", f"{i % 24:02d}"
        fiyat = 50_000 + 100 * i
        fs.alan_guncelle(f"candles/{gun}", {f"mumlar.`{saat}`": {"t": t, "o": fiyat, "h": fiyat,
                                                                 "l": fiyat, "c": fiyat + 100, "v": 1.0}})
        py = p_yuk[i] if p_yuk else (0.9 if i % 6 == 0 else 0.1)
        fs.alan_guncelle(f"predictions/{gun}", {f"tahminler.`{saat}`": {model: {
            "p_dusus": 0.05, "p_yatay": 1 - py - 0.05, "p_yukselis": py, "sinif": "x"}}})


# ---------------------------------------------------------------- performans
def test_birikim_research_metrikleriyle_ayni():
    r = list(np.random.default_rng(0).normal(0, 0.01, 500))
    b = performans.bos_birikim()
    for x in r:
        b = performans.ekle(b, x)
    o = performans.ozet(b)
    assert abs(o["sharpe"] - sharpe(r)) < 1e-9
    assert abs(o["mdd"] - azami_dusus(r)) < 1e-12
    assert abs(o["getiri_log"] - sum(r)) < 1e-12


def test_ya_olsaydi_maliyetsiz_tek_islem():
    acilis = [100.0, 100.0, 110.0, 121.0, 121.0, 121.0, 121.0]
    p_yuk = [0.9, 0, 0, 0, 0, 0, 0]          # 0. saatte AL -> 1'de dolar; 4 saat sonra SAT
    s = performans.ya_olsaydi(acilis, [0.0] * 7, p_yuk, 0.5, Maliyet(0.0, 0.0))
    assert len(s["islemler"]) == 1
    assert abs(s["ozet"]["getiri_log"] - math.log(121 / 100)) < 1e-12
    assert abs(s["islemler"][0]["getiri_log"] - math.log(121 / 100)) < 1e-12


# ---------------------------------------------------------------- uç noktalar
def test_candles_ve_aralik():
    fs = BellekFirestore(); doldur(fs)
    k, v = cevap(api.isle(fs, olay("GET /candles", {"from": str(G0 + 20 * SAAT),
                                                     "to": str(G0 + 25 * SAAT)}), G0))
    assert k == 200 and [m["t"] for m in v] == [G0 + i * SAAT for i in range(20, 26)]


def test_aralik_siniri_ve_hatali_parametre():
    fs = BellekFirestore()
    assert api.isle(fs, olay("GET /candles", {"from": "0", "to": str(100 * 86_400_000)}), G0)["statusCode"] == 400
    assert api.isle(fs, olay("GET /candles", {"from": "abc"}), G0)["statusCode"] == 400
    assert api.isle(fs, olay("GET /predictions", {}), G0)["statusCode"] == 400      # model yok
    assert api.isle(fs, olay("GET /yok"), G0)["statusCode"] == 404


def test_predictions_modele_gore():
    fs = BellekFirestore(); doldur(fs)
    k, v = cevap(api.isle(fs, olay("GET /predictions", {"model": "M3", "from": str(G0),
                                                         "to": str(G0 + 29 * SAAT)}), G0))
    assert k == 200 and len(v) == 30 and v[0]["t"] == G0 and "p_yukselis" in v[0]
    k, v = cevap(api.isle(fs, olay("GET /predictions", {"model": "M1", "from": str(G0)}), G0 + SAAT))
    assert v == []


def test_whatif_giris_ister_ve_hesaplar():
    fs = BellekFirestore(); doldur(fs)
    g = {"model": "M3", "from": G0, "to": G0 + 29 * SAAT, "komisyon": 0.0, "kayma": 0.0, "p_star": 0.5}
    assert api.isle(fs, olay("POST /whatif", govde=g), G0)["statusCode"] == 401
    k, v = cevap(api.isle(fs, olay("POST /whatif", govde=g, uid="biri"), G0))
    assert k == 200 and v["islem_sayisi"] == len(v["islemler"]) > 0
    assert v["getiri_log"] > 0                                 # fiyat sürekli artıyor, maliyet 0
    k2, v2 = cevap(api.isle(fs, olay("POST /whatif", govde={**g, "komisyon": 0.005}, uid="biri"), G0))
    assert v2["getiri_log"] < v["getiri_log"]                  # komisyon artınca getiri düşer
    assert api.isle(fs, olay("POST /whatif", govde={**g, "p_star": 2}, uid="b"), G0)["statusCode"] == 400


def test_yonetici_kontrolu(monkeypatch):
    fs = BellekFirestore(); fs.alan_guncelle("bot/status", {"enabled": True})
    monkeypatch.setenv("ADMIN_UID", "hasan")
    tetik = []
    assert api.isle(fs, olay("GET /bot/status"), G0)["statusCode"] == 401
    k, v = cevap(api.isle(fs, olay("GET /bot/status", uid="baskasi"), G0))   # salt okunur (#33)
    assert k == 200 and v["enabled"] is True and v["yonetici"] is False
    assert api.isle(fs, olay("PUT /bot/status", govde={"enabled": False}, uid="baskasi"), G0)["statusCode"] == 403
    assert api.isle(fs, olay("POST /bot/run", uid="baskasi"), G0, lambda: tetik.append(9))["statusCode"] == 403
    assert fs.oku("bot/status")["enabled"] is True and tetik == []
    assert cevap(api.isle(fs, olay("GET /bot/status", uid="hasan"), G0))[1]["yonetici"] is True
    k, v = cevap(api.isle(fs, olay("PUT /bot/status", govde={"enabled": False}, uid="hasan"), G0))
    assert k == 200 and v["enabled"] is False
    assert api.isle(fs, olay("PUT /bot/status", govde={"enabled": "evet"}, uid="hasan"), G0)["statusCode"] == 400
    assert api.isle(fs, olay("POST /bot/run", uid="hasan"), G0, lambda: tetik.append(1))["statusCode"] == 202
    assert tetik == [1]


def test_admin_uid_tanimsizsa_kimse_yonetici_degil(monkeypatch):
    monkeypatch.delenv("ADMIN_UID", raising=False)
    assert api.isle(BellekFirestore(), olay("PUT /bot/status", govde={"enabled": False}, uid="x"), G0)["statusCode"] == 403
    assert cevap(api.isle(BellekFirestore(), olay("GET /bot/status", uid="x"), G0))[1]["yonetici"] is False


def test_bot_performans_yazar_ve_api_okur():
    fs = BellekFirestore()
    p = iter([0.9, 0.1, 0.1, 0.1, 0.1, 0.1])
    for i in range(6):
        t = G0 + i * SAAT
        mum = [{"t": t, "o": 50_000 + i * 100, "h": 0, "l": 0, "c": 50_100 + i * 100, "v": 1.0}]
        py = next(p)
        calistir(fs, lambda limit, s, mum=mum: mum, simdi_ms=t + SAAT + 60_000,
                 tahmin=lambda m, x, py=py: {"p_dusus": 0.05, "p_yatay": 0.95 - py, "p_yukselis": py, "sinif": "x"})
    k, v = cevap(api.isle(fs, olay("GET /performance", {"model": "SAHTE"}), G0))
    assert k == 200 and v["islem_sayisi"] == 1 and v["getiri_log"] > 0
    k, v = cevap(api.isle(fs, olay("GET /trades", {"model": "SAHTE"}), G0))
    assert k == 200 and len(v) == 1 and v[0]["getiri"] == pytest.approx(v[0]["getiri_log"])
    beklenen = sum(math.log((50_100 + i * 100) / (50_000 + i * 100)) for i in range(1, 5))
    beklenen += math.log(Maliyet().satis_carpani) - math.log(Maliyet().alis_carpani)
    assert abs(v[0]["getiri"] - beklenen) < 1e-9
