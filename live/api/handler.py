"""
live/api/handler.py — Panelin konuştuğu REST API (AWS Lambda + API Gateway HTTP API)   [spec 7.5]
================================================================================================

Panel Firestore'a doğrudan erişmez; isteğini API'ye gönderir, API Firestore'dan okuyup JSON döndürür.

Uç noktalar (tüm zamanlar UTC milisaniye):
  GET  /candles      herkes          from, to            -> [{t,o,h,l,c,v}]
  GET  /predictions  herkes          model, from, to     -> [{t,p_dusus,p_yatay,p_yukselis,sinif}]
  GET  /trades       herkes          model?, from?, to?  -> işlem listesi (kâğıt + Demo)
  GET  /performance  herkes          model               -> {getiri, sharpe, mdd, islem_sayisi, gun_sayisi}
  GET  /comparison   herkes          -                   -> backtest tablosu (comparison/backtest)
  POST /whatif       giriş yapan     {model, komisyon, kayma, p_star, from, to}
  GET  /bot/status   giriş yapan     -                   -> bot/status belgesi + {yonetici: bool}
  PUT  /bot/status   yönetici        {enabled?, demo_emir?}
  POST /bot/run      yönetici        -                   -> bot Lambda'sını bir kez tetikler

Giriş: API Gateway'deki JWT yetkilendirici Firebase jetonunu doğrular ve içindeki bilgileri
  (claims) olaya koyar. Bu kod yalnızca SONUCA bakar: claims yoksa giriş yok; claims.sub ==
  ADMIN_UID ise yönetici. (Yetkilendirici yanlış ayarlanırsa bile kod kendi kontrolünü yapar.)
  Bot durumunu giriş yapan herkes (danışman, jüri) GÖREBİLİR; değiştirmek ve botu tetiklemek
  yalnızca yöneticiye açık (Günlük #33).

Kota sigortası: aralık en fazla 92 gün (günlük belgeler: gün başına 1 okuma).
Tasarım: isle() tüm bağımlılıkları dışarıdan alır (Firestore, saat, bot tetikleyici) -> test edilebilir.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time

from shared import performans
from shared.trading_rule import Maliyet

GUN_MS = 86_400_000
SAAT_MS = 3_600_000
AZAMI_GUN = 92
VARSAYILAN_GUN = 7
_MODEL_ADI = re.compile(r"^[A-Za-z0-9_]{1,16}$")


class IstekHatasi(Exception):
    def __init__(self, kod: int, mesaj: str):
        super().__init__(mesaj)
        self.kod, self.mesaj = kod, mesaj


def yanit(kod: int, veri) -> dict:
    return {"statusCode": kod, "headers": {"content-type": "application/json"},
            "body": json.dumps(veri, ensure_ascii=False)}


# ---------------------------------------------------------------------------
# Parametre okuma
# ---------------------------------------------------------------------------
def _tam_sayi(deger, ad: str) -> int:
    try:
        return int(deger)
    except (TypeError, ValueError):
        raise IstekHatasi(400, f"'{ad}' tam sayı (UTC milisaniye) olmalı")


def aralik(p: dict, simdi_ms: int) -> tuple[int, int]:
    bit = _tam_sayi(p["to"], "to") if p.get("to") is not None else simdi_ms
    bas = _tam_sayi(p["from"], "from") if p.get("from") is not None else bit - VARSAYILAN_GUN * GUN_MS
    if bas > bit:
        raise IstekHatasi(400, "'from', 'to'dan büyük olamaz")
    if bit - bas > AZAMI_GUN * GUN_MS:
        raise IstekHatasi(400, f"aralık en fazla {AZAMI_GUN} gün olabilir")
    return bas, bit


def model_adi(p: dict, zorunlu: bool = True) -> str | None:
    m = p.get("model")
    if m is None and not zorunlu:
        return None
    if not isinstance(m, str) or not _MODEL_ADI.match(m):
        raise IstekHatasi(400, "'model' gerekli (ör. M3)")
    return m


def _sayi(p: dict, ad: str, varsayilan: float, alt: float, ust: float) -> float:
    d = p.get(ad, varsayilan)
    try:
        d = float(d)
    except (TypeError, ValueError):
        raise IstekHatasi(400, f"'{ad}' sayı olmalı")
    if not alt <= d <= ust:
        raise IstekHatasi(400, f"'{ad}' {alt} ile {ust} arasında olmalı")
    return d


def gunler(bas: int, bit: int) -> list[tuple[str, int]]:
    """Aralığın kapsadığı UTC günleri: [("2026-12-08", gün başı ms), ...]"""
    ilk = bas - bas % GUN_MS
    return [(dt.datetime.fromtimestamp(g / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d"), g)
            for g in range(ilk, bit + 1, GUN_MS)]


# ---------------------------------------------------------------------------
# Okuyucular
# ---------------------------------------------------------------------------
def mumlari_oku(fs, bas: int, bit: int) -> list[dict]:
    sonuc = []
    for gun, _ in gunler(bas, bit):
        belge = fs.oku(f"candles/{gun}") or {}
        sonuc += [m for m in (belge.get("mumlar") or {}).values() if bas <= m["t"] <= bit]
    return sorted(sonuc, key=lambda m: m["t"])


def tahminleri_oku(fs, model: str, bas: int, bit: int) -> list[dict]:
    sonuc = []
    for gun, gun_ms in gunler(bas, bit):
        belge = fs.oku(f"predictions/{gun}") or {}
        for saat, modeller in (belge.get("tahminler") or {}).items():
            t = gun_ms + int(saat) * SAAT_MS
            if bas <= t <= bit and model in modeller:
                sonuc.append({"t": t, **modeller[model]})
    return sorted(sonuc, key=lambda x: x["t"])


def islemleri_oku(fs, model: str | None, bas: int | None, bit: int | None) -> list[dict]:
    sonuc = []
    for kimlik, v in fs.listele("trades"):
        if model and v.get("model") != model:
            continue
        cikis = v.get("cikis_t")
        if (bas is not None and cikis < bas) or (bit is not None and cikis > bit):
            continue
        sonuc.append({"id": kimlik, "getiri": v.get("getiri_log"), **v})
    return sorted(sonuc, key=lambda x: x.get("cikis_t") or 0)


# ---------------------------------------------------------------------------
# Uç noktalar
# ---------------------------------------------------------------------------
def ya_olsaydi(fs, govde: dict, simdi_ms: int) -> dict:
    model = model_adi(govde)
    bas, bit = aralik(govde, simdi_ms)
    maliyet = Maliyet(komisyon=_sayi(govde, "komisyon", 0.001, 0.0, 0.01),
                      kayma=_sayi(govde, "kayma", 0.0005, 0.0, 0.01))
    p_star = _sayi(govde, "p_star", 0.5, 0.34, 0.99)
    mumlar = mumlari_oku(fs, bas, bit)
    tahmin = {x["t"]: x for x in tahminleri_oku(fs, model, bas, bit)}
    if len(mumlar) < 2:
        raise IstekHatasi(404, "bu aralıkta yeterli mum yok")
    acilis = [m["o"] for m in mumlar]
    p_dus = [tahmin.get(m["t"], {}).get("p_dusus", 0.0) for m in mumlar]
    p_yuk = [tahmin.get(m["t"], {}).get("p_yukselis", 0.0) for m in mumlar]
    s = performans.ya_olsaydi(acilis, p_dus, p_yuk, p_star, maliyet)
    zaman = [m["t"] for m in mumlar]
    islemler = [{**i, "giris_t": zaman[i["giris_t"]], "cikis_t": zaman[i["cikis_t"]],
                 "getiri": i["getiri_log"]} for i in s["islemler"]]
    return {**s["ozet"], "model": model, "p_star": p_star, "komisyon": maliyet.komisyon,
            "kayma": maliyet.kayma, "saat_sayisi": len(mumlar),
            "tahminli_saat": sum(1 for m in mumlar if m["t"] in tahmin), "islemler": islemler}


def _yonetici_mi(claims: dict | None) -> bool:
    uid = os.environ.get("ADMIN_UID")
    return bool(uid) and bool(claims) and claims.get("sub") == uid


def _rota(olay: dict) -> str:
    rk = olay.get("routeKey")
    if rk and rk != "$default":
        return rk
    http = olay.get("requestContext", {}).get("http", {})
    return f"{http.get('method', '')} {olay.get('rawPath', '')}"


def isle(fs, olay: dict, simdi_ms: int, bot_tetikle=None) -> dict:
    rota = _rota(olay)
    q = olay.get("queryStringParameters") or {}
    claims = (olay.get("requestContext", {}).get("authorizer") or {}).get("jwt", {}).get("claims")
    try:
        govde = json.loads(olay.get("body") or "{}") if rota.startswith(("POST", "PUT")) else {}
        if not isinstance(govde, dict):
            raise IstekHatasi(400, "gövde bir JSON nesnesi olmalı")
    except json.JSONDecodeError:
        return yanit(400, {"hata": "gövde geçerli JSON değil"})

    try:
        if rota == "GET /candles":
            return yanit(200, mumlari_oku(fs, *aralik(q, simdi_ms)))
        if rota == "GET /predictions":
            return yanit(200, tahminleri_oku(fs, model_adi(q), *aralik(q, simdi_ms)))
        if rota == "GET /trades":
            bas = _tam_sayi(q["from"], "from") if q.get("from") else None
            bit = _tam_sayi(q["to"], "to") if q.get("to") else None
            return yanit(200, islemleri_oku(fs, model_adi(q, zorunlu=False), bas, bit))
        if rota == "GET /performance":
            m = model_adi(q)
            belge = fs.oku(f"performance/{m}")
            if not belge:
                raise IstekHatasi(404, f"{m} için canlı performans kaydı yok")
            return yanit(200, {**belge["ozet"], "model": m, "ilk_t": belge.get("ilk_t"),
                               "son_t": belge.get("son_t")})
        if rota == "GET /comparison":
            belge = fs.oku("comparison/backtest")
            if not belge:
                raise IstekHatasi(404, "karşılaştırma tablosu henüz yüklenmedi")
            return yanit(200, belge)
        if rota == "POST /whatif":
            if not claims:
                raise IstekHatasi(401, "giriş gerekli")
            return yanit(200, ya_olsaydi(fs, govde, simdi_ms))
        if rota in ("GET /bot/status", "PUT /bot/status", "POST /bot/run"):
            if not claims:
                raise IstekHatasi(401, "giriş gerekli")
            yonetici = _yonetici_mi(claims)
            if rota == "GET /bot/status":                     # salt okunur: giriş yapan herkes
                return yanit(200, {**(fs.oku("bot/status") or {}), "yonetici": yonetici})
            if not yonetici:
                raise IstekHatasi(403, "yalnızca yönetici")
            if rota == "PUT /bot/status":
                degis = {k: govde[k] for k in ("enabled", "demo_emir") if k in govde}
                if not degis or not all(isinstance(v, bool) for v in degis.values()):
                    raise IstekHatasi(400, "gövde: {\"enabled\": true/false} ve/veya {\"demo_emir\": true/false}")
                fs.alan_guncelle("bot/status", degis)
                return yanit(200, {**(fs.oku("bot/status") or {}), "yonetici": True})
            bot_tetikle()
            return yanit(202, {"sonuc": "bot tetiklendi (sonuç runs/ koleksiyonunda)"})
        raise IstekHatasi(404, f"bilinmeyen uç nokta: {rota}")
    except IstekHatasi as h:
        return yanit(h.kod, {"hata": h.mesaj})
    except Exception as h:                                    # ayrıntı yalnızca CloudWatch'a
        print("API HATASI:", rota, repr(h))
        return yanit(500, {"hata": "sunucu hatası"})


# ---------------------------------------------------------------------------
# AWS Lambda giriş noktası
# ---------------------------------------------------------------------------
_fs = None


def _bot_tetikle():
    import boto3                                              # Lambda ortamında hazır
    boto3.client("lambda").invoke(FunctionName=os.environ.get("BOT_FUNCTION", "kripto-bot"),
                                  InvocationType="Event", Payload=b"{}")


def lambda_handler(event, context):
    global _fs
    if _fs is None:
        from live.bot import gizli
        from live.bot.firestore_rest import FirestoreIstemci
        _fs = FirestoreIstemci.servis_hesabiyla(gizli.firebase_servis_hesabi())
    return isle(_fs, event, int(time.time() * 1000), _bot_tetikle)
