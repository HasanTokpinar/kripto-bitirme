"""
live/bot/handler.py — Her saat çalışan bot (AWS Lambda giriş noktası)     [spec 7.2]
======================================================================================

Akış (her saat başı +1 dk):
  1. Bot açık mı?            bot/status.enabled == False ise dur
  2. Mumları çek             Bybit'ten son 1000 KAPANMIŞ mum
  3. Kilit                   runs/{t} oluştur; zaten varsa bu saat işlendi -> dur
  4. Mumu yaz                candles/{gün}.mumlar.{saat}
  5. Tahmin                  her model -> predictions/{gün}.tahminler.{saat}
  6. Kural (kâğıt üzerinde)  her model için shared/trading_rule.py; satışta trades'e yaz
  7. Bitir                   bot/status ve runs/{t} güncellenir; hata olursa runs/{t}="hata"

      + her model için performance/{model} (getiri, Sharpe, MDD) güncellenir
  6b. Bybit Demo           TÜM modellerin AL/SAT kararları Bybit Demo'ya piyasa emri olarak gider
                            (karar #28; yalnızca bot/status.demo_emir == True ise; varsayılan KAPALI).
                            Her modelin ayrı kaydı: demo_state/{model}. Bir modelin hatası diğerlerini
                            ve botu durdurmaz: runs/{t}.demo_hata.{model}'e yazılır.

MODELLER: model_package/ (research/paket.py üretir): B0 al-tut, B1 kural, M1/M2/M3/A1/A2 ONNX.
  Her model kendi p* eşiğiyle karar verir (manifest.json). B0 bir kez alır, hiç satmaz (araştırmadaki
  al-ve-tut ile aynı; 4 saat kuralı ona uygulanmaz).
  Test: Lambda'yı {"demo_test": true} olayıyla çalıştırmak 20 USDT'lik alım + satım yapar ve USDT bakiyesini yazar.

Kâğıt üzerinde dolum fiyatı: Karar t mumu kapanınca verilir; emir O(t+1)'den gerçekleşir.
  Bybit spot'ta ardışık mumlarda kapanış(t) = açılış(t+1) olduğu gözlendi (Günlük 26.11),
  bu yüzden O(t+1) yerine kapanış(t) kullanılır.

Tasarım: calistir() tüm bağımlılıkları DIŞARIDAN alır (Firestore, mum kaynağı, saat, model).
  lambda_handler() gerçeklerini verir, testler sahtelerini verir.
"""

from __future__ import annotations

import datetime as dt
import random
import time
from dataclasses import asdict

from live.bot.firestore_rest import BelgeZatenVar, alan_yolu
import math

from shared import performans
from shared.trading_rule import AL, NAKIT, POZISYON, SAT, TUT, P_STAR_VARSAYILAN, Durum, karar, uygula

SAHTE_MODELLER = ["SAHTE"]     # yalnızca testler (tahmin dışarıdan verildiğinde varsayılan)
SINIFLAR = ["DUSUS", "YATAY", "YUKSELIS"]
ISLEM_USDT = 1000.0        # her Demo alımında sabit tutar (Günlük #27)
TEST_USDT = 20.0           # {"demo_test": true} ile yapılan deneme işleminin tutarı


# ---------------------------------------------------------------------------
# Sahte model (yalnızca testler için)
# ---------------------------------------------------------------------------
def sahte_model(mumlar: list[dict]) -> dict:
    """Son mumun zamanını tohum alarak 3 olasılık üretir: aynı saat -> aynı tahmin."""
    rng = random.Random(mumlar[-1]["t"])
    ham = [rng.random() for _ in range(3)]
    toplam = sum(ham)
    p = [round(x / toplam, 6) for x in ham]
    return {"p_dusus": p[0], "p_yatay": p[1], "p_yukselis": p[2]}


_paket = None


def model_paketi():
    """Gerçek model paketi (soğuk başlatmada bir kez yüklenir)."""
    global _paket
    if _paket is None:
        from live.bot.modeller import Paket
        _paket = Paket()
    return _paket


def sahte_tahmin(model: str, mumlar: list[dict]) -> dict:
    p = sahte_model(mumlar)
    olasiliklar = [p["p_dusus"], p["p_yatay"], p["p_yukselis"]]
    p["sinif"] = SINIFLAR[olasiliklar.index(max(olasiliklar))]
    return p


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def gun_ve_saat(t_ms: int) -> tuple[str, str]:
    """1795701600000 -> ("2026-11-26", "14")   (UTC)"""
    z = dt.datetime.fromtimestamp(t_ms / 1000, tz=dt.timezone.utc)
    return z.strftime("%Y-%m-%d"), z.strftime("%H")


def durumu_oku(fs, model: str) -> Durum:
    kayit = fs.oku(f"paper_state/{model}")
    return Durum(**kayit) if kayit else Durum()


def performans_guncelle(fs, model: str, pozisyondaydi: bool, fiyat: float,
                        eylem: str, t: int) -> None:
    """performance/{model}: birikimli toplamlar + panelin okuyacağı özet (1 okuma + 1 yazma).
    pozisyondaydi: bu saat boyunca (t-1 -> t) pozisyon açık mıydı (kararDAN ÖNCEKİ durum)."""
    eski = fs.oku(f"performance/{model}") or {}
    b = eski.get("birikim") or performans.bos_birikim()
    if eski.get("son_t") == t:                       # aynı saat iki kez eklenmesin
        return
    r = performans.saatlik_getiri(pozisyondaydi, eski.get("son_fiyat"), fiyat, eylem)
    b = performans.ekle(b, r, satis_oldu=(eylem == SAT))
    fs.alan_guncelle(f"performance/{model}", {
        "birikim": b, "ozet": performans.ozet(b), "son_fiyat": fiyat, "son_t": t,
        "ilk_t": eski.get("ilk_t", t)})


def demo_islem(fs, demo, model: str, eylem: str, t: int, beklenen_fiyat: float) -> dict | None:
    """Seçilen modelin kararını Bybit Demo'da uygular. Dönüş: kısa özet (ya da None)."""
    durum = fs.oku(f"demo_state/{model}") or {"konum": NAKIT}
    if eylem == AL and durum["konum"] == NAKIT:
        link = f"kb-{model}-{t}-AL"
        s = demo.al(ISLEM_USDT, link)
        fs.alan_guncelle(f"demo_state/{model}", {
            "konum": POZISYON, "btc": s["net_btc"], "giris_t": t, "giris_fiyati": s["ort_fiyat"],
            "giris_usdt": s["usdt"], "beklenen_giris": beklenen_fiyat,
            "giris_kayma": s["ort_fiyat"] / beklenen_fiyat - 1, "alis_link": link})
        return {"islem": "AL", "fiyat": s["ort_fiyat"], "btc": s["net_btc"]}
    if eylem == SAT and durum["konum"] == POZISYON:
        link = f"kb-{model}-{t}-SAT"
        s = demo.sat(durum["btc"], link)
        net_usdt = s["usdt"] - s["komisyon"]                 # satış komisyonu USDT olarak kesilir
        fs.olustur("trades", f"{model}-demo-{t}", {
            "model": model, "demo": True, "giris_t": durum["giris_t"], "cikis_t": t,
            "giris_fiyati": durum["giris_fiyati"], "cikis_fiyati": s["ort_fiyat"],
            "beklenen_giris": durum["beklenen_giris"], "beklenen_cikis": beklenen_fiyat,
            "giris_kayma": durum["giris_kayma"], "cikis_kayma": s["ort_fiyat"] / beklenen_fiyat - 1,
            "giris_usdt": durum["giris_usdt"], "cikis_usdt_net": net_usdt,
            "getiri_log": math.log(net_usdt / durum["giris_usdt"]) if durum["giris_usdt"] else 0.0})
        fs.alan_guncelle(f"demo_state/{model}", {"konum": NAKIT, "btc": 0.0})
        return {"islem": "SAT", "fiyat": s["ort_fiyat"], "usdt": net_usdt}
    return None


def demo_testi(fs, demo, simdi_ms: int) -> dict:
    """Zinciri uçtan uca dener: 20 USDT'lik BTC al, hemen geri sat, sonucu kaydet."""
    alis = demo.al(TEST_USDT, f"kb-TEST-{simdi_ms}-AL")
    satis = demo.sat(alis["net_btc"], f"kb-TEST-{simdi_ms}-SAT")
    kayit = {"zaman_ms": simdi_ms, "alis": alis, "satis": satis,
             "tur_maliyeti": 1 - (satis["usdt"] - satis["komisyon"]) / alis["usdt"]}
    try:
        kayit["usdt_bakiye"] = demo.bakiye("USDT")         # 7 model x ISLEM_USDT yetiyor mu?
    except Exception as hata:
        kayit["usdt_bakiye_hata"] = str(hata)[:200]
    fs.olustur("demo_tests", str(simdi_ms), kayit)
    return {"sonuc": "demo_test_tamam", **kayit}


def karsilastirma_yukle(fs, tablo: dict, simdi_ms: int) -> dict:
    """Panelin Karşılaştırma sekmesindeki backtest tablosu -> comparison/backtest (spec 7.3).
    Lambda Test sekmesinden {"karsilastirma_yukle": {sutunlar, satirlar, not}} ile çağrılır."""
    sutunlar, satirlar = tablo.get("sutunlar"), tablo.get("satirlar")
    if not isinstance(sutunlar, list) or not isinstance(satirlar, list) or not sutunlar:
        raise ValueError("karsilastirma_yukle: 'sutunlar' ve 'satirlar' liste olmalı")
    anahtarlar = {s["anahtar"] for s in sutunlar}
    if any(set(r) - anahtarlar for r in satirlar):
        raise ValueError("karsilastirma_yukle: satırlarda sütunlarda olmayan anahtar var")
    fs.alan_guncelle("comparison/backtest", {"sutunlar": sutunlar, "satirlar": satirlar,
                                              "not": str(tablo.get("not", "")), "guncelleme_ms": simdi_ms})
    return {"sonuc": "karsilastirma_yuklendi", "satir": len(satirlar), "sutun": len(sutunlar)}


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def calistir(fs, mum_getir, simdi_ms: int, tahmin=None, modeller=None, p_starlar=None,
             al_tut=None, demo=None) -> dict:
    """tahmin None ise gerçek model paketi kullanılır (modeller, p*'ler, al-tut modelleri oradan).
    Testler tahmin'i (ve isterse modeller/p_starlar/al_tut'u) dışarıdan verir."""
    # 1) Bot açık mı?
    durum_bot = fs.oku("bot/status") or {}
    if durum_bot.get("enabled", True) is False:
        return {"sonuc": "kapali"}

    # 2) Mumlar
    if tahmin is None:
        paket = model_paketi()
        tahmin, surum = paket.tahmin, paket.surum
        modeller = modeller or paket.modeller
        p_starlar = paket.p_starlar if p_starlar is None else p_starlar
        al_tut = paket.al_tut if al_tut is None else al_tut
    else:
        surum = "test"
        modeller = modeller or SAHTE_MODELLER
    p_starlar = p_starlar or {}
    al_tut = al_tut or set()

    mumlar = mum_getir(1000, simdi_ms)
    if not mumlar:
        raise RuntimeError("Bybit'ten kapanmış mum gelmedi")
    son = mumlar[-1]
    t = son["t"]

    # 3) Kilit: aynı saat ikinci kez işlenmez
    try:
        fs.olustur("runs", str(t), {"durum": "basladi", "baslangic_ms": simdi_ms})
    except BelgeZatenVar:
        return {"sonuc": "zaten_islendi", "t": t}

    try:
        gun, saat = gun_ve_saat(t)

        # 4) Mum
        fs.alan_guncelle(f"candles/{gun}", {alan_yolu("mumlar", saat): son})

        # 5) Tahminler
        tahminler = {m: tahmin(m, mumlar) for m in modeller}
        fs.alan_guncelle(f"predictions/{gun}", {alan_yolu("tahminler", saat): tahminler})

        # 6) Kural (kâğıt üzerinde)
        eylemler = {}
        for m, p in tahminler.items():
            durum = durumu_oku(fs, m)
            if m in al_tut:                                  # al-tut: bir kez al, hiç satma
                eylem, neden = (AL, "al_tut") if durum.konum == NAKIT else (TUT, "al_tut")
            else:
                eylem, neden = karar(durum, p["p_dusus"], p["p_yukselis"],
                                     p_starlar.get(m, P_STAR_VARSAYILAN))
            yeni, islem = uygula(durum, eylem, son["c"], t)
            fs.alan_guncelle(f"paper_state/{m}", asdict(yeni))
            performans_guncelle(fs, m, durum.konum == POZISYON, son["c"], eylem, t)
            if islem:
                islem.update({"model": m, "neden": neden, "demo": False})
                fs.olustur("trades", f"{m}-{t}", islem)
            eylemler[m] = {"eylem": eylem, "neden": neden}

        # 6b) Bybit Demo (TÜM modeller, yalnızca demo_emir açıksa; karar #28)
        demo_ozet = {}
        if durum_bot.get("demo_emir") is True and demo is not None:
            istemci = None
            for m in modeller:
                eylem = eylemler[m]["eylem"]
                if m in al_tut and eylem == TUT:
                    # al-tut kâğıtta pozisyondaysa Demo'da da olmalı: Demo NAKİT ise burada alır
                    # (demo_islem POZİSYON'dayken AL'ı yok sayar -> ikinci kez alım olmaz)
                    eylem = AL
                if eylem not in (AL, SAT):
                    continue
                try:
                    istemci = istemci or demo()
                    ozet = demo_islem(fs, istemci, m, eylem, t, son["c"])
                    if ozet:
                        demo_ozet[m] = ozet
                except Exception as hata:                     # bir modelin hatası diğerlerini durdurmaz
                    demo_ozet[m] = {"hata": str(hata)[:300]}
                    fs.alan_guncelle(f"runs/{t}", {alan_yolu("demo_hata", m): str(hata)[:500]})

        # 7) Bitir
        fs.alan_guncelle("bot/status", {
            "enabled": durum_bot.get("enabled", True), "models": modeller,
            "model_version": surum, "last_run_ms": simdi_ms, "last_candle_t": t})
        bitis = {"durum": "tamam", "bitis_ms": simdi_ms, "eylemler": eylemler}
        if demo_ozet:
            bitis["demo"] = demo_ozet
        fs.alan_guncelle(f"runs/{t}", bitis)
        return {"sonuc": "tamam", "t": t, "eylemler": eylemler,
                **({"demo": demo_ozet} if demo_ozet else {})}

    except Exception as hata:
        fs.alan_guncelle(f"runs/{t}", {"durum": "hata", "hata": str(hata)[:500]})
        raise


# ---------------------------------------------------------------------------
# AWS Lambda giriş noktası
# ---------------------------------------------------------------------------
_fs = None
_demo = None


def _demo_istemcisi():
    """Bybit Demo istemcisi yalnızca gerektiğinde kurulur (anahtarlar SSM'den bir kez okunur)."""
    global _demo
    if _demo is None:
        from live.bot import gizli
        from live.bot.bybit_demo import BybitDemo
        _demo = BybitDemo(gizli.oku(gizli.BYBIT_ANAHTAR), gizli.oku(gizli.BYBIT_GIZLI))
    return _demo


def lambda_handler(event, context):
    global _fs
    from live.bot import gizli
    from live.bot.bybit_client import kapanmis_mumlari_al
    from live.bot.firestore_rest import FirestoreIstemci

    if _fs is None:                                    # sıcak başlatmada tekrar kurulmaz
        _fs = FirestoreIstemci.servis_hesabiyla(gizli.firebase_servis_hesabi())
    simdi = int(time.time() * 1000)
    if isinstance(event, dict) and event.get("demo_test") is True:
        sonuc = demo_testi(_fs, _demo_istemcisi(), simdi)          # elle deneme (Test sekmesi)
    elif isinstance(event, dict) and isinstance(event.get("karsilastirma_yukle"), dict):
        sonuc = karsilastirma_yukle(_fs, event["karsilastirma_yukle"], simdi)   # panel backtest tablosu
    else:
        sonuc = calistir(_fs, lambda limit, s: kapanmis_mumlari_al(limit, s),
                         simdi_ms=simdi, demo=_demo_istemcisi)
    print(sonuc)                                       # CloudWatch günlüğüne düşer
    return sonuc
