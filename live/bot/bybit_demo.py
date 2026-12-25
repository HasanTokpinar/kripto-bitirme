"""
live/bot/bybit_demo.py — Bybit Demo hesabına imzalı istekler: piyasa emri, bakiye, emir sonucu  [spec 7.2]
=====================================================================================================

Bybit Demo (sanal para) ayrı bir ortamdır: adres https://api-demo.bybit.com, anahtarlar Demo'da üretilir.

İmzalama (Bybit V5, HMAC-SHA256):
    imzalanacak metin = zaman_damgası + api_key + recv_window + (GET: sorgu metni | POST: JSON gövdesi)
    X-BAPI-SIGN       = HMAC_SHA256(api_secret, imzalanacak metin) -> onaltılık (hex)
  Önemli: POST'ta imzalanan JSON metni ile gönderilen gövde BİREBİR aynı olmalı.

Emirler (yalnızca spot BTCUSDT, piyasa emri):
  - Alış : qty = USDT tutarı  (marketUnit = quoteCoin)  -> "1000 USDT'lik BTC al"
  - Satış: qty = BTC miktarı  (marketUnit = baseCoin)   -> alışta GERÇEKTEN eline geçen BTC
  - orderLinkId: bizim emir kimliğimiz (ör. "kb-M1-1796652000000-AL"). Aynı kimlikle ikinci emir
    reddedilir -> aynı mum için iki emir verilemez.
  Bybit emri eşzamansız işler: cevap "kabul edildi" demektir; gerçekleşen fiyat (avgPrice) emir
  geçmişinden (/v5/order/history) okunur.

Alınan BTC miktarı: alıştan önce ve sonra cüzdan bakiyesi okunur, fark = net alınan BTC (komisyon
düşülmüş). Böylece hesapta önceden duran BTC'ye asla dokunulmaz.
"""

from __future__ import annotations

import decimal
import hashlib
import hmac
import json
import time
import urllib.error
import urllib.parse
import urllib.request

DEMO_URL = "https://api-demo.bybit.com"
SEMBOL = "BTCUSDT"
RECV_WINDOW = "10000"
KULLANICI_AJANI = "kripto-bitirme/0.2"


class DemoHatasi(Exception):
    """Bybit Demo isteği başarısız oldu (retCode != 0, ağ hatası, emir dolmadı...)."""


def imza(api_secret: str, zaman_ms: str, api_key: str, recv_window: str, yuk: str) -> str:
    metin = f"{zaman_ms}{api_key}{recv_window}{yuk}"
    return hmac.new(api_secret.encode(), metin.encode(), hashlib.sha256).hexdigest()


def _varsayilan_istek(yontem: str, url: str, basliklar: dict, govde: str | None,
                      zaman_asimi: float = 10.0) -> dict:
    veri = govde.encode() if govde is not None else None
    istek = urllib.request.Request(url, data=veri, method=yontem,
                                   headers={**basliklar, "User-Agent": KULLANICI_AJANI})
    try:
        with urllib.request.urlopen(istek, timeout=zaman_asimi) as cevap:
            return json.loads(cevap.read().decode())
    except urllib.error.HTTPError as hata:
        raise DemoHatasi(f"HTTP {hata.code}: {hata.read()[:200]!r}") from hata


def asagi_yuvarla(miktar: str | float, adim: str) -> str:
    """0.0123456789, '0.000001' -> '0.012345' (hassasiyete göre AŞAĞI yuvarla, fazla satma)."""
    d = decimal.Decimal(str(miktar)).quantize(decimal.Decimal(adim), rounding=decimal.ROUND_DOWN)
    return format(d.normalize(), "f") if d != 0 else "0"


class BybitDemo:
    def __init__(self, api_key: str, api_secret: str, istek=_varsayilan_istek,
                 saat=lambda: int(time.time() * 1000), uyku=time.sleep, taban: str = DEMO_URL):
        self.api_key, self.api_secret = api_key, api_secret
        self.istek, self.saat, self.uyku, self.taban = istek, saat, uyku, taban

    # ---------------------------------------------------------------- düşük seviye
    def _imzali(self, yontem: str, yol: str, parametreler: dict) -> dict:
        zaman = str(self.saat())
        if yontem == "GET":
            sorgu = urllib.parse.urlencode(parametreler)
            yuk, url, govde = sorgu, f"{self.taban}{yol}?{sorgu}", None
        else:
            govde = json.dumps(parametreler, separators=(",", ":"))
            yuk, url = govde, f"{self.taban}{yol}"
        basliklar = {"X-BAPI-API-KEY": self.api_key, "X-BAPI-TIMESTAMP": zaman,
                     "X-BAPI-RECV-WINDOW": RECV_WINDOW, "Content-Type": "application/json",
                     "X-BAPI-SIGN": imza(self.api_secret, zaman, self.api_key, RECV_WINDOW, yuk)}
        cevap = self.istek(yontem, url, basliklar, govde)
        if cevap.get("retCode") != 0:
            raise DemoHatasi(f"{yol}: retCode {cevap.get('retCode')} {cevap.get('retMsg')}")
        return cevap["result"]

    # ---------------------------------------------------------------- okuma
    def bakiye(self, coin: str) -> float:
        sonuc = self._imzali("GET", "/v5/account/wallet-balance",
                             {"accountType": "UNIFIED", "coin": coin})
        for hesap in sonuc.get("list", []):
            for c in hesap.get("coin", []):
                if c.get("coin") == coin:
                    return float(c.get("walletBalance") or 0)
        return 0.0

    def miktar_adimi(self) -> str:
        """BTC miktar hassasiyeti (ör. '0.000001'); herkese açık uç nokta, imza gerekmez."""
        url = f"{self.taban}/v5/market/instruments-info?category=spot&symbol={SEMBOL}"
        cevap = self.istek("GET", url, {}, None)
        return cevap["result"]["list"][0]["lotSizeFilter"]["basePrecision"]

    def emir_sonucu(self, link_id: str, deneme: int = 10, bekleme_sn: float = 0.5,
                    en_uzun_bekleme: float = 3.0) -> dict:
        """Emir dolana kadar sorgular (toplam ~22 sn). Önce anlık emirler (/v5/order/realtime;
        yeni emirler anında görünür), sonra emir geçmişi (/v5/order/history; birkaç saniye
        gecikebilir — 23.12'deki demo_test hatasının nedeni, Günlük)."""
        son_durum = "görünmedi"
        for i in range(deneme):
            for yol in ("/v5/order/realtime", "/v5/order/history"):
                try:
                    liste = self._imzali("GET", yol, {"category": "spot",
                                                      "orderLinkId": link_id}).get("list", [])
                except DemoHatasi:
                    continue
                if not liste:
                    continue
                e = liste[0]
                son_durum = e.get("orderStatus") or son_durum
                if son_durum in ("Filled", "PartiallyFilledCanceled"):
                    return {"orderId": e.get("orderId"), "durum": son_durum,
                            "ort_fiyat": float(e.get("avgPrice") or 0),
                            "btc": float(e.get("cumExecQty") or 0),
                            "usdt": float(e.get("cumExecValue") or 0),
                            "komisyon": float(e.get("cumExecFee") or 0)}
                if son_durum in ("Rejected", "Cancelled"):
                    raise DemoHatasi(f"Emir {link_id} reddedildi/iptal: {e.get('rejectReason')}")
            self.uyku(min(bekleme_sn * (i + 1), en_uzun_bekleme))
        raise DemoHatasi(f"Emir {link_id} {deneme} denemede dolmadı (son durum: {son_durum})")

    # ---------------------------------------------------------------- emirler
    def _piyasa_emri(self, taraf: str, qty: str, birim: str, link_id: str) -> dict:
        self._imzali("POST", "/v5/order/create", {
            "category": "spot", "symbol": SEMBOL, "side": taraf, "orderType": "Market",
            "qty": qty, "marketUnit": birim, "orderLinkId": link_id})
        return self.emir_sonucu(link_id)

    def al(self, usdt_tutar: float, link_id: str) -> dict:
        """usdt_tutar kadar BTC alır. Dönüş: emir sonucu + 'net_btc' (cüzdana gerçekten giren)."""
        once = self.bakiye("BTC")
        sonuc = self._piyasa_emri("Buy", asagi_yuvarla(usdt_tutar, "0.01"), "quoteCoin", link_id)
        sonra = self.bakiye("BTC")
        sonuc["net_btc"] = max(sonra - once, 0.0)
        return sonuc

    def sat(self, btc_miktar: float, link_id: str) -> dict:
        qty = asagi_yuvarla(btc_miktar, self.miktar_adimi())
        if float(qty) <= 0:
            raise DemoHatasi(f"Satılacak BTC çok az: {btc_miktar}")
        return self._piyasa_emri("Sell", qty, "baseCoin", link_id)
