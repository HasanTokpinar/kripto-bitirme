"""
live/bot/firestore_rest.py — Firestore'a REST API ile okuma/yazma     [spec 7.2, 7.3; Günlük #22]
================================================================================================

Neden resmi kütüphane değil de REST?  (Günlük #22)
  google-cloud-firestore büyük ve içinde derlenmiş parçalar var; Windows'tan Lambda'ya (Linux)
  paketlemek zahmetli. REST + google-auth tamamen saf Python -> küçük ve kolay paketlenir.

İşlemler:
  * olustur(koleksiyon, kimlik, veri)  -> belge yoksa oluşturur, VARSA BelgeZatenVar fırlatır
                                          (çift çalışma kilidi bunun üzerine kurulu)
  * alan_guncelle(yol, {alan_yolu: değer}) -> yalnızca verilen alanları değiştirir, gerisine
                                          dokunmaz; belge yoksa oluşturur
  * oku(yol)                           -> belgeyi sözlük olarak döndürür, yoksa None
  * listele(koleksiyon)                -> [(kimlik, veri), ...] tüm belgeler (API için; sayfa sayfa)

"Tercüman": Firestore REST değerleri tipli ister: 60874.3 -> {"doubleValue": 60874.3}.
  firestore_degeri() Python -> Firestore, python_degeri() Firestore -> Python çevirir.
"""

from __future__ import annotations

import json
import re
import urllib.parse

KAPSAM = "https://www.googleapis.com/auth/datastore"
TABAN = "https://firestore.googleapis.com/v1"
_DUZ_AD = re.compile(r"^[A-Za-z_][A-Za-z_0-9]*$")


class FirestoreHatasi(Exception):
    pass


class BelgeZatenVar(FirestoreHatasi):
    """olustur() çağrıldığında belge zaten varsa (HTTP 409)."""


# ---------------------------------------------------------------------------
# Tercüman: Python <-> Firestore tipli değerleri
# ---------------------------------------------------------------------------
def firestore_degeri(d):
    if d is None:
        return {"nullValue": None}
    if isinstance(d, bool):                      # bool, int'ten önce kontrol edilmeli
        return {"booleanValue": d}
    if isinstance(d, int):
        return {"integerValue": str(d)}          # Firestore tam sayıları metin olarak ister
    if isinstance(d, float):
        return {"doubleValue": d}
    if isinstance(d, str):
        return {"stringValue": d}
    if isinstance(d, (list, tuple)):
        return {"arrayValue": {"values": [firestore_degeri(x) for x in d]}}
    if isinstance(d, dict):
        return {"mapValue": {"fields": {str(k): firestore_degeri(v) for k, v in d.items()}}}
    raise TypeError(f"Firestore'a yazılamayan tip: {type(d).__name__}")


def python_degeri(f):
    (tip, d), = f.items()
    if tip == "nullValue":
        return None
    if tip == "integerValue":
        return int(d)
    if tip == "arrayValue":
        return [python_degeri(x) for x in d.get("values", [])]
    if tip == "mapValue":
        return {k: python_degeri(v) for k, v in d.get("fields", {}).items()}
    return d                                     # boolean, double, string, timestamp


def belgeye(veri: dict) -> dict:
    return {"fields": {k: firestore_degeri(v) for k, v in veri.items()}}


def belgeden(belge: dict) -> dict:
    return {k: python_degeri(v) for k, v in belge.get("fields", {}).items()}


def alan_yolu(*parcalar: str) -> str:
    """Firestore alan yolu: harf/alt çizgiyle başlamayan parçalar ters tırnağa alınır.
    alan_yolu("mumlar", "14") -> "mumlar.`14`" """
    return ".".join(p if _DUZ_AD.match(p) else f"`{p}`" for p in parcalar)


def _yolu_ac(yol: str) -> list[str]:
    """ "mumlar.`14`" -> ["mumlar", "14"] """
    return [p.strip("`") for p in re.findall(r"`[^`]+`|[^.]+", yol)]


def _ic_ice(alanlar: dict) -> dict:
    """{"mumlar.`14`": {...}} -> {"mumlar": {"14": {...}}}  (PATCH gövdesi için)"""
    kok: dict = {}
    for yol, deger in alanlar.items():
        parcalar = _yolu_ac(yol)
        dugum = kok
        for p in parcalar[:-1]:
            dugum = dugum.setdefault(p, {})
        dugum[parcalar[-1]] = deger
    return kok


# ---------------------------------------------------------------------------
# İstemci
# ---------------------------------------------------------------------------
class FirestoreIstemci:
    def __init__(self, proje: str, istek_gonder):
        """istek_gonder(yöntem, url, gövde_sözlüğü|None) -> (durum_kodu, cevap_sözlüğü)
        Canlıda gerçek HTTP (servis_hesabiyla), testlerde sahte fonksiyon verilir."""
        self.proje = proje
        self._gonder = istek_gonder
        self.kok = f"{TABAN}/projects/{proje}/databases/(default)/documents"

    def olustur(self, koleksiyon: str, kimlik: str, veri: dict) -> None:
        url = f"{self.kok}/{koleksiyon}?documentId={urllib.parse.quote(kimlik, safe='')}"
        durum, cevap = self._gonder("POST", url, belgeye(veri))
        if durum == 409:
            raise BelgeZatenVar(f"{koleksiyon}/{kimlik} zaten var")
        self._kontrol(durum, cevap)

    def alan_guncelle(self, yol: str, alanlar: dict) -> None:
        maske = "&".join("updateMask.fieldPaths=" + urllib.parse.quote(a, safe="")
                         for a in alanlar)
        url = f"{self.kok}/{yol}?{maske}"
        durum, cevap = self._gonder("PATCH", url, belgeye(_ic_ice(alanlar)))
        self._kontrol(durum, cevap)

    def oku(self, yol: str) -> dict | None:
        durum, cevap = self._gonder("GET", f"{self.kok}/{yol}", None)
        if durum == 404:
            return None
        self._kontrol(durum, cevap)
        return belgeden(cevap)

    def listele(self, koleksiyon: str, sayfa_boyu: int = 300,
                azami_sayfa: int = 10) -> list[tuple[str, dict]]:
        """Koleksiyondaki belgeleri döndürür. Her belge 1 okuma sayılır; azami_sayfa kota sigortası."""
        sonuc, jeton = [], None
        for _ in range(azami_sayfa):
            url = f"{self.kok}/{koleksiyon}?pageSize={sayfa_boyu}"
            if jeton:
                url += "&pageToken=" + urllib.parse.quote(jeton, safe="")
            durum, cevap = self._gonder("GET", url, None)
            self._kontrol(durum, cevap)
            for b in cevap.get("documents", []):
                sonuc.append((b["name"].rsplit("/", 1)[-1], belgeden(b)))
            jeton = cevap.get("nextPageToken")
            if not jeton:
                break
        return sonuc

    @staticmethod
    def _kontrol(durum: int, cevap: dict) -> None:
        if not 200 <= durum < 300:
            raise FirestoreHatasi(f"HTTP {durum}: {json.dumps(cevap)[:300]}")

    # -----------------------------------------------------------------------
    @classmethod
    def servis_hesabiyla(cls, bilgi: dict) -> "FirestoreIstemci":
        """Gerçek istemci: servis hesabı JSON'u ile Google'dan erişim jetonu alır."""
        import urllib3                                         # Lambda'da botocore ile gelir
        from google.auth.transport.urllib3 import Request
        from google.oauth2 import service_account

        kimlik = service_account.Credentials.from_service_account_info(bilgi, scopes=[KAPSAM])
        havuz = urllib3.PoolManager()

        def gonder(yontem, url, govde):
            if not kimlik.valid:                               # jeton yoksa / süresi dolduysa
                kimlik.refresh(Request(havuz))
            basliklar = {"Authorization": f"Bearer {kimlik.token}",
                         "Content-Type": "application/json"}
            veri = json.dumps(govde).encode() if govde is not None else None
            r = havuz.request(yontem, url, body=veri, headers=basliklar, timeout=10.0)
            try:
                return r.status, json.loads(r.data.decode() or "{}")
            except json.JSONDecodeError:
                return r.status, {"ham": r.data.decode()[:300]}

        return cls(bilgi["project_id"], gonder)
