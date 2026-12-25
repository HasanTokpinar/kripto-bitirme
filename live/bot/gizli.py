"""
live/bot/gizli.py — Anahtarları AWS SSM Parameter Store'dan okur     [spec 7.1, 7.8]
=====================================================================================

Anahtarlar kodda DEĞİL, kasada (SSM, SecureString = şifreli) durur. Lambda çalışırken
okunur, şifresi çözülür ve yalnızca BELLEKTE tutulur (diske yazılmaz).

Aynı Lambda örneği tekrar çalışırsa (sıcak başlatma) kasaya yeniden sorulmaz:
hem hızlı olur hem de KMS şifre çözme çağrısı sayısı azalır (ücretsiz kota içinde kalır).
"""

from __future__ import annotations

import json

ON_EK = "/kripto-bitirme/"
FIREBASE = ON_EK + "firebase-servis-hesabi"
BYBIT_ANAHTAR = ON_EK + "bybit-demo-api-key"
BYBIT_GIZLI = ON_EK + "bybit-demo-api-secret"

_onbellek: dict[str, str] = {}


def _varsayilan_istemci():
    import boto3          # Lambda Python ortamında hazır gelir; testlerde gerekmez
    return boto3.client("ssm")


def oku(ad: str, istemci=None) -> str:
    """Kasadan bir değeri şifresi çözülmüş olarak döndürür (önbellekli)."""
    if ad not in _onbellek:
        istemci = istemci or _varsayilan_istemci()
        cevap = istemci.get_parameter(Name=ad, WithDecryption=True)
        _onbellek[ad] = cevap["Parameter"]["Value"]
    return _onbellek[ad]


def firebase_servis_hesabi(istemci=None) -> dict:
    """Firebase servis hesabı JSON'unu sözlük olarak döndürür."""
    return json.loads(oku(FIREBASE, istemci))


def onbellegi_temizle() -> None:
    """Yalnızca testler için."""
    _onbellek.clear()
