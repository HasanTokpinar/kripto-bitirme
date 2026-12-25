"""research/data/fetch.py testleri — parça parça çekme ve dondurma (spec 1.2, 1.5).

Gerçek Bybit'e BAĞLANILMAZ: sahte bir Bybit fonksiyonu, istenen saat aralığındaki mumları
gerçek Bybit gibi (metin olarak, YENİDEN ESKİYE, en fazla 1000 tane) döndürür.
"""

import urllib.parse

import pytest

from live.bot.bybit_client import BybitHatasi
from research.data import fetch
from shared.candles import SAAT_MS, kalite_kontrolu, utc_ms

T0 = utc_ms(2024, 1, 1, 0)


class SahteBybit:
    """İstenen [start, end] aralığındaki mumları Bybit biçiminde döndürür."""

    def __init__(self, eksik=(), hata_sayisi=0, ret_code=0):
        self.istekler = []
        self.eksik = set(eksik)
        self.kalan_hata = hata_sayisi
        self.ret_code = ret_code

    def __call__(self, url):
        q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        self.istekler.append(q)
        if self.kalan_hata:
            self.kalan_hata -= 1
            raise TimeoutError("sahte ağ hatası")
        if self.ret_code:
            return {"retCode": self.ret_code, "retMsg": "sahte hata"}
        s, e, limit = int(q["start"]), int(q["end"]), int(q["limit"])
        saatler = [t for t in range(s, e + 1, SAAT_MS) if t not in self.eksik]
        saatler = sorted(saatler, reverse=True)[:limit]          # Bybit: yeniden eskiye
        liste = [[str(t), "100", "110", "90", "105", "1.5", "150"] for t in saatler]
        return {"retCode": 0, "result": {"list": liste}}


def test_parcalar_araligi_eksiksiz_ve_cakismasiz_kaplar():
    bitis = T0 + 2500 * SAAT_MS
    parcalar = fetch.parca_araliklari(T0, bitis)
    assert parcalar[0][0] == T0 and parcalar[-1][1] == bitis
    for (s, e), (s2, _) in zip(parcalar, parcalar[1:]):
        assert s2 == e + SAAT_MS                    # boşluk da çakışma da yok
    assert all((e - s) // SAAT_MS + 1 <= 1000 for s, e in parcalar)
    assert len(parcalar) == 3                       # 2501 saat -> 1000 + 1000 + 501


def test_istekte_spot_ve_dogru_parametreler_gonderilir():
    sahte = SahteBybit()
    fetch.tum_veriyi_cek(T0, T0 + 10 * SAAT_MS, http_get=sahte, istek_arasi_sn=0, ilerleme=None)
    q = sahte.istekler[0]
    assert q["category"] == "spot" and q["symbol"] == "BTCUSDT" and q["interval"] == "60"
    assert int(q["start"]) == T0 and int(q["end"]) == T0 + 10 * SAAT_MS


def test_butun_saatler_toplanir_sirali_ve_tekrarsiz():
    bitis = T0 + 2499 * SAAT_MS                     # 2500 saat -> 3 parça
    sahte = SahteBybit()
    ham = fetch.tum_veriyi_cek(T0, bitis, http_get=sahte, istek_arasi_sn=0, ilerleme=None)
    temiz, rapor = kalite_kontrolu(ham, T0, bitis)
    assert len(sahte.istekler) == 3
    assert rapor["toplam_satir"] == 2500 and rapor["eksik_saat_sayisi"] == 0
    assert rapor["yinelenen_silinen"] == 0
    assert [m["t"] for m in temiz] == list(range(T0, bitis + 1, SAAT_MS))


def test_eksik_saat_raporlanir():
    eksik_t = T0 + 5 * SAAT_MS
    ham = fetch.tum_veriyi_cek(T0, T0 + 9 * SAAT_MS, http_get=SahteBybit(eksik=[eksik_t]),
                               istek_arasi_sn=0, ilerleme=None)
    _, rapor = kalite_kontrolu(ham, T0, T0 + 9 * SAAT_MS)
    assert rapor["eksik_saat_sayisi"] == 1 and rapor["toplam_satir"] == 9


def test_ag_hatasinda_yeniden_dener(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    sahte = SahteBybit(hata_sayisi=2)
    mumlar = fetch.parca_cek(T0, T0 + 2 * SAAT_MS, http_get=sahte)
    assert len(mumlar) == 3 and len(sahte.istekler) == 3


def test_bybit_hata_kodu_verirse_durur(monkeypatch):
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    with pytest.raises(BybitHatasi):
        fetch.parca_cek(T0, T0 + SAAT_MS, http_get=SahteBybit(ret_code=10001))


def test_dondur_ve_yukle(tmp_path):
    ham = fetch.tum_veriyi_cek(T0, T0 + 23 * SAAT_MS, http_get=SahteBybit(),
                               istek_arasi_sn=0, ilerleme=None)
    temiz, rapor = kalite_kontrolu(ham, T0, T0 + 23 * SAAT_MS)
    ozet = fetch.dondur(temiz, rapor, klasor=tmp_path)

    assert (tmp_path / fetch.OZET_DOSYASI).read_text().startswith(ozet)
    assert (tmp_path / fetch.RAPOR_DOSYASI).exists()
    df = fetch.donmus_veriyi_yukle(tmp_path)
    assert list(df.columns) == ["t", "o", "h", "l", "c", "v"]
    assert len(df) == 24 and str(df["t"].dtype) == "int64"
    assert df["t"].is_monotonic_increasing


def test_degismis_veri_yuklenmez(tmp_path):
    temiz, rapor = kalite_kontrolu(
        fetch.tum_veriyi_cek(T0, T0 + 5 * SAAT_MS, http_get=SahteBybit(),
                             istek_arasi_sn=0, ilerleme=None), T0, T0 + 5 * SAAT_MS)
    fetch.dondur(temiz, rapor, klasor=tmp_path)
    with open(tmp_path / fetch.VERI_DOSYASI, "ab") as f:      # dosyaya 1 bayt ekle = kurcalama
        f.write(b"\0")
    with pytest.raises(fetch.VeriButunlukHatasi):
        fetch.donmus_veriyi_yukle(tmp_path)


def test_donmus_veri_yanlislikla_ezilmez(tmp_path):
    temiz, rapor = kalite_kontrolu([], T0, T0)
    fetch.dondur(temiz, rapor, klasor=tmp_path)
    with pytest.raises(FileExistsError):
        fetch.dondur(temiz, rapor, klasor=tmp_path)
    fetch.dondur(temiz, rapor, klasor=tmp_path, zorla=True)    # bilerek: izin var


def test_son_mum_kapanmadan_dondurulmaz(tmp_path):
    with pytest.raises(SystemExit):
        fetch.main([], http_get=SahteBybit(), simdi_ms=fetch.VERI_BITIS_MS, klasor=tmp_path)
