import React, { useEffect, useMemo, useState } from "react";
import { GUN, istek, sayi, tarih, yuzde } from "./api.js";
import { CANLI_P_STAR, MODEL_ACIKLAMA, MODELLER } from "./config.js";
import Grafik from "./Grafik.jsx";

// ---------------------------------------------------------------- küçük parçalar
function Kart({ baslik, deger, alt, renk }) {
  return (
    <div className="kart">
      <div className="soluk">{baslik}</div>
      <div className={"deger " + (renk || "")}>{deger}</div>
      {alt && <div className="soluk kucuk">{alt}</div>}
    </div>
  );
}

function Durum({ yukleniyor, hata }) {
  if (yukleniyor) return <div className="bilgi">Yükleniyor…</div>;
  if (hata) return <div className="bilgi hata">{hata}</div>;
  return null;
}

function ModelSec({ deger, degis, liste = MODELLER }) {
  return (
    <select value={deger} onChange={(e) => degis(e.target.value)}>
      {liste.map((m) => <option key={m} value={m}>{m} — {MODEL_ACIKLAMA[m]}</option>)}
    </select>
  );
}

const renkli = (x) => (x == null ? "" : x > 0 ? "yesil" : x < 0 ? "kirmizi" : "");

// ---------------------------------------------------------------- 1) Genel bakış
export function GenelBakis() {
  const [model, setModel] = useState("M1");
  const [gun, setGun] = useState(7);
  const [veri, setVeri] = useState(null);
  const [hata, setHata] = useState("");

  useEffect(() => {
    let iptal = false;
    setVeri(null); setHata("");
    const to = Date.now(), from = to - gun * GUN;
    Promise.all([
      istek("/candles", { parametreler: { from, to } }),
      istek("/predictions", { parametreler: { model, from, to } }),
      istek("/trades", { parametreler: { model } }),
    ]).then(([mumlar, tahminler, islemler]) => !iptal && setVeri({ mumlar, tahminler, islemler, from }))
      .catch((e) => !iptal && setHata(e.message));
    return () => { iptal = true; };
  }, [model, gun]);

  const isaretler = useMemo(() => {
    if (!veri) return [];
    const ilk = veri.mumlar[0]?.t ?? 0;
    const m = [];
    veri.islemler.forEach((i) => {
      if (i.giris_t >= ilk) m.push({ time: i.giris_t, position: "belowBar", color: "#22c55e",
        shape: "arrowUp", text: i.demo ? "AL (Demo)" : "AL" });
      if (i.cikis_t >= ilk) m.push({ time: i.cikis_t, position: "aboveBar", color: "#ef4444",
        shape: "arrowDown", text: i.demo ? "SAT (Demo)" : "SAT" });
    });
    return m;
  }, [veri]);

  const son = veri?.tahminler.at(-1);
  const sonMum = veri?.mumlar.at(-1);
  const aralikIslem = veri ? veri.islemler.filter((i) => i.cikis_t >= veri.from) : [];
  // Her işlem kâğıtta bir kez sayılır; Demo kaydı aynı işlemin Bybit'teki kopyasıdır.
  const kagitIslem = aralikIslem.filter((i) => !i.demo).length;
  const demoIslem = aralikIslem.filter((i) => i.demo).length;

  return (
    <section>
      <div className="arac-cubugu">
        <ModelSec deger={model} degis={setModel} />
        <select value={gun} onChange={(e) => setGun(+e.target.value)}>
          {[1, 3, 7, 30].map((g) => <option key={g} value={g}>Son {g} gün</option>)}
        </select>
      </div>
      <Durum yukleniyor={!veri && !hata} hata={hata} />
      {veri && (
        <>
          <div className="kartlar">
            <Kart baslik="BTC/USDT (son kapanış)" deger={sonMum ? sayi(sonMum.c, 1) : "–"}
              alt={sonMum ? tarih(sonMum.t) + " mumu" : ""} />
            <Kart baslik={`${model} son tahmin`} deger={son ? son.sinif : "–"}
              alt={son ? `düşüş ${yuzde(son.p_dusus, 0)} · yatay ${yuzde(son.p_yatay, 0)} · yükseliş ${yuzde(son.p_yukselis, 0)}` : "tahmin yok"} />
            <Kart baslik="Bu aralıktaki işlemler" deger={model === "B0" ? "–" : kagitIslem}
              alt={model === "B0" ? "al-tut: bir kez aldı, satmıyor (pozisyon açık)"
                : `${demoIslem} tanesi Bybit Demo'da da yapıldı`} />
            <Kart baslik="Bot son çalışma" deger={sonMum ? tarih(sonMum.t + 3_660_000) : "–"}
              alt="her saat başı +1 dk" />
          </div>
          <Grafik mumlar={veri.mumlar} isaretler={isaretler} />
          <h3>Son tahminler</h3>
          <table>
            <thead><tr><th>Mum</th><th>Düşüş</th><th>Yatay</th><th>Yükseliş</th><th>Sınıf</th></tr></thead>
            <tbody>
              {veri.tahminler.slice(-12).reverse().map((t) => (
                <tr key={t.t}><td>{tarih(t.t)}</td><td>{yuzde(t.p_dusus, 1)}</td><td>{yuzde(t.p_yatay, 1)}</td>
                  <td>{yuzde(t.p_yukselis, 1)}</td><td>{t.sinif}</td></tr>
              ))}
            </tbody>
          </table>
          <h3>İşlemler ({model})</h3>
          {model === "B0" && <div className="bilgi">Al-tut (B0) canlıya geçtiği ilk saatte alım yaptı ve hiç satmaz;
            bu yüzden tamamlanmış işlemi yoktur. Getirisi Karşılaştırma sekmesinde görünür.</div>}
          {model !== "B0" && <IslemTablosu islemler={[...veri.islemler].reverse().slice(0, 30)} />}
        </>
      )}
    </section>
  );
}

// Satış nedenlerinin okunur karşılıkları (shared/trading_rule.py)
const NEDEN = { sure_doldu: "4 saat doldu", dusus_sinyali: "düşüş sinyali" };

function IslemTablosu({ islemler }) {
  if (!islemler.length) return <div className="bilgi">Henüz tamamlanmış işlem yok.</div>;
  return (
    <table>
      <thead><tr><th>Giriş</th><th>Çıkış</th><th>Giriş fiyatı</th><th>Çıkış fiyatı</th><th>Getiri</th><th>Tür</th></tr></thead>
      <tbody>
        {islemler.map((i, k) => (
          <tr key={i.id || k}>
            <td>{tarih(i.giris_t)}</td><td>{tarih(i.cikis_t)}</td>
            <td>{sayi(i.giris_fiyati, 1)}</td><td>{sayi(i.cikis_fiyati, 1)}</td>
            <td className={renkli(i.getiri)}>{yuzde(Math.expm1(i.getiri ?? 0))}</td>
            <td>{i.demo ? "Bybit Demo" : "kâğıt"}{i.neden ? ` · ${NEDEN[i.neden] || i.neden}` : ""}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

// ---------------------------------------------------------------- 2) Karşılaştırma
const SIRALAMA = {
  getiri: ["Toplam getiri", (a, b) => b.getiri - a.getiri],
  sharpe: ["Sharpe", (a, b) => b.sharpe - a.sharpe],
  mdd: ["En büyük düşüş (az olan iyi)", (a, b) => a.mdd - b.mdd],
};

export function Karsilastirma() {
  const [canli, setCanli] = useState(null);
  const [backtest, setBacktest] = useState(undefined);
  const [sira, setSira] = useState("getiri");

  useEffect(() => {
    Promise.all(MODELLER.map((m) => istek("/performance", { parametreler: { model: m } }).catch(() => null)))
      .then((l) => setCanli(l.filter(Boolean)));
    istek("/comparison").then(setBacktest).catch(() => setBacktest(null));
  }, []);

  const sirali = canli ? [...canli].sort(SIRALAMA[sira][1]) : [];
  return (
    <section>
      <h2>Canlı performans (kâğıt üzerinde, maliyet dahil)</h2>
      <div className="arac-cubugu">
        <span className="soluk">Sırala:</span>
        <select value={sira} onChange={(e) => setSira(e.target.value)}>
          {Object.entries(SIRALAMA).map(([k, [ad]]) => <option key={k} value={k}>{ad}</option>)}
        </select>
      </div>
      <Durum yukleniyor={!canli} />
      {canli && (canli.length === 0 ? <div className="bilgi">Henüz canlı performans kaydı yok.</div> : (
        <table>
          <thead><tr><th>#</th><th>Model</th><th>Getiri</th><th>Sharpe</th><th>En büyük düşüş</th><th>İşlem</th><th>Gün</th></tr></thead>
          <tbody>
            {sirali.map((p, k) => (
              <tr key={p.model}>
                <td>{k + 1}</td><td title={MODEL_ACIKLAMA[p.model]}><b>{p.model}</b> <span className="soluk kucuk">{MODEL_ACIKLAMA[p.model]}</span></td>
                <td className={renkli(p.getiri)}>{yuzde(p.getiri)}</td><td>{sayi(p.sharpe)}</td>
                <td>{yuzde(p.mdd, 1)}</td>
                <td>{p.model === "B0" ? <span className="soluk">pozisyon açık</span> : p.islem_sayisi}</td>
                <td>{sayi(p.gun_sayisi, 1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ))}
      <p className="soluk kucuk">Canlı süre kısa olduğu için sıralama şansa bağlı değişebilir; asıl karşılaştırma aşağıdaki backtest'tir.</p>

      <h2>Backtest: walk-forward (20 pencere, Oca 2025 – Ağu 2026) ve kilitli test (Eyl – Kas 2026)</h2>
      {backtest === undefined && <Durum yukleniyor />}
      {backtest === null && <div className="bilgi">Backtest tablosu henüz yüklenmedi.</div>}
      {backtest && Array.isArray(backtest.satirlar) && (
        <table>
          <thead><tr>{backtest.sutunlar.map((s) => <th key={s.anahtar}>{s.ad}</th>)}</tr></thead>
          <tbody>
            {backtest.satirlar.map((r) => (
              <tr key={r.model}>{backtest.sutunlar.map((s) => <td key={s.anahtar}>{r[s.anahtar] ?? "–"}</td>)}</tr>
            ))}
          </tbody>
        </table>
      )}
      {backtest?.not && <p className="soluk kucuk">{backtest.not}</p>}
    </section>
  );
}

// ---------------------------------------------------------------- 3) Ya olsaydı
export function YaOlsaydi({ kullanici }) {
  const [model, setModel] = useState("M1");
  const [gun, setGun] = useState(7);
  const [komisyon, setKomisyon] = useState(0.1);   // yüzde
  const [kayma, setKayma] = useState(0.05);        // yüzde
  const [pStar, setPStar] = useState(CANLI_P_STAR.M1);
  const [sonuc, setSonuc] = useState(null);
  const [hata, setHata] = useState("");
  const [bekle, setBekle] = useState(false);

  if (!kullanici) return <div className="bilgi">"Ya olsaydı" hesabı için yukarıdaki düğmelerle giriş yap.</div>;

  const hesapla = async () => {
    setBekle(true); setHata("");
    try {
      const to = Date.now();
      setSonuc(await istek("/whatif", { yontem: "POST", giris: true, govde: {
        model, from: to - gun * GUN, to, komisyon: komisyon / 100, kayma: kayma / 100, p_star: pStar } }));
    } catch (e) { setHata(e.message); } finally { setBekle(false); }
  };
  const varsayilan = () => { setKomisyon(0.1); setKayma(0.05); setPStar(CANLI_P_STAR[model]); };
  const modelDegis = (m) => { setModel(m); setPStar(CANLI_P_STAR[m]); setSonuc(null); };

  return (
    <section>
      <p className="soluk">Modelin <b>kayıtlı</b> tahminleri üzerinde alım-satım kuralını farklı ayarlarla yeniden işletir.
        Model yeniden çalıştırılmaz, botun gerçek işlemleri etkilenmez. Varsayılan ayarlar canlı botunkilerle aynıdır;
        al-tut (B0) karar vermediği için listede yoktur.</p>
      <div className="form">
        <label>Model <ModelSec deger={model} degis={modelDegis} liste={Object.keys(CANLI_P_STAR)} /></label>
        <label>Dönem: son {gun} gün <input type="range" min="1" max="92" value={gun} onChange={(e) => setGun(+e.target.value)} /></label>
        <label>Komisyon (her yön): %{komisyon.toFixed(2)} <input type="range" min="0" max="0.5" step="0.01" value={komisyon} onChange={(e) => setKomisyon(+e.target.value)} /></label>
        <label>Kayma (her yön): %{kayma.toFixed(2)} <input type="range" min="0" max="0.5" step="0.01" value={kayma} onChange={(e) => setKayma(+e.target.value)} /></label>
        <label>Olasılık eşiği p*: {pStar.toFixed(2)} <span className="soluk kucuk">(canlıda {CANLI_P_STAR[model].toFixed(2)})</span> <input type="range" min="0.34" max="0.9" step="0.01" value={pStar} onChange={(e) => setPStar(+e.target.value)} /></label>
        <div className="arac-cubugu">
          <button onClick={hesapla} disabled={bekle}>{bekle ? "Hesaplanıyor…" : "Hesapla"}</button>
          <button className="ikincil" onClick={varsayilan}>Varsayılan ayarlar</button>
        </div>
      </div>
      <Durum hata={hata} />
      {sonuc && (
        <>
          <div className="kartlar">
            <Kart baslik="Toplam getiri" deger={yuzde(sonuc.getiri)} renk={renkli(sonuc.getiri)} />
            <Kart baslik="Sharpe" deger={sayi(sonuc.sharpe)} />
            <Kart baslik="En büyük düşüş" deger={yuzde(sonuc.mdd, 1)} />
            <Kart baslik="İşlem sayısı" deger={sonuc.islem_sayisi}
              alt={`${sonuc.tahminli_saat}/${sonuc.saat_sayisi} saatte tahmin var`} />
          </div>
          <IslemTablosu islemler={[...sonuc.islemler].reverse()} />
        </>
      )}
    </section>
  );
}

// ---------------------------------------------------------------- 4) Yönetim
export function Yonetim({ kullanici }) {
  const [durum, setDurum] = useState(null);
  const [hata, setHata] = useState("");
  const [mesaj, setMesaj] = useState("");

  const yukle = () => istek("/bot/status", { giris: true }).then(setDurum)
    .catch((e) => setHata(e.message));
  useEffect(() => { if (kullanici) yukle(); }, [kullanici]);

  if (!kullanici) return <div className="bilgi">Yönetim için yukarıdaki düğmelerle giriş yap.</div>;
  if (hata) return <div className="bilgi hata">{hata}</div>;
  if (!durum) return <Durum yukleniyor />;

  const degistir = async (alan) => {
    const yeni = !durum[alan];
    const ad = alan === "enabled" ? "Bot" : "Bybit Demo emirleri";
    if (!window.confirm(`${ad} ${yeni ? "AÇILSIN" : "KAPATILSIN"} mı?`)) return;
    try { setDurum(await istek("/bot/status", { yontem: "PUT", giris: true, govde: { [alan]: yeni } })); }
    catch (e) { setMesaj(e.message); }
  };
  const calistir = async () => {
    try { await istek("/bot/run", { yontem: "POST", giris: true });
      setMesaj("Bot tetiklendi. Bu saat zaten işlendiyse tekrar işlem yapmaz (çift çalışma kilidi)."); }
    catch (e) { setMesaj(e.message); }
  };

  return (
    <section>
      <div className="kartlar">
        <Kart baslik="Bot" deger={durum.enabled === false ? "KAPALI" : "AÇIK"} renk={durum.enabled === false ? "kirmizi" : "yesil"} />
        <Kart baslik="Bybit Demo emirleri" deger={durum.demo_emir ? "AÇIK" : "KAPALI"} renk={durum.demo_emir ? "yesil" : ""} />
        <Kart baslik="Model sürümü" deger={durum.model_version || "–"} />
        <Kart baslik="Son çalışma" deger={durum.last_run_ms ? tarih(durum.last_run_ms) : "–"}
          alt={durum.last_candle_t ? `mum: ${tarih(durum.last_candle_t)}` : ""} />
      </div>
      <div className="arac-cubugu">
        <button disabled={!durum.yonetici} onClick={() => degistir("enabled")}>{durum.enabled === false ? "Botu aç" : "Botu kapat"}</button>
        <button disabled={!durum.yonetici} onClick={() => degistir("demo_emir")}>{durum.demo_emir ? "Demo emirlerini kapat" : "Demo emirlerini aç"}</button>
        <button disabled={!durum.yonetici} className="ikincil" onClick={calistir}>Botu şimdi çalıştır</button>
        <button className="ikincil" onClick={yukle}>Yenile</button>
      </div>
      {!durum.yonetici && <div className="bilgi soluk">Salt okunur görünüm: botu açma/kapama ve elle çalıştırma
        yalnızca proje sahibine (yönetici) açıktır.</div>}
      {mesaj && <div className="bilgi">{mesaj}</div>}
    </section>
  );
}
