import React, { useEffect, useState } from "react";
import { cikis, epostaIleGir, girisDinle, googleIleGir } from "./api.js";
import { GenelBakis, Karsilastirma, YaOlsaydi, Yonetim } from "./sayfalar.jsx";

const SEKMELER = [
  ["genel", "Genel bakış"],
  ["karsilastirma", "Karşılaştırma"],
  ["yaolsaydi", "Ya olsaydı"],
  ["yonetim", "Yönetim"],
];

// Firebase giriş hata kodlarının Türkçe karşılıkları
const GIRIS_HATASI = {
  "auth/invalid-credential": "E-posta veya şifre hatalı.",
  "auth/wrong-password": "E-posta veya şifre hatalı.",
  "auth/user-not-found": "E-posta veya şifre hatalı.",
  "auth/invalid-email": "E-posta adresi geçersiz.",
  "auth/missing-password": "Şifreyi yaz.",
  "auth/too-many-requests": "Çok fazla deneme yapıldı; biraz sonra tekrar dene.",
  "auth/popup-blocked": "Tarayıcı giriş penceresini engelledi; açılır pencerelere izin verip tekrar dene.",
  "auth/popup-closed-by-user": "Giriş penceresi kapatıldı.",
  "auth/cancelled-popup-request": "Giriş penceresi kapatıldı.",
  "auth/network-request-failed": "İnternet bağlantısı kurulamadı.",
};

function GirisKutusu({ kullanici }) {
  const [acik, setAcik] = useState(false);
  const [eposta, setEposta] = useState("");
  const [sifre, setSifre] = useState("");
  const [hata, setHata] = useState("");

  if (kullanici) {
    return (
      <div className="giris">
        <span className="soluk">{kullanici.email}</span>
        <button onClick={cikis}>Çıkış</button>
      </div>
    );
  }
  const dene = async (f) => {
    setHata("");
    try { await f(); setAcik(false); } catch (e) { setHata(GIRIS_HATASI[e.code] || "Giriş yapılamadı (" + (e.code || e.message) + ")."); }
  };
  return (
    <div className="giris">
      <button onClick={() => dene(googleIleGir)}>Google ile giriş</button>
      <button className="ikincil" onClick={() => setAcik(!acik)}>E-posta</button>
      {acik && (
        <form className="eposta-formu" onSubmit={(e) => { e.preventDefault(); dene(() => epostaIleGir(eposta, sifre)); }}>
          <input type="email" placeholder="E-posta" value={eposta} onChange={(e) => setEposta(e.target.value)} />
          <input type="password" placeholder="Şifre" value={sifre} onChange={(e) => setSifre(e.target.value)} />
          <button type="submit">Giriş</button>
        </form>
      )}
      {hata && <span className="hata">{hata}</span>}
    </div>
  );
}

export default function App() {
  const [sekme, setSekme] = useState("genel");
  const [kullanici, setKullanici] = useState(null);
  useEffect(() => girisDinle(setKullanici), []);

  return (
    <div className="kap">
      <header>
        <div>
          <h1>Kripto Bitirme</h1>
          <div className="soluk">BTC/USDT · 4 saatlik yön tahmini · canlı izleme paneli</div>
        </div>
        <GirisKutusu kullanici={kullanici} />
      </header>
      <nav>
        {SEKMELER.map(([k, ad]) => (
          <button key={k} className={sekme === k ? "secili" : ""} onClick={() => setSekme(k)}>{ad}</button>
        ))}
      </nav>
      <main>
        {sekme === "genel" && <GenelBakis />}
        {sekme === "karsilastirma" && <Karsilastirma />}
        {sekme === "yaolsaydi" && <YaOlsaydi kullanici={kullanici} />}
        {sekme === "yonetim" && <Yonetim kullanici={kullanici} />}
      </main>
      <footer className="soluk">
        Bartın Üniversitesi · BSM403 Bitirme Projesi · Hasan Tokpınar · Danışman: Doç. Dr. Evrim Güler
        <br />Bu panel yatırım tavsiyesi değildir; işlemler Bybit Demo (sanal para) ve kâğıt üzerindedir.
      </footer>
    </div>
  );
}
