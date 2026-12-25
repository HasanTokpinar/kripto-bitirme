// API ve Firebase girişi. Giriş gerektiren isteklerde Firebase'in verdiği kimlik jetonu (JWT)
// "Authorization: Bearer <jeton>" başlığıyla gönderilir; API Gateway bunu kapıda doğrular.

import { initializeApp } from "firebase/app";
import {
  getAuth, GoogleAuthProvider, onAuthStateChanged, signInWithEmailAndPassword,
  signInWithPopup, signOut,
} from "firebase/auth";
import { API, FIREBASE } from "./config.js";

const app = initializeApp(FIREBASE);
export const auth = getAuth(app);

export const googleIleGir = () => signInWithPopup(auth, new GoogleAuthProvider());
export const epostaIleGir = (e, s) => signInWithEmailAndPassword(auth, e, s);
export const cikis = () => signOut(auth);
export const girisDinle = (f) => onAuthStateChanged(auth, f);

export class ApiHatasi extends Error {
  constructor(kod, mesaj) { super(mesaj); this.kod = kod; }
}

export async function istek(yol, { yontem = "GET", govde, parametreler, giris = false } = {}) {
  const url = new URL(API + yol);
  Object.entries(parametreler || {}).forEach(([k, v]) => v != null && url.searchParams.set(k, v));
  const basliklar = {};
  if (govde !== undefined) basliklar["content-type"] = "application/json";
  if (giris) {
    if (!auth.currentUser) throw new ApiHatasi(401, "Bu işlem için giriş yapmalısın.");
    basliklar.authorization = "Bearer " + (await auth.currentUser.getIdToken());
  }
  const r = await fetch(url, { method: yontem, headers: basliklar,
    body: govde !== undefined ? JSON.stringify(govde) : undefined });
  let veri = null;
  try { veri = await r.json(); } catch { /* boş gövde */ }
  if (!r.ok) {
    const mesaj = (veri && (veri.hata || veri.message)) || `HTTP ${r.status}`;
    throw new ApiHatasi(r.status, r.status === 429 ? "Çok fazla istek; birkaç saniye bekle." : mesaj);
  }
  return veri;
}

export const SAAT = 3_600_000;
export const GUN = 24 * SAAT;

export const tarih = (ms) => new Date(ms).toLocaleString("tr-TR", {
  day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
export const yuzde = (x, b = 2) => (x == null || Number.isNaN(x) ? "–"
  : `${x < 0 ? "-" : ""}%${Math.abs(x * 100).toFixed(b)}`);
export const sayi = (x, b = 2) => (x == null || Number.isNaN(x) ? "–" : Number(x).toFixed(b));
