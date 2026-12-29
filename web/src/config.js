// Panel ayarları. Bu değerler GİZLİ DEĞİLDİR: her web sitesinin kodunda açıkça bulunur.
// Asıl güvenlik: Firebase giriş kontrolü + API Gateway JWT yetkilendiricisi + API'deki ADMIN_UID kontrolü.

export const API = "https://cllmrptrd3.execute-api.eu-north-1.amazonaws.com";

export const FIREBASE = {
  apiKey: "AIzaSyD-zAXfZkWarwbz1kKnXcv51U2pMlWKgAg",
  authDomain: "kripto-bitirme.firebaseapp.com",
  projectId: "kripto-bitirme",
  storageBucket: "kripto-bitirme.firebasestorage.app",
  messagingSenderId: "515276697450",
  appId: "1:515276697450:web:34d4c810fce7fac2cb3f13",
};

// Canlıdaki modeller (Günlük #28). Henüz canlıda olmayanlar için API 404 döner, panel atlar.
export const MODELLER = ["M1", "M2", "M3", "A1", "A2", "B0", "B1"];

export const MODEL_ACIKLAMA = {
  B0: "Al ve tut (karşılaştırma)",
  B1: "Basit kural: son 4 saatlik getiri (karşılaştırma)",
  M1: "XGBoost",
  M2: "LSTM",
  M3: "Hibrit: XGBoost gösterge seçimi + dikkatli LSTM",
  A1: "M3, dikkat katmanı olmadan",
  A2: "M3, gösterge seçimi olmadan",
};

// Canlı botun her model için kullandığı olasılık eşiği p* (model_package/manifest.json).
// "Ya olsaydı" bu değerle açılır; böylece varsayılan ayarlar canlı sonucu birebir tekrarlar.
export const CANLI_P_STAR = { B1: 0.5, M1: 0.4, M2: 0.5, M3: 0.4, A1: 0.5, A2: 0.5 };
