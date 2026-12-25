// Mum grafiği (lightweight-charts) + işlem işaretleri.
import React, { useEffect, useRef } from "react";
import { createChart } from "lightweight-charts";

export default function Grafik({ mumlar, isaretler }) {
  const kutu = useRef(null);
  useEffect(() => {
    if (!kutu.current) return;
    const grafik = createChart(kutu.current, {
      height: 380,
      layout: { background: { color: "transparent" }, textColor: "#9aa4b2" },
      grid: { vertLines: { color: "#1e2633" }, horzLines: { color: "#1e2633" } },
      timeScale: { timeVisible: true, secondsVisible: false, borderColor: "#2a3342" },
      rightPriceScale: { borderColor: "#2a3342" },
      localization: { locale: "tr-TR" },
    });
    const seri = grafik.addCandlestickSeries({
      upColor: "#22c55e", downColor: "#ef4444", wickUpColor: "#22c55e",
      wickDownColor: "#ef4444", borderVisible: false,
    });
    // lightweight-charts saniye ve UTC bekler; yerel saat görünsün diye ofset eklenir
    const ofset = -new Date().getTimezoneOffset() * 60;
    seri.setData(mumlar.map((m) => ({ time: m.t / 1000 + ofset, open: m.o, high: m.h, low: m.l, close: m.c })));
    seri.setMarkers((isaretler || [])
      .map((i) => ({ ...i, time: i.time / 1000 + ofset }))
      .sort((a, b) => a.time - b.time));
    grafik.timeScale().fitContent();
    const boyut = new ResizeObserver(() => grafik.applyOptions({ width: kutu.current.clientWidth }));
    boyut.observe(kutu.current);
    return () => { boyut.disconnect(); grafik.remove(); };
  }, [mumlar, isaretler]);
  return <div ref={kutu} className="grafik" />;
}
