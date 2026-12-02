import { useEffect, useState } from "react";
import { ui } from "../design/language";

/** Original owner-approved Ribbon. No model calculation or network request. */
export function RibbonArtwork() {
  const [reduced, setReduced] = useState(() => typeof window.matchMedia === "function" && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  const [paused, setPaused] = useState(false);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduced(media.matches);
    media.addEventListener("change", update);
    update();
    return () => media.removeEventListener("change", update);
  }, []);
  const animate = !reduced && !paused;
  return <div className="ribbon-artwork"><img src={animate ? "/ribbon.gif" : "/ribbon.png"} alt="" aria-hidden="true"/><button type="button" className="ribbon-motion" disabled={reduced} aria-pressed={!animate} onClick={() => setPaused(!paused)}>{reduced ? ui("Reduced motion", "Без анимации") : animate ? ui("Pause animation", "Пауза анимации") : ui("Play animation", "Включить анимацию")}</button></div>;
}
