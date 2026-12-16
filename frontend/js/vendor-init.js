// Opt-in setup for GSAP + ScrollTrigger + Lenis + Lucide. Load AFTER the vendor scripts (see README snippet).
gsap.registerPlugin(ScrollTrigger);

// Lenis smooth scroll, driven by GSAP's ticker so ScrollTrigger stays in sync.
const lenis = new Lenis({ autoRaf: false });
lenis.on('scroll', ScrollTrigger.update);
gsap.ticker.add((t) => lenis.raf(t * 1000)); // gsap time is seconds, Lenis wants ms
gsap.ticker.lagSmoothing(0);

// Lucide: turns <i data-lucide="stethoscope"></i> into inline SVG. Call again after injecting new HTML.
const initIcons = () => lucide.createIcons();
document.addEventListener('DOMContentLoaded', initIcons);

window.MediTrustFX = { gsap, ScrollTrigger, lenis, initIcons };
