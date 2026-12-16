// Run: npm run assets
// 1) copies the browser builds of gsap, ScrollTrigger, SplitText and lenis from node_modules into vendor/ (committed, so the site runs without npm install)
// 2) builds img/icons.svg (an SVG sprite) from the Lucide icons listed below
// Use in HTML: <svg class="icon" aria-hidden="true"><use href="img/icons.svg#heart-pulse"/></svg>
import { writeFileSync, mkdirSync, copyFileSync } from 'node:fs';

mkdirSync(new URL('../vendor/', import.meta.url), { recursive: true });
for (const f of ['gsap/dist/gsap.min.js', 'gsap/dist/ScrollTrigger.min.js', 'gsap/dist/SplitText.min.js', 'lenis/dist/lenis.min.js']) {
  copyFileSync(new URL(`../node_modules/${f}`, import.meta.url), new URL(`../vendor/${f.split('/').pop()}`, import.meta.url));
}

const ICONS = [
  'heart-pulse', 'brain', 'bone', 'baby', 'stethoscope', 'scan-face', 'ambulance', 'flask-conical', 'pill',
  'scan-line', 'bed-double', 'video', 'shield-check', 'clock', 'map-pin', 'phone', 'mail', 'calendar-check',
  'arrow-right', 'arrow-up-right', 'message-circle', 'file-text', 'users', 'activity', 'lock', 'send',
  'x', 'check', 'hand-heart', 'calendar', 'info', 'plus', 'siren'
];

const attrs = (o) => Object.entries(o).map(([k, v]) => `${k}="${v}"`).join(' ');
let out = '<svg xmlns="http://www.w3.org/2000/svg" style="display:none">\n';
for (const name of ICONS) {
  let nodes;
  try { nodes = (await import(`lucide/dist/esm/icons/${name}.mjs`)).default; }
  catch { console.warn(`skipped (not in lucide): ${name}`); continue; }
  out += `<symbol id="${name}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">`
    + nodes.map(([tag, a]) => `<${tag} ${attrs(a)}/>`).join('') + '</symbol>\n';
}
writeFileSync(new URL('../img/icons.svg', import.meta.url), out + '</svg>\n');
console.log('wrote img/icons.svg');
