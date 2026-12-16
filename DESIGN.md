# MediTrust design system

Source of truth is `frontend/css/style.css` (tokens, base, buttons, forms, nav, modals) and `frontend/css/home.css` (homepage sections). This file records the decisions behind them.

## Direction
A premium hospital brand that stays quiet: deep-navy hero, white and soft light-blue sections, one memorable device (an arched "hospital window" with a live ECG line). No decorative gradients, no card grid everywhere, no all-caps labels, no numbered markers.

## Colour
| Token | Value | Use |
|---|---|---|
| `--secondary` | `#0a1f3d` deep navy | hero, "Why" section, footer, headings on dark |
| `--primary` | `#1a5fd0` medical blue | buttons, links, arch, active states |
| `--primary-light` | `#e4eefb` soft light blue | icon tiles, appointment section |
| `--bg-alt` | `#f4f7fb` | alternate sections |
| `--text-dark / body / muted` | `#0c1a2e / #34455c / #55667d` | text, all pass AA on white |
| `--emergency` | `#c81e3a` | emergency number and emergency icons only |

## Type
- Display: **Newsreader** (serif, weights 400-600) for headlines and section titles; tight tracking, sentence case.
- UI and body: **Instrument Sans** (400-700).
- Chat and admin screens use the sans for headings (`--font-heading` is overridden in `chat.css` and `admin.css`).
- Scale: hero `clamp(2.6rem, 5.6vw, 4.75rem)`, section title `clamp(2rem, 4.2vw, 3.25rem)`, body 16-18px, lines under 80 characters.

## Shape and elevation
Buttons and inputs 10px, cards 16px, appointment and contact panels 20px, the hero arch is a full semicircle on top. Shadows only on floating things: hero tiles, the appointment card, hovered doctor cards, modals.

## Layout
Container 1240px. Sections use `clamp(4rem, 9vw, 7rem)` vertical padding. Departments are an index list, services an open grid with hairline tops, doctors compact horizontal cards (their photos are small, so they are shown at 88px).

## Motion (GSAP, `frontend/js/home.js`)
One orchestrated hero intro (SplitText line mask, then lead, buttons, arch, tiles) and a looping ECG line that pauses off screen. Everything else is a single scroll reveal (`[data-reveal]`), counters, a doctor-card stagger after the API responds, and an eased mobile menu. Desktop-only parallax on the hero. With `prefers-reduced-motion`, no motion class is set, Lenis never starts and all content is visible. Lenis is driven from `gsap.ticker` and feeds `ScrollTrigger.update`.

## Icons and assets
Lucide icons are compiled into `frontend/img/icons.svg` by `npm run assets` (run in `frontend/`) and used as `<svg class="icon"><use href="img/icons.svg#name"/></svg>`. Add a name to the list in `frontend/scripts/build-assets.mjs` to include another icon. The same script copies gsap, ScrollTrigger, SplitText and Lenis into `frontend/vendor/`.

## Imagery
No hospital photography exists in the repo, so none is faked. The hero uses the arch and ECG. To add photos, put licensed images in `frontend/img/` and add `<img width height alt loading="lazy">` where wanted.
