/**
 * Homepage motion: Lenis smooth scroll + GSAP/ScrollTrigger.
 * Everything here is progressive enhancement. With prefers-reduced-motion, or if the
 * libraries fail to load, the page is fully visible and scrolls natively.
 * Load after vendor/gsap, ScrollTrigger, SplitText, lenis and after js/main.js.
 */
(() => {
  'use strict';

  const root = document.documentElement;
  const NAV_OFFSET = -76; // sticky header height + a little air

  if (!window.gsap || !window.ScrollTrigger) { root.classList.remove('motion'); return; }
  gsap.registerPlugin(ScrollTrigger, window.SplitText);

  // If the intro never starts (error, blocked script), un-hide content instead of leaving it blank.
  const failsafe = setTimeout(() => root.classList.remove('motion'), 6000);

  const $ = (sel, scope = document) => scope.querySelector(sel);
  const $$ = (sel, scope = document) => Array.from(scope.querySelectorAll(sel));

  /* ---- Smooth scroll: Lenis driven by GSAP's ticker so ScrollTrigger stays in sync ---- */
  function startLenis() {
    const lenis = new Lenis({ autoRaf: false, lerp: 0.1 });
    window.lenis = lenis;
    lenis.on('scroll', ScrollTrigger.update);
    const tick = (time) => lenis.raf(time * 1000); // gsap time is seconds, Lenis wants ms
    gsap.ticker.add(tick);
    gsap.ticker.lagSmoothing(0);

    // Inner scrollers keep native wheel behaviour.
    $$('.modal-box, .chatbot-popup, .nav-menu').forEach((el) => el.setAttribute('data-lenis-prevent', ''));

    // Pause page scrolling while a modal is open (main.js locks body overflow).
    const modalWatch = new MutationObserver(() => {
      if ($('.modal-overlay.active')) lenis.stop(); else lenis.start();
    });
    $$('.modal-overlay').forEach((m) => modalWatch.observe(m, { attributes: true, attributeFilter: ['class'] }));

    // #anchor links scroll through Lenis; the hash still lands in history like a normal jump.
    const onAnchorClick = (e) => {
      const link = e.target.closest('a[href^="#"]');
      if (!link || link.getAttribute('href') === '#' || e.defaultPrevented || e.metaKey || e.ctrlKey) return;
      const target = document.getElementById(link.getAttribute('href').slice(1));
      if (!target) return;
      e.preventDefault();
      lenis.scrollTo(target, { offset: NAV_OFFSET });
      history.pushState(null, '', link.getAttribute('href'));
    };
    document.addEventListener('click', onAnchorClick);

    return () => {
      document.removeEventListener('click', onAnchorClick);
      modalWatch.disconnect();
      gsap.ticker.remove(tick);
      lenis.destroy();
      window.lenis = null;
    };
  }

  /* ---- Hero intro ---- */
  async function heroIntro() {
    const title = $('.hero-title');
    if (!title) return;
    await (document.fonts ? document.fonts.ready : Promise.resolve()); // split after the webfont so lines wrap correctly

    const split = window.SplitText ? SplitText.create(title, { type: 'lines', mask: 'lines' }) : null;
    gsap.set(title, { opacity: 1 });

    const ecg = $('.hero-ecg-line');
    const ecgLen = ecg ? ecg.getTotalLength() : 0;
    if (ecg) gsap.set(ecg, { strokeDasharray: ecgLen, strokeDashoffset: ecgLen });

    const tl = gsap.timeline({ defaults: { ease: 'power3.out' } });
    if (split) tl.from(split.lines, { yPercent: 110, duration: 1.1, stagger: 0.12 });
    else tl.from(title, { y: 24, opacity: 0, duration: 1 });
    tl.fromTo('.hero-lead', { y: 20, opacity: 0 }, { y: 0, opacity: 1, duration: 0.8 }, '-=0.6')
      .fromTo('.hero-actions .btn', { y: 16, opacity: 0 }, { y: 0, opacity: 1, duration: 0.6, stagger: 0.1, clearProps: 'transform' }, '-=0.5')
      .fromTo('.hero-points li', { y: 12, opacity: 0 }, { y: 0, opacity: 1, duration: 0.5, stagger: 0.08, clearProps: 'transform' }, '-=0.3')
      .fromTo('.hero-arch', { y: 40, scale: 0.94, opacity: 0 }, { y: 0, scale: 1, opacity: 1, duration: 1.2, ease: 'power3.out', clearProps: 'transform' }, 0.2)
      .fromTo('.hero-tile', { y: 20, opacity: 0 }, { y: 0, opacity: 1, duration: 0.7, stagger: 0.15, clearProps: 'transform' }, 0.9);

    // ECG line: draw, hold, wipe, repeat. Paused whenever the hero is off screen.
    if (ecg) {
      const pulse = gsap.timeline({ repeat: -1, repeatDelay: 0.4, delay: 0.9 })
        .to(ecg, { strokeDashoffset: 0, duration: 1.6, ease: 'power1.inOut' })
        .to(ecg, { strokeDashoffset: -ecgLen, duration: 0.9, ease: 'power1.in' }, '+=1.6')
        .set(ecg, { strokeDashoffset: ecgLen });
      ScrollTrigger.create({ trigger: '.hero', start: 'top bottom', end: 'bottom top', onToggle: (self) => (self.isActive ? pulse.play() : pulse.pause()) });
    }
    clearTimeout(failsafe);
  }

  /* ---- Scroll reveals, counters ---- */
  function scrollMotion() {
    ScrollTrigger.batch('[data-reveal], .glance-item', {
      start: 'top 88%', once: true,
      onEnter: (els) => gsap.fromTo(els, { y: 28, autoAlpha: 0 }, { y: 0, autoAlpha: 1, duration: 0.9, ease: 'power3.out', stagger: 0.12, clearProps: 'transform' }),
    });

    $$('[data-count]').forEach((el) => {
      const end = Number(el.dataset.count);
      const suffix = el.dataset.suffix || '';
      const state = { v: 0 };
      el.textContent = `0${suffix}`;
      ScrollTrigger.create({
        trigger: el, start: 'top 90%', once: true,
        onEnter: () => gsap.to(state, { v: end, duration: 1.8, ease: 'power2.out', onUpdate: () => { el.textContent = `${Math.round(state.v)}${suffix}`; } }),
      });
    });
  }

  /* ---- Doctor cards arrive after the API responds ---- */
  function doctorMotion() {
    const onRendered = () => {
      ScrollTrigger.batch('.doctor-card', {
        start: 'top 92%', once: true,
        onEnter: (els) => gsap.fromTo(els, { y: 36, autoAlpha: 0 }, { y: 0, autoAlpha: 1, duration: 0.8, ease: 'power3.out', stagger: 0.1, clearProps: 'transform' }),
      });
      ScrollTrigger.refresh(); // the grid just changed the page height
    };
    const onFiltered = () => {
      const visible = $$('.doctor-card:not(.hidden)');
      gsap.fromTo(visible, { y: 16, autoAlpha: 0 }, { y: 0, autoAlpha: 1, duration: 0.45, ease: 'power2.out', stagger: 0.05, clearProps: 'transform', overwrite: true });
      ScrollTrigger.refresh();
    };
    document.addEventListener('doctors:rendered', onRendered);
    document.addEventListener('doctors:filtered', onFiltered);
    return () => { document.removeEventListener('doctors:rendered', onRendered); document.removeEventListener('doctors:filtered', onFiltered); };
  }

  /* ---- Mobile menu: links glide in when it opens ---- */
  function menuMotion() {
    const menu = $('#navMenu');
    if (!menu) return () => {};
    const obs = new MutationObserver(() => {
      if (!menu.classList.contains('active') || getComputedStyle($('#mobileMenuToggle') || menu).display === 'none') return;
      gsap.fromTo($$('.nav-link', menu), { x: -16, autoAlpha: 0 }, { x: 0, autoAlpha: 1, duration: 0.4, ease: 'power2.out', stagger: 0.05, clearProps: 'transform,opacity,visibility' });
    });
    obs.observe(menu, { attributes: true, attributeFilter: ['class'] });
    return () => obs.disconnect();
  }

  /* ---- Wire it up ---- */
  const mm = gsap.matchMedia();

  mm.add('(prefers-reduced-motion: no-preference)', () => {
    const stopLenis = startLenis();
    const stopDoctors = doctorMotion();
    const stopMenu = menuMotion();
    heroIntro();
    scrollMotion();
    window.addEventListener('load', () => ScrollTrigger.refresh(), { once: true });
    return () => { stopLenis(); stopDoctors(); stopMenu(); };
  });

  // Parallax is desktop-only: it adds nothing on small screens and costs frames.
  mm.add('(prefers-reduced-motion: no-preference) and (min-width: 961px)', () => {
    gsap.to('.hero-rings', { y: 140, scale: 1.08, ease: 'none', scrollTrigger: { trigger: '.hero', start: 'top top', end: 'bottom top', scrub: true } });
    gsap.to('.hero-art', { y: -36, ease: 'none', scrollTrigger: { trigger: '.hero', start: 'top top', end: 'bottom top', scrub: true } });
  });

  // Reduced motion: counters keep their final values, nothing is hidden (the "motion" class is never set).
})();
