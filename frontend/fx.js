// Visual effects only: hero network, scroll progress, text reveal. No data logic here.
(() => {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------------- hero: drifting network of green and yellow nodes
  const canvas = document.getElementById("hero-net");
  const ctx = canvas.getContext("2d");
  let W = 0, H = 0, nodes = [], visible = true;
  const DPR = Math.min(window.devicePixelRatio || 1, 2);

  function resize() {
    const r = canvas.parentElement.getBoundingClientRect();
    W = r.width; H = r.height;
    canvas.width = W * DPR; canvas.height = H * DPR;
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    const n = Math.round(Math.min(110, (W * H) / 11000));
    nodes = Array.from({ length: n }, (_, i) => ({
      x: Math.random() * W, y: Math.random() * H,
      vx: (Math.random() - 0.5) * 0.35, vy: (Math.random() - 0.5) * 0.35,
      sun: i % 7 === 0,
    }));
  }

  function frame() {
    ctx.clearRect(0, 0, W, H);
    const LINK = 150;
    for (let i = 0; i < nodes.length; i++) {
      const a = nodes[i];
      for (let j = i + 1; j < nodes.length; j++) {
        const b = nodes[j];
        const dx = a.x - b.x, dy = a.y - b.y, d = Math.hypot(dx, dy);
        if (d < LINK) {
          const o = 1 - d / LINK;
          ctx.strokeStyle = a.sun || b.sun ? `rgba(245,196,0,${0.55 * o})` : `rgba(26,127,55,${0.45 * o})`;
          ctx.lineWidth = 0.8;
          ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
        }
      }
    }
    for (const p of nodes) {
      ctx.fillStyle = p.sun ? "#f5c400" : "#1a7f37";
      ctx.beginPath(); ctx.arc(p.x, p.y, p.sun ? 2.6 : 1.8, 0, Math.PI * 2); ctx.fill();
      if (!reduce) {
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0 || p.x > W) p.vx *= -1;
        if (p.y < 0 || p.y > H) p.vy *= -1;
      }
    }
    if (!reduce && visible) requestAnimationFrame(frame);
  }

  resize();
  frame();
  window.addEventListener("resize", () => { resize(); if (reduce) frame(); });
  new IntersectionObserver(([e]) => {
    const was = visible;
    visible = e.isIntersecting;
    if (visible && !was && !reduce) requestAnimationFrame(frame);
  }).observe(canvas);

  // ---------------- headline words slide up on load
  document.querySelectorAll(".headline .w").forEach((w, i) => {
    w.style.animationDelay = `${0.12 + i * 0.12}s`;
  });

  // ---------------- intro paragraph: words light up as you scroll
  const rt = document.getElementById("reveal-text");
  rt.innerHTML = rt.textContent.trim().split(/\s+/).map((w) => `<span>${w}</span>`).join(" ");
  const words = [...rt.children];

  // ---------------- scroll handlers: progress bar, nav shadow, word reveal
  const bar = document.getElementById("progress");
  const nav = document.querySelector(".topnav");
  function onScroll() {
    const h = document.documentElement;
    const p = h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight);
    bar.style.transform = `scaleX(${p})`;
    nav.classList.toggle("scrolled", h.scrollTop > 10);
    const r = rt.getBoundingClientRect();
    const vh = window.innerHeight;
    const t = Math.min(1, Math.max(0, (vh * 0.85 - r.top) / (r.height + vh * 0.35)));
    const lit = reduce ? words.length : Math.round(t * words.length);
    words.forEach((w, i) => w.classList.toggle("lit", i < lit));
  }
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  // ---------------- cards fade up when they first come into view
  if (!reduce) {
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { threshold: 0.08 });
    const watch = () => document.querySelectorAll(".card, .tile, .step, .num-cards > div")
      .forEach((el) => { if (!el.classList.contains("in") && !el.dataset.fx) { el.dataset.fx = 1; el.classList.add("fx"); io.observe(el); } });
    watch();
    new MutationObserver(watch).observe(document.getElementById("app"), { childList: true, subtree: true });
  }
})();
