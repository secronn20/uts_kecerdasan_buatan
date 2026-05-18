/**
 * main.js — Solar AI Predictor
 * Global JavaScript utilities
 */

'use strict';

// ─── Chart.js Global Defaults ────────────────────────────────
Chart.defaults.color = '#aaaaaa';
Chart.defaults.borderColor = '#222233';
Chart.defaults.font.family = "'Inter', sans-serif";

// ─── Tooltip Styling ─────────────────────────────────────────
Chart.defaults.plugins.tooltip.backgroundColor = '#111118';
Chart.defaults.plugins.tooltip.borderColor     = '#2a2a3a';
Chart.defaults.plugins.tooltip.borderWidth     = 1;
Chart.defaults.plugins.tooltip.padding         = 10;
Chart.defaults.plugins.tooltip.titleColor      = '#ffffff';
Chart.defaults.plugins.tooltip.bodyColor       = '#aaaaaa';

// ─── Animate Numbers on Scroll ───────────────────────────────
function animateCountUp(el) {
  const target = parseFloat(el.dataset.target) || 0;
  const duration = 1200;
  const start = performance.now();

  function step(now) {
    const elapsed = now - start;
    const progress = Math.min(elapsed / duration, 1);
    const eased = 1 - Math.pow(1 - progress, 3); // ease-out cubic
    el.textContent = (target * eased).toLocaleString('id-ID', {
      maximumFractionDigits: target < 10 ? 4 : 0
    });
    if (progress < 1) requestAnimationFrame(step);
    else el.textContent = target.toLocaleString('id-ID', {
      maximumFractionDigits: target < 10 ? 4 : 0
    });
  }
  requestAnimationFrame(step);
}

// ─── Intersection Observer for Animations ────────────────────
document.addEventListener('DOMContentLoaded', () => {

  // Animate .stat-value elements
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        e.target.classList.add('animated');
        observer.unobserve(e.target);
      }
    });
  }, { threshold: 0.2 });

  document.querySelectorAll('.stat-card, .glass-card, .algo-card, .result-card, .tech-card')
    .forEach(el => {
      el.style.opacity = '0';
      el.style.transform = 'translateY(20px)';
      el.style.transition = 'opacity .5s ease, transform .5s ease';
      observer.observe(el);
    });

  // Watch for animated class
  const mutObs = new MutationObserver((muts) => {
    muts.forEach(m => {
      if (m.type === 'attributes' && m.attributeName === 'class') {
        const el = m.target;
        if (el.classList.contains('animated')) {
          el.style.opacity = '1';
          el.style.transform = 'translateY(0)';
        }
      }
    });
  });

  document.querySelectorAll('.stat-card, .glass-card, .algo-card, .result-card, .tech-card')
    .forEach(el => mutObs.observe(el, { attributes: true }));

  // ─── Navbar active link highlight ─────────────────────────
  const currentPath = window.location.pathname;
  document.querySelectorAll('.nav-pill').forEach(link => {
    if (link.getAttribute('href') === currentPath) {
      link.classList.add('active');
    }
  });

  // ─── Tooltip Bootstrap ────────────────────────────────────
  const tooltipEls = document.querySelectorAll('[data-bs-toggle="tooltip"]');
  tooltipEls.forEach(el => new bootstrap.Tooltip(el));

  // ─── Auto-dismiss alerts ──────────────────────────────────
  const alerts = document.querySelectorAll('.alert[data-auto-dismiss]');
  alerts.forEach(al => {
    setTimeout(() => {
      al.style.transition = 'opacity .5s';
      al.style.opacity = '0';
      setTimeout(() => al.remove(), 500);
    }, parseInt(al.dataset.autoDismiss) || 4000);
  });

  // ─── Particle canvas background ────────────────────────────
  initParticles();
});

// ─── Subtle Particle Background ──────────────────────────────
function initParticles() {
  const canvas = document.createElement('canvas');
  canvas.id = 'particlesBg';
  canvas.style.cssText = `
    position:fixed; top:0; left:0; width:100%; height:100%;
    pointer-events:none; z-index:-1; opacity:0.35;
  `;
  document.body.prepend(canvas);

  const ctx = canvas.getContext('2d');
  const particles = [];
  const N = 55;

  function resize() {
    canvas.width  = window.innerWidth;
    canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  for (let i = 0; i < N; i++) {
    particles.push({
      x:  Math.random() * canvas.width,
      y:  Math.random() * canvas.height,
      r:  Math.random() * 1.5 + 0.3,
      vx: (Math.random() - 0.5) * 0.3,
      vy: (Math.random() - 0.5) * 0.3,
      a:  Math.random() * 0.5 + 0.1,
    });
  }

  function draw() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    particles.forEach(p => {
      p.x += p.vx; p.y += p.vy;
      if (p.x < 0) p.x = canvas.width;
      if (p.x > canvas.width) p.x = 0;
      if (p.y < 0) p.y = canvas.height;
      if (p.y > canvas.height) p.y = 0;

      ctx.beginPath();
      ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(230, 0, 0, ${p.a})`;
      ctx.fill();
    });

    // Draw connecting lines for nearby particles
    for (let i = 0; i < particles.length; i++) {
      for (let j = i + 1; j < particles.length; j++) {
        const dx = particles[i].x - particles[j].x;
        const dy = particles[i].y - particles[j].y;
        const dist = Math.sqrt(dx * dx + dy * dy);
        if (dist < 100) {
          ctx.beginPath();
          ctx.moveTo(particles[i].x, particles[i].y);
          ctx.lineTo(particles[j].x, particles[j].y);
          ctx.strokeStyle = `rgba(230, 0, 0, ${0.08 * (1 - dist / 100)})`;
          ctx.lineWidth = 0.5;
          ctx.stroke();
        }
      }
    }

    requestAnimationFrame(draw);
  }
  draw();
}

// ─── Utility: Format number ───────────────────────────────────
function formatWatt(val) {
  if (val >= 1000000) return (val / 1000000).toFixed(2) + ' MW';
  if (val >= 1000)    return (val / 1000).toFixed(2) + ' kW';
  return val.toFixed(1) + ' W';
}
