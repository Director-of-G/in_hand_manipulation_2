"use strict";

(() => {
  const root = document.getElementById("teaser");
  if (!root) return;
  const AUTO_ADVANCE_MS = 5000;
  const SLIDE_MS = 500;
  const viewport = root.querySelector(".teaser-viewport");
  const cards = [...root.querySelectorAll(".teaser-card")];
  const videos = cards.map(card => card.querySelector("video"));
  const dotsRoot = root.querySelector(".teaser-dots");
  const toggle = root.querySelector(".teaser-toggle");
  const announcement = root.querySelector(".teaser-announcement");
  const loadStatus = root.querySelector(".teaser-load-status");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  const count = cards.length;
  let current = 0;
  let target = 0;
  let visibleCount = 4;
  let step = 0;
  let positions = [];
  let automaticTimer;
  let animationTimer;
  let animating = false;
  let transitionDuration = SLIDE_MS;
  let hovered = false;
  let videoFocused = false;
  let inView = false;
  let started = false;
  let startPromise;
  let playbackIntent = true;
  let automaticIntent = true;
  const wrap = value => (value % count + count) % count;
  const distance = (a, b) => Math.min(wrap(b - a), wrap(a - b));

  videos.forEach(video => {
    video.muted = true;
    video.defaultMuted = true;
  });
  const dots = cards.map((card, index) => {
    card.setAttribute("role", "group");
    card.setAttribute("aria-roledescription", "slide");
    card.setAttribute("aria-label", `${index + 1} of ${count}: ${videos[index].getAttribute("aria-label")}`);
    const dot = document.createElement("button");
    dot.type = "button";
    dot.className = "teaser-dot";
    dot.setAttribute("aria-label", `Show previews starting with ${videos[index].getAttribute("aria-label")}`);
    dot.innerHTML = '<span aria-hidden="true"></span>';
    dot.addEventListener("click", () => goTo(index, true));
    dotsRoot.append(dot);
    return dot;
  });

  function render(animate = false) {
    cards.forEach((card, index) => {
      let position = wrap(index - current);
      if (position === count - 1) position = -1;
      // Reposition only the offscreen buffer card instantly. All visible
      // footage slides smoothly without cloning or restarting any video.
      const slide = animate && Math.abs(position - positions[index]) === 1;
      card.style.transition = slide ? `transform ${transitionDuration}ms ease` : "none";
      card.style.transform = `translate3d(${position * step}px,0,0)`;
      const visible = position >= 0 && position < visibleCount;
      card.inert = !visible;
      card.setAttribute("aria-hidden", String(!visible));
      videos[index].tabIndex = visible ? 0 : -1;
      positions[index] = position;
    });
    dots.forEach((dot, index) => {
      if (index === current) dot.setAttribute("aria-current", "true");
      else dot.removeAttribute("aria-current");
    });
    root.dataset.slide = String(current);
  }

  function advance() {
    if (animating || current === target) return;
    const forward = wrap(target - current);
    const backward = wrap(current - target);
    current = wrap(current + (forward <= backward ? 1 : -1));
    animating = true;
    render(!reducedMotion.matches);
    animationTimer = setTimeout(() => {
      animating = false;
      if (current !== target) advance();
      else scheduleAutomatic();
    }, reducedMotion.matches ? 0 : transitionDuration);
  }

  function goTo(index, manual = false) {
    clearTimeout(automaticTimer);
    target = wrap(index);
    transitionDuration = SLIDE_MS / Math.max(1, distance(current, target));
    if (manual) {
      const names = Array.from({ length: visibleCount }, (_, i) => videos[wrap(target + i)].getAttribute("aria-label"));
      announcement.textContent = `Visible videos: ${names.join(", ")}.`;
    }
    if (current === target) scheduleAutomatic();
    else advance();
  }

  function scheduleAutomatic() {
    clearTimeout(automaticTimer);
    if (!automaticIntent || !started || !inView || document.hidden || hovered || videoFocused || animating) return;
    automaticTimer = setTimeout(() => goTo(current + 1), AUTO_ADVANCE_MS);
  }

  function layout() {
    clearTimeout(animationTimer);
    animating = false;
    visibleCount = innerWidth <= 600 ? 1 : innerWidth <= 900 ? 2 : 4;
    const gap = innerWidth <= 600 ? 12 : 18;
    const width = (viewport.clientWidth - gap * (visibleCount - 1)) / visibleCount;
    step = width + gap;
    root.style.setProperty("--teaser-card-width", `${width}px`);
    root.style.setProperty("--teaser-frame-height", `${Math.min(250, width * 9 / 16)}px`);
    render();
    if (current !== target) advance();
    else scheduleAutomatic();
  }

  function updateToggle() {
    toggle.setAttribute("aria-label", playbackIntent
      ? "Pause teaser videos and automatic scrolling"
      : "Resume teaser videos and automatic scrolling");
    toggle.title = playbackIntent ? "Pause" : "Resume";
    toggle.innerHTML = playbackIntent
      ? '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5v14M16 5v14"/></svg>'
      : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m8 5 11 7-11 7z"/></svg>';
  }

  function playPreviews() {
    return Promise.allSettled(videos.map(video => video.play()));
  }

  function ready(video) {
    if (video.readyState >= 2) return Promise.resolve();
    return new Promise(resolve => {
      let timeout;
      const done = () => {
        clearTimeout(timeout);
        video.removeEventListener("loadeddata", done);
        video.removeEventListener("error", done);
        resolve();
      };
      video.addEventListener("loadeddata", done, { once: true });
      video.addEventListener("error", done, { once: true });
      timeout = setTimeout(done, 15000);
    });
  }

  function startTogether() {
    if (startPromise) return startPromise;
    startPromise = (async () => {
      await Promise.all(videos.map(ready));
      if (!inView || document.hidden || !playbackIntent) return;
      videos.forEach(video => { if (video.readyState > 0) video.currentTime = 0; });
      await new Promise(requestAnimationFrame);
      if (!inView || document.hidden || !playbackIntent) return;
      const results = await playPreviews();
      started = true;
      root.dataset.started = "true";
      if (results.some(result => result.status === "rejected")) {
        loadStatus.textContent = "Use the video play controls or Replay all if a preview does not start.";
      }
      scheduleAutomatic();
    })().finally(() => { if (!started) startPromise = undefined; });
    return startPromise;
  }

  root.querySelector(".teaser-prev").addEventListener("click", () => goTo(target - 1, true));
  root.querySelector(".teaser-next").addEventListener("click", () => goTo(target + 1, true));
  root.addEventListener("keydown", event => {
    if (event.target.tagName === "VIDEO" || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
    event.preventDefault();
    goTo(target + (event.key === "ArrowRight" ? 1 : -1), true);
  });
  root.addEventListener("pointerenter", event => {
    if (event.pointerType === "mouse") { hovered = true; clearTimeout(automaticTimer); }
  });
  root.addEventListener("pointerleave", () => { hovered = false; scheduleAutomatic(); });
  root.addEventListener("focusin", event => {
    videoFocused = event.target.tagName === "VIDEO";
    if (videoFocused) clearTimeout(automaticTimer);
  });
  root.addEventListener("focusout", () => requestAnimationFrame(() => {
    videoFocused = videos.includes(document.activeElement);
    scheduleAutomatic();
  }));

  let swipe;
  viewport.addEventListener("touchstart", event => {
    const touch = event.changedTouches[0];
    const video = event.target.closest("video");
    swipe = video && touch.clientY > video.getBoundingClientRect().bottom - 45
      ? null : { x: touch.clientX, y: touch.clientY };
  }, { passive: true });
  viewport.addEventListener("touchend", event => {
    if (!swipe) return;
    const touch = event.changedTouches[0];
    const dx = touch.clientX - swipe.x;
    const dy = touch.clientY - swipe.y;
    if (Math.abs(dx) > 45 && Math.abs(dx) > Math.abs(dy)) goTo(target + (dx < 0 ? 1 : -1), true);
    swipe = null;
  }, { passive: true });

  toggle.addEventListener("click", () => {
    playbackIntent = !playbackIntent;
    automaticIntent = playbackIntent;
    updateToggle();
    if (!playbackIntent) {
      videos.forEach(video => video.pause());
      clearTimeout(automaticTimer);
    } else {
      if (started) playPreviews();
      else startTogether();
      scheduleAutomatic();
    }
  });
  root.querySelector(".teaser-replay").addEventListener("click", async () => {
    playbackIntent = true;
    automaticIntent = true;
    updateToggle();
    videos.forEach(video => video.pause());
    await Promise.all(videos.map(ready));
    videos.forEach(video => { if (video.readyState > 0) video.currentTime = 0; });
    await new Promise(requestAnimationFrame);
    if (!inView || document.hidden || !playbackIntent) return;
    const results = await playPreviews();
    loadStatus.textContent = results.some(result => result.status === "rejected")
      ? "A preview could not start. Try its individual play control." : "";
    started = true;
    root.dataset.started = "true";
    scheduleAutomatic();
  });

  new IntersectionObserver(entries => {
    inView = entries[0].isIntersecting;
    if (!inView) {
      clearTimeout(automaticTimer);
      videos.forEach(video => video.pause());
    } else if (playbackIntent) {
      if (started) playPreviews();
      else startTogether();
      scheduleAutomatic();
    }
  }, { threshold: 0.1 }).observe(root);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      clearTimeout(automaticTimer);
      videos.forEach(video => video.pause());
    } else if (inView && playbackIntent) {
      if (started) playPreviews();
      else startTogether();
      scheduleAutomatic();
    }
  });

  root.classList.add("is-ready");
  new ResizeObserver(layout).observe(viewport);
  layout();
})();
