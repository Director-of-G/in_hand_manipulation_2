"use strict";

(() => {
  const icons = {
    play: '<path d="m8 5 11 7-11 7z"/>',
    pause: '<path d="M8 5v14M16 5v14"/>',
    restart: '<path d="M4 11a8 8 0 1 1 2 7M4 4v7h7"/>'
  };
  const lazyVideos = new IntersectionObserver((entries) => {
    entries.forEach(({ isIntersecting, target }) => {
      if (isIntersecting && !target.closest("[hidden]")) loadVideo(target);
    });
  }, { rootMargin: "250px" });
  const visibleVideos = new Set();
  const resumeWhenVisible = new Set();
  const autoplayThreshold = 0.25;
  const autoplayVideos = new IntersectionObserver((entries) => {
    entries.forEach(({ target, isIntersecting, intersectionRatio }) => {
      if (isIntersecting && intersectionRatio >= autoplayThreshold && !target.closest("[hidden]")) {
        if (visibleVideos.has(target)) return;
        visibleVideos.add(target);
        if (document.hidden) resumeWhenVisible.add(target);
        else playVisibleVideo(target);
      } else if (visibleVideos.delete(target)) {
        resumeWhenVisible.delete(target);
        target.pause();
      }
    });
  }, { threshold: autoplayThreshold });

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function loadVideo(video) {
    if (!video.hasAttribute("src")) {
      video.src = video.dataset.src;
      video.load();
    }
    lazyVideos.unobserve(video);
  }

  function playVisibleVideo(video) {
    loadVideo(video);
    // Native controls remain available if the browser blocks autoplay.
    video.play().catch(() => {});
  }

  function deactivateVideos(root) {
    root.querySelectorAll("video[data-src]").forEach((video) => {
      lazyVideos.unobserve(video);
      autoplayVideos.unobserve(video);
      visibleVideos.delete(video);
      resumeWhenVisible.delete(video);
      video.pause();
    });
  }

  function refreshOverflow(root) {
    root.querySelectorAll(".video-scroller").forEach((scroller) => {
      if (scroller.closest("[hidden]")) return;
      const overflowing = scroller.scrollWidth > scroller.clientWidth + 2;
      scroller.nextElementSibling.classList.toggle("is-visible", overflowing);
      // A scrollable row can be reached and scrolled using the keyboard.
      scroller.tabIndex = overflowing ? 0 : -1;
    });
  }

  function activateVisibleVideos(root) {
    root.querySelectorAll("video[data-src]").forEach((video) => {
      if (video.closest("[hidden]")) return;
      if (!video.hasAttribute("src")) lazyVideos.observe(video);
      autoplayVideos.observe(video);
    });
    requestAnimationFrame(() => refreshOverflow(root));
  }

  // WAI-ARIA tabs with automatic activation and roving keyboard focus.
  function makeTabs(items, prefix, label, makePanel, secondary = false) {
    const root = element("div", secondary ? "tab-set secondary-tab-set" : "tab-set");
    const tabs = element("div", secondary ? "tabs sub-tabs" : "tabs");
    tabs.setAttribute("role", "tablist");
    tabs.setAttribute("aria-label", label);
    const panels = [];
    const buttons = [];
    root.append(tabs);

    function select(index, moveFocus = false) {
      panels.forEach((panel, i) => {
        if (i !== index) deactivateVideos(panel);
        panel.hidden = i !== index;
        buttons[i].setAttribute("aria-selected", String(i === index));
        buttons[i].tabIndex = i === index ? 0 : -1;
      });
      if (moveFocus) {
        buttons[index].focus({ preventScroll: true });
        const button = buttons[index];
        if (button.offsetLeft < tabs.scrollLeft || button.offsetLeft + button.offsetWidth > tabs.scrollLeft + tabs.clientWidth) {
          tabs.scrollTo({ left: button.offsetLeft - tabs.offsetLeft - 12, behavior: "auto" });
        }
      }
      activateVisibleVideos(panels[index]);
    }

    items.forEach((item, index) => {
      const id = `${prefix}-${item.id}`;
      const button = element("button", "tab", item.title);
      button.type = "button";
      button.id = `${id}-tab`;
      button.setAttribute("role", "tab");
      button.setAttribute("aria-controls", `${id}-panel`);
      button.setAttribute("aria-selected", String(index === 0));
      button.tabIndex = index === 0 ? 0 : -1;
      const panel = makePanel(item);
      panel.classList.add("tab-panel");
      panel.id = `${id}-panel`;
      panel.setAttribute("role", "tabpanel");
      panel.setAttribute("aria-labelledby", button.id);
      panel.hidden = index !== 0;
      button.addEventListener("click", () => select(index));
      button.addEventListener("keydown", (event) => {
        let next;
        if (event.key === "ArrowRight") next = (index + 1) % items.length;
        if (event.key === "ArrowLeft") next = (index - 1 + items.length) % items.length;
        if (event.key === "Home") next = 0;
        if (event.key === "End") next = items.length - 1;
        if (next !== undefined) {
          event.preventDefault();
          select(next, true);
        }
      });
      buttons.push(button);
      panels.push(panel);
      tabs.append(button);
      root.append(panel);
    });
    return root;
  }

  function controlButton(label, icon, handler, primary = false) {
    const button = element("button", `control-button${primary ? " primary" : ""}`);
    button.type = "button";
    button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${icons[icon]}</svg>`;
    button.append(document.createTextNode(label));
    button.addEventListener("click", handler);
    return button;
  }

  function experimentPanel(experiment) {
    const panel = element("div", "experiment-panel");
    panel.append(
      element("h4", "task-heading", experiment.title),
      element("p", "task-description", experiment.description)
    );
    const scroller = element("div", "video-scroller");
    scroller.setAttribute("role", "region");
    scroller.setAttribute("aria-label", `${experiment.title} videos`);
    const row = element("div", `video-row${experiment.videos.length === 1 ? " single-video" : ""}`);
    row.style.setProperty("--video-count", experiment.videos.length);
    row.style.setProperty("--video-ratio", experiment.ratio);
    const [ratioWidth, ratioHeight] = experiment.ratio.split("/").map(Number);
    const videoWidthLimit = 450 * ratioWidth / ratioHeight;
    const visibleCount = Math.min(experiment.videos.length, 3);
    // Limit portrait rows by their natural proportions as well as card count.
    scroller.style.maxWidth = `${experiment.videos.length === 1
      ? Math.min(780, videoWidthLimit)
      : videoWidthLimit * visibleCount + 18 * (visibleCount - 1)}px`;
    row.style.setProperty("--video-width-limit", `${videoWidthLimit}px`);
    const videos = experiment.videos.map((item, index) => {
      const card = element("figure", "video-card");
      const frame = element("div", "video-frame");
      const video = document.createElement("video");
      video.controls = true;
      video.muted = true;
      video.defaultMuted = true;
      video.loop = true;
      video.playsInline = true;
      video.preload = "metadata";
      video.dataset.src = item.src;
      video.poster = item.poster;
      video.setAttribute("aria-label", `${experiment.title}${item.caption ? `, ${item.caption}` : ""}${item.object ? `, ${item.object}` : ""}`);
      video.append(document.createTextNode("Your browser does not support HTML video."));
      video.addEventListener("error", () => {
        if (frame.querySelector(".video-error")) return;
        const error = element("div", "video-error");
        const message = element("p", "", "This video could not be loaded. ");
        const link = element("a", "", "Open video");
        link.href = item.src;
        link.target = "_blank";
        link.rel = "noopener";
        message.append(link);
        error.append(message);
        frame.append(error);
      });
      frame.append(video);
      card.append(frame);
      if (item.caption) {
        const caption = element("figcaption", "", item.caption);
        if (item.object) caption.append(element("span", "object-name", item.object));
        card.append(caption);
      }
      row.append(card);
      return video;
    });
    scroller.append(row);
    const scrollHint = element("p", "scroll-hint", "Scroll to view all trials →");
    panel.append(scroller, scrollHint);

    const toolbar = element("div", "playback-toolbar");
    toolbar.setAttribute("role", "group");
    toolbar.setAttribute("aria-label", `${experiment.title} playback controls`);
    const buttons = element("div", "playback-buttons");
    const status = element("p", "playback-status");
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    // Calls to play() run directly inside the click, preserving user activation.
    buttons.append(
      controlButton("Play all", "play", async () => {
        const results = await Promise.allSettled(videos.map((video) => {
          loadVideo(video);
          return video.play();
        }));
        status.textContent = results.some((result) => result.status === "rejected")
          ? "Some videos could not start. Use their individual play controls to retry."
          : "";
      }, true),
      controlButton("Pause all", "pause", () => {
        videos.forEach((video) => video.pause());
        status.textContent = "";
      }),
      controlButton("Restart", "restart", () => {
        videos.forEach((video) => {
          if (video.readyState > 0) video.currentTime = 0;
        });
        status.textContent = "";
      })
    );
    const options = element("div", "playback-options");
    const speedLabel = element("label", "speed-label", "Speed");
    const speed = element("select", "speed-select");
    speed.setAttribute("aria-label", `${experiment.title} playback speed`);
    [0.25, 0.5, 1, 1.5, 2].forEach((value) => {
      const option = element("option", "", `${value}×`);
      option.value = value;
      option.selected = value === 1;
      speed.append(option);
    });
    speed.addEventListener("change", () => videos.forEach((video) => {
      video.defaultPlaybackRate = Number(speed.value);
      video.playbackRate = Number(speed.value);
    }));
    speedLabel.append(speed);
    const loopLabel = element("label", "loop-label");
    const loop = document.createElement("input");
    loop.type = "checkbox";
    loop.checked = true;
    loop.addEventListener("change", () => videos.forEach((video) => { video.loop = loop.checked; }));
    loopLabel.append(loop, document.createTextNode("Loop"));
    options.append(speedLabel, loopLabel);
    toolbar.append(buttons, options);
    panel.append(toolbar, status);
    return panel;
  }

  function simulationPanel(benchmark) {
    const panel = element("div", "benchmark-panel");
    const frame = element("div", "benchmark-video video-frame");
    const video = document.createElement("video");
    video.controls = true;
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    video.preload = "metadata";
    video.width = 1280;
    video.height = 720;
    video.dataset.src = benchmark.src;
    video.poster = benchmark.poster;
    video.setAttribute("aria-label", `Simulation benchmark: ${benchmark.title}`);
    video.append(document.createTextNode("Your browser does not support HTML video."));
    video.addEventListener("error", () => {
      if (frame.querySelector(".video-error")) return;
      const error = element("div", "video-error");
      const message = element("p", "", "This video could not be loaded. ");
      const link = element("a", "", "Open video");
      link.href = benchmark.src;
      link.target = "_blank";
      link.rel = "noopener";
      message.append(link);
      error.append(message);
      frame.append(error);
    });
    frame.append(video);
    panel.append(frame);
    if (benchmark.conclusionsHtml) {
      const conclusions = element("section", "benchmark-conclusions");
      const heading = element("h3", "", "Conclusions");
      heading.id = `conclusions-${benchmark.id}`;
      conclusions.setAttribute("aria-labelledby", heading.id);
      const text = element("div", "conclusions-text");
      // Authored local markup preserves the emphasis in the supplied images.
      text.innerHTML = benchmark.conclusionsHtml;
      conclusions.append(heading, text);
      panel.append(conclusions);
    }
    return panel;
  }

  const simulationRoot = document.getElementById("simulation-benchmarks");
  simulationRoot.append(makeTabs(window.simulationCatalog, "simulation", "Simulation benchmark categories", (category) =>
    makeTabs(category.benchmarks, `simulation-${category.id}`, `${category.title} videos`, simulationPanel, true)
  ));

  const methodRoot = document.getElementById("method-figures");
  const methodFigures = Array.from(methodRoot.children, (panel) => ({
    id: panel.dataset.methodFigure,
    title: panel.dataset.title,
    panel
  }));
  methodRoot.replaceChildren(makeTabs(methodFigures, "method", "Method figures", (item) => {
    item.panel.tabIndex = 0;
    return item.panel;
  }));

  const environmentRoot = document.getElementById("environment-experiments");
  const prehensileRoot = document.getElementById("prehensile-experiments");
  environmentRoot.append(makeTabs(window.experimentCatalog.environment, "environment", "Environment-constrained experiments", experimentPanel));
  prehensileRoot.append(makeTabs(window.experimentCatalog.prehensile, "prehensile", "Prehensile manipulation types", (category) =>
    category.experiments
      ? makeTabs(category.experiments, category.id, `${category.title} experiments`, experimentPanel, true)
      : experimentPanel(category)
  ));
  activateVisibleVideos(document);
  new ResizeObserver(() => refreshOverflow(document)).observe(document.body);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      document.querySelectorAll("video[data-src]").forEach((video) => {
        if (visibleVideos.has(video) && !video.paused) resumeWhenVisible.add(video);
        video.pause();
      });
    } else {
      resumeWhenVisible.forEach((video) => {
        if (visibleVideos.has(video) && !video.closest("[hidden]")) playVisibleVideo(video);
      });
      resumeWhenVisible.clear();
    }
  });
})();
