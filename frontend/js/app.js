import { ApiClient } from "./api.js?v=7";
import { resolvePosterUrl, generateFallbackPoster } from "./posters.js?v=7";
import {
  renderRatingDistributionChart,
  renderGenreRatingsChart,
  renderBayesianFactorsChart,
  renderRankingComparisonChart,
  refreshAllChartThemes,
  resizeAllCharts,
} from "./charts.js?v=7";
import {
  AVATAR_COLORS,
  ERA_LABELS,
  listProfiles,
  getProfile,
  getProfileById,
  switchProfile,
  createProfile,
  updateProfilePreferences,
  deleteProfile,
  getProfileTastePayload,
  setProfileName,
  resetProfile,
  loadDemoProfile,
  isInWatchlist,
  isWatched,
  getReaction,
  toggleWatchlist,
  toggleWatched,
  toggleLike,
  toggleDislike,
  getLibraryCounts,
  getLibraryMovies,
  getTopAffinityGenres,
  getProfileInitials,
} from "./profile.js?v=7";

const ICONS = {
  bookmark: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M6 4h12a1 1 0 011 1v15l-7-4-7 4V5a1 1 0 011-1z"/></svg>`,
  bookmarkFilled: `<svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M6 3h12a2 2 0 012 2v16l-8-4.5L4 21V5a2 2 0 012-2z"/></svg>`,
  check: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M20 6L9 17l-5-5"/></svg>`,
  thumbUp: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M7 10v12M15 5.88L14 10h5.83a2 2 0 011.92 2.56l-2.33 8A2 2 0 0117.5 22H4a2 2 0 01-2-2v-8a2 2 0 012-2h2.76a2 2 0 001.79-1.11L12 2a3.13 3.13 0 013 3.88z"/></svg>`,
  thumbDown: `<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M17 14V2M9 18.12L10 14H4.17a2 2 0 01-1.92-2.56l2.33-8A2 2 0 016.5 2H20a2 2 0 012 2v8a2 2 0 01-2 2h-2.76a2 2 0 00-1.79 1.11L12 22a3.13 3.13 0 01-3-3.88z"/></svg>`,
  chevronLeft: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 18l-6-6 6-6"/></svg>`,
  chevronRight: `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18l6-6-6-6"/></svg>`,
};

const HERO_GENRE_TINTS = {
  "Sci-Fi": ["rgba(10, 132, 255, 0.25)", "rgba(56, 189, 248, 0.14)"],
  "Science Fiction": ["rgba(10, 132, 255, 0.25)", "rgba(56, 189, 248, 0.14)"],
  "Action": ["rgba(239, 68, 68, 0.24)", "rgba(249, 115, 22, 0.14)"],
  "Drama": ["rgba(99, 102, 241, 0.24)", "rgba(168, 85, 247, 0.14)"],
  "Crime": ["rgba(245, 158, 11, 0.22)", "rgba(100, 116, 139, 0.14)"],
  "Animation": ["rgba(16, 185, 129, 0.24)", "rgba(124, 58, 237, 0.14)"],
  "Adventure": ["rgba(5, 150, 105, 0.24)", "rgba(52, 211, 153, 0.14)"],
  "Thriller": ["rgba(220, 38, 38, 0.22)", "rgba(124, 58, 237, 0.14)"],
  "Mystery": ["rgba(139, 92, 246, 0.24)", "rgba(59, 130, 246, 0.14)"],
  "Comedy": ["rgba(234, 179, 8, 0.22)", "rgba(249, 115, 22, 0.12)"],
  "Romance": ["rgba(236, 72, 153, 0.22)", "rgba(168, 85, 247, 0.12)"],
  "Family": ["rgba(37, 99, 235, 0.22)", "rgba(52, 211, 153, 0.14)"],
  "History": ["rgba(180, 83, 9, 0.22)", "rgba(245, 158, 11, 0.12)"],
  "Music": ["rgba(168, 85, 247, 0.24)", "rgba(236, 72, 153, 0.14)"],
  "Western": ["rgba(194, 65, 12, 0.24)", "rgba(251, 146, 60, 0.12)"],
};

const state = {
  movies: [],
  genres: [],
  selectedGenres: ["Science Fiction", "Action", "Thriller"],
  selectedMovieId: null,
  eraPreference: "modern_2000",
  strategy: "knn_cosine",
  topK: 10,
  hideWatched: false,
  compareMode: false,
  heroSlides: [],
  heroIndex: 0,
  heroTimer: null,
  heroPaused: false,
  activeView: "discover",
  libraryTab: "watchlist",
  catalog: {
    q: "",
    genre: "Todos",
    sort: "popular_desc",
    watchFilter: "all",
    page: 1,
    pageSize: 30,
    totalPages: 1,
  },
  probSummary: null,
  lastBayesResult: null,
  mlEval: null,
  modalMovie: null,
  loadedTabs: {
    discover: true,
    catalog: false,
    library: false,
    probabilistic: false,
    ml: false,
    governance: false,
  },
};

let _scrollObserver = null;
const _livePosterCache = new Map();
const _posterInFlightMap = new Map();
const _posterQueue = [];
let _posterActiveCount = 0;

const _synopsisTranslationCache = new Map();
const _translatedViewState = { hero: false, modal: false };

function getTranslationKey(movie) {
  if (!movie) return "";
  return `${movie.movieId || ""}|${String(movie.synopsis || "").slice(0, 80)}`;
}

function syncTranslateButton(btnEl, synopsisEl, movie, slotKey, fallbackText) {
  if (!synopsisEl) return;
  const rawSynopsis = String(movie?.synopsis || "").trim();
  if (!rawSynopsis) {
    synopsisEl.textContent = fallbackText;
    if (btnEl) btnEl.hidden = true;
    return;
  }

  const tKey = getTranslationKey(movie);
  const showSpanish = Boolean(_translatedViewState[slotKey] && _synopsisTranslationCache.has(tKey));
  synopsisEl.textContent = showSpanish ? _synopsisTranslationCache.get(tKey) : rawSynopsis;

  if (!btnEl) return;
  btnEl.hidden = false;
  btnEl.disabled = false;
  btnEl.classList.remove("is-loading");
  btnEl.classList.toggle("is-translated", showSpanish);
  const labelEl = btnEl.querySelector("span");
  if (labelEl) {
    labelEl.textContent = showSpanish ? "Ver original (EN)" : "Traducir al español";
  }
}

async function toggleSynopsisTranslation(btnEl, synopsisEl, movie, slotKey, getCurrentMovieFn) {
  if (!movie?.synopsis || !btnEl || !synopsisEl) return;
  const tKey = getTranslationKey(movie);

  if (_translatedViewState[slotKey]) {
    _translatedViewState[slotKey] = false;
    syncTranslateButton(btnEl, synopsisEl, movie, slotKey, movie.synopsis);
    return;
  }

  if (_synopsisTranslationCache.has(tKey)) {
    _translatedViewState[slotKey] = true;
    syncTranslateButton(btnEl, synopsisEl, movie, slotKey, movie.synopsis);
    return;
  }

  btnEl.disabled = true;
  btnEl.classList.add("is-loading");
  const labelEl = btnEl.querySelector("span");
  if (labelEl) labelEl.textContent = "Traduciendo...";

  try {
    const res = await ApiClient.translateText(movie.synopsis, "en", "es");
    const activeMovie = getCurrentMovieFn ? getCurrentMovieFn() : movie;
    if (!activeMovie || getTranslationKey(activeMovie) !== tKey) {
      return;
    }

    if (res?.ok && res.translated_text) {
      _synopsisTranslationCache.set(tKey, res.translated_text);
      _translatedViewState[slotKey] = true;
      syncTranslateButton(btnEl, synopsisEl, activeMovie, slotKey, activeMovie.synopsis);
    } else {
      syncTranslateButton(btnEl, synopsisEl, activeMovie, slotKey, activeMovie.synopsis);
      showToast("No se pudo traducir la sinopsis en este momento");
    }
  } catch {
    const activeMovie = getCurrentMovieFn ? getCurrentMovieFn() : movie;
    if (activeMovie && getTranslationKey(activeMovie) === tKey) {
      syncTranslateButton(btnEl, synopsisEl, activeMovie, slotKey, activeMovie.synopsis);
    }
    showToast("Error de conexión al traducir la sinopsis");
  }
}

function getPosterKey(movie) {
  return `${movie?.imdbId || movie?.tmdbId || ""}|${String(movie?.title || "").toLowerCase()}|${movie?.year || ""}`;
}

function applyResolvedPoster(imgEl, posterKey, movie, url) {
  if (!url) return;
  movie.poster_url = url;
  const preload = new Image();
  preload.onload = () => {
    if (imgEl.isConnected && imgEl.dataset.posterKey === posterKey) {
      imgEl.onerror = null;
      imgEl.src = url;
    }
  };
  preload.src = url;
}

function enqueuePosterRecovery(movie, imgEl, posterKey) {
  if (!movie || !movie.title || !imgEl) return;

  if (_livePosterCache.has(posterKey)) {
    const cachedUrl = _livePosterCache.get(posterKey);
    if (cachedUrl) {
      applyResolvedPoster(imgEl, posterKey, movie, cachedUrl);
    }
    return;
  }

  if (_posterInFlightMap.has(posterKey)) {
    _posterInFlightMap.get(posterKey).then((url) => {
      if (url) applyResolvedPoster(imgEl, posterKey, movie, url);
    });
    return;
  }

  _posterQueue.push({ posterKey, movie, imgEl });
  drainPosterQueue();
}

function drainPosterQueue() {
  while (_posterActiveCount < 6 && _posterQueue.length > 0) {
    const job = _posterQueue.shift();
    if (_livePosterCache.has(job.posterKey)) {
      const cached = _livePosterCache.get(job.posterKey);
      if (cached) applyResolvedPoster(job.imgEl, job.posterKey, job.movie, cached);
      continue;
    }
    if (_posterInFlightMap.has(job.posterKey)) {
      _posterInFlightMap.get(job.posterKey).then((url) => {
        if (url) applyResolvedPoster(job.imgEl, job.posterKey, job.movie, url);
      });
      continue;
    }

    _posterActiveCount += 1;
    const reqPromise = ApiClient.resolvePoster({
      tmdbId: job.movie.tmdbId || null,
      imdbId: job.movie.imdbId || null,
      title: job.movie.title,
      year: job.movie.year || null,
    })
      .then((res) => {
        const url = res?.poster_url || null;
        _livePosterCache.set(job.posterKey, url);
        return url;
      })
      .catch(() => {
        _livePosterCache.set(job.posterKey, null);
        return null;
      })
      .finally(() => {
        _posterInFlightMap.delete(job.posterKey);
        _posterActiveCount -= 1;
        drainPosterQueue();
      });

    _posterInFlightMap.set(job.posterKey, reqPromise);
    reqPromise.then((url) => {
      if (url) applyResolvedPoster(job.imgEl, job.posterKey, job.movie, url);
    });
  }
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function bindMoviePoster(imgEl, movie) {
  if (!imgEl || !movie) return;
  const posterKey = getPosterKey(movie);
  const fallbackSrc = generateFallbackPoster(movie);
  imgEl.dataset.posterKey = posterKey;

  const cachedLive = _livePosterCache.get(posterKey);
  if (cachedLive) {
    imgEl.onerror = () => {
      imgEl.onerror = null;
      imgEl.src = fallbackSrc;
    };
    imgEl.src = cachedLive;
    return;
  }

  if (!movie.poster_url) {
    imgEl.onerror = null;
    imgEl.src = fallbackSrc;
    enqueuePosterRecovery(movie, imgEl, posterKey);
    return;
  }

  const candidateSrc = resolvePosterUrl(movie);
  imgEl.onerror = () => {
    imgEl.onerror = null;
    imgEl.src = fallbackSrc;
    enqueuePosterRecovery(movie, imgEl, posterKey);
  };
  imgEl.src = candidateSrc;
}

function triggerPopBounce(el) {
  if (!el) return;
  el.classList.remove("pop-bounce");
  void el.offsetWidth;
  el.classList.add("pop-bounce");
}

function showToast(message) {
  const stack = document.getElementById("toastStack");
  if (!stack) return;
  const pill = document.createElement("div");
  pill.className = "toast-pill";
  pill.textContent = message;
  stack.appendChild(pill);
  setTimeout(() => {
    pill.style.opacity = "0";
    pill.style.transform = "translateY(8px)";
    pill.style.transition = "opacity 0.2s ease, transform 0.2s ease";
    setTimeout(() => pill.remove(), 220);
  }, 2300);
}

function animateNumber(el, target, formatter, duration = 450) {
  if (!el) return;
  if (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
    el.textContent = formatter(target);
    return;
  }
  const start = performance.now();
  function frame(now) {
    const t = Math.min(1, (now - start) / duration);
    const eased = 1 - Math.pow(1 - t, 3);
    el.textContent = formatter(target * eased);
    if (t < 1) {
      requestAnimationFrame(frame);
    } else {
      el.textContent = formatter(target);
    }
  }
  requestAnimationFrame(frame);
}

function observeScrollReveals() {
  const targets = document.querySelectorAll(".reveal-on-scroll");
  if (!targets.length) return;

  if (!("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("is-visible"));
    return;
  }

  if (!_scrollObserver) {
    _scrollObserver = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            _scrollObserver.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.08, rootMargin: "0px 0px -24px 0px" }
    );
  }

  targets.forEach((el) => {
    if (!el.classList.contains("is-visible")) {
      _scrollObserver.observe(el);
    }
  });
}

function attachPosterTilt(card) {
  const canTilt =
    window.matchMedia &&
    window.matchMedia("(hover: hover) and (pointer: fine)").matches &&
    !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!canTilt) return;

  let rafId = null;
  card.addEventListener("pointermove", (e) => {
    if (rafId) cancelAnimationFrame(rafId);
    rafId = requestAnimationFrame(() => {
      const rect = card.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const x = (e.clientX - rect.left) / rect.width - 0.5;
      const y = (e.clientY - rect.top) / rect.height - 0.5;
      card.classList.add("is-tilting");
      card.style.transform = `perspective(900px) rotateX(${(-y * 5.5).toFixed(2)}deg) rotateY(${(x * 5.5).toFixed(2)}deg) translateY(-6px)`;
    });
  });

  card.addEventListener("pointerleave", () => {
    if (rafId) cancelAnimationFrame(rafId);
    card.classList.remove("is-tilting");
    card.style.transform = "";
  });
}

/* ---------- Theme Management (Dark / Light) ---------- */
function initTheme() {
  const saved = localStorage.getItem("cineplus_theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const theme = saved || (prefersDark ? "dark" : "light");
  applyTheme(theme);

  document.getElementById("themeToggle")?.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("cineplus_theme", next);
    refreshAllChartThemes(state);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const btn = document.getElementById("themeToggle");
  if (btn) {
    btn.title = theme === "dark" ? "Cambiar a modo claro" : "Cambiar a modo oscuro";
  }
}

/* ---------- Navigation Tabs + Liquid Sliding Indicator ---------- */
function updateNavIndicator(activeTab) {
  const indicator = document.getElementById("navIndicator");
  if (!indicator || !activeTab) return;
  indicator.style.width = `${activeTab.offsetWidth}px`;
  indicator.style.transform = `translateX(${activeTab.offsetLeft}px)`;
}

async function switchToView(target) {
  const tabs = document.querySelectorAll(".nav-tab");
  const views = document.querySelectorAll(".view-section");
  const targetTab = document.querySelector(`.nav-tab[data-view="${target}"]`);
  if (!targetTab) return;

  state.activeView = target;
  tabs.forEach((t) => {
    const isTarget = t === targetTab;
    t.classList.toggle("active", isTarget);
    t.setAttribute("aria-selected", isTarget ? "true" : "false");
  });
  views.forEach((v) => v.classList.toggle("active", v.id === `view-${target}`));
  requestAnimationFrame(() => updateNavIndicator(targetTab));

  if (target === "catalog") {
    if (!state.loadedTabs.catalog) {
      state.loadedTabs.catalog = true;
      await initCatalogView();
    }
  } else if (target === "library") {
    if (!state.loadedTabs.library) {
      state.loadedTabs.library = true;
      initLibraryControls();
    }
    renderLibraryView();
  } else if (target === "probabilistic" && !state.loadedTabs.probabilistic) {
    state.loadedTabs.probabilistic = true;
    await initProbabilistic();
  } else if (target === "ml" && !state.loadedTabs.ml) {
    state.loadedTabs.ml = true;
    await initMLView();
  } else if (target === "governance" && !state.loadedTabs.governance) {
    state.loadedTabs.governance = true;
    await loadHealth();
  }

  requestAnimationFrame(() => resizeAllCharts());
}

function initTabs() {
  const syncActiveIndicator = () => {
    updateNavIndicator(document.querySelector(".nav-tab.active"));
  };

  requestAnimationFrame(syncActiveIndicator);
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(syncActiveIndicator);
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(syncActiveIndicator, 80);
  });

  document.querySelectorAll(".nav-tab").forEach((tab) => {
    tab.addEventListener("click", () => switchToView(tab.dataset.view));
  });

  document.getElementById("brandHomeLink")?.addEventListener("click", (e) => {
    e.preventDefault();
    switchToView("discover");
  });

  initProfileDropdown();
}

/* ---------- Profile Switcher Dropdown & Active Profile Switching ---------- */
function closeProfileDropdown() {
  const btn = document.getElementById("profileNavBtn");
  const dd = document.getElementById("profileDropdown");
  if (dd) dd.hidden = true;
  if (btn) btn.setAttribute("aria-expanded", "false");
}

function renderProfileDropdownList() {
  const listEl = document.getElementById("profileDropdownList");
  if (!listEl) return;
  const profiles = listProfiles();
  const active = getProfile();

  listEl.innerHTML = "";
  profiles.forEach((p) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `profile-dd-item ${p.id === active.id ? "active" : ""}`;
    const eraLabel = ERA_LABELS[p.eraPreference] || "Modernas";
    const genresTxt = (p.favoriteGenres || []).slice(0, 2).join(", ") || "Personalizado";
    btn.innerHTML = `
      <span class="profile-avatar-sm" style="background:${escapeHtml(p.avatarColor || "#0a84ff")};">${escapeHtml(getProfileInitials(p.name))}</span>
      <div class="profile-dd-meta">
        <div class="profile-dd-name">${escapeHtml(p.name)}</div>
        <div class="profile-dd-sub">${escapeHtml(genresTxt)} · ${escapeHtml(eraLabel)}</div>
      </div>
      ${p.id === active.id ? `<span class="badge badge-blue">Activo</span>` : ""}
    `;
    btn.addEventListener("click", async () => {
      closeProfileDropdown();
      if (p.id !== active.id) {
        await activateProfileById(p.id);
      }
    });
    listEl.appendChild(btn);
  });
}

async function activateProfileById(profileId) {
  const switched = switchProfile(profileId);
  if (!switched) return;

  state.selectedMovieId = null;
  const searchInput = document.getElementById("movieSearchInput");
  const clearBtn = document.getElementById("clearSearchBtn");
  if (searchInput) searchInput.value = "";
  if (clearBtn) clearBtn.hidden = true;

  const taste = getProfileTastePayload(switched, state.movies);
  state.selectedGenres = taste.favorite_genres.filter((g) => state.genres.includes(g));
  if (!state.selectedGenres.length && state.genres.length) {
    state.selectedGenres = ["Science Fiction", "Action"].filter((g) => state.genres.includes(g));
  }
  state.eraPreference = taste.era_preference || "modern_2000";

  syncEraSegmentUI();
  renderGenreChips();
  updateActiveFiltersBadge();
  syncAllProfileUI(false);

  if (!switched.likes.length && !switched.favoriteGenres.length) {
    const fallbackSeed = state.movies.find((m) => m.title.toLowerCase() === "interstellar") || state.movies[0];
    state.selectedMovieId = fallbackSeed ? Number(fallbackSeed.movieId) : null;
  }

  await runRecommendations();
  showToast(`Perfil activo: ${switched.name}`);
}

function initProfileDropdown() {
  const btn = document.getElementById("profileNavBtn");
  const dd = document.getElementById("profileDropdown");
  if (!btn || !dd) return;

  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    const isOpening = dd.hidden;
    if (isOpening) {
      renderProfileDropdownList();
    }
    dd.hidden = !isOpening;
    btn.setAttribute("aria-expanded", isOpening ? "true" : "false");
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".profile-menu-wrap")) {
      closeProfileDropdown();
    }
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeProfileDropdown();
  });

  document.getElementById("ddCreateProfileBtn")?.addEventListener("click", () => {
    closeProfileDropdown();
    openCreateProfileModal();
  });

  document.getElementById("ddCompareProfilesBtn")?.addEventListener("click", () => {
    closeProfileDropdown();
    openCompareProfilesModal();
  });

  document.getElementById("ddOpenLibraryBtn")?.addEventListener("click", () => {
    closeProfileDropdown();
    switchToView("library");
  });
}

/* ---------- Global Profile Sync & Action Handlers ---------- */
function syncHeaderProfile() {
  const profile = getProfile();
  const counts = getLibraryCounts();
  const initials = getProfileInitials(profile.name);

  const navInitials = document.getElementById("navAvatarInitials");
  const navName = document.getElementById("navProfileName");
  const tabBadge = document.getElementById("libraryTabBadge");

  if (navInitials) {
    navInitials.textContent = initials;
    navInitials.style.background = profile.avatarColor || "#0a84ff";
  }
  if (navName) navName.textContent = profile.name;
  if (tabBadge) {
    tabBadge.textContent = String(counts.total);
    tabBadge.hidden = counts.total === 0;
  }
  renderProfileDropdownList();
}

function handleMovieAction(actionType, movie, sourceButtonEl = null) {
  if (!movie) return;
  if (actionType === "watchlist") {
    const { active } = toggleWatchlist(movie);
    showToast(active ? `Añadida a Mi Lista: ${movie.title}` : `Quitada de Mi Lista: ${movie.title}`);
  } else if (actionType === "watched") {
    const { active } = toggleWatched(movie);
    showToast(active ? `Marcada como vista: ${movie.title}` : `Desmarcada como vista: ${movie.title}`);
  } else if (actionType === "like") {
    const { active } = toggleLike(movie);
    showToast(active ? `Te gustó ${movie.title} · Afinidad actualizada` : `Reacción retirada: ${movie.title}`);
  } else if (actionType === "dislike") {
    const { active } = toggleDislike(movie);
    showToast(active ? `Marcada como No me gusta: ${movie.title}` : `Reacción retirada: ${movie.title}`);
  }

  triggerPopBounce(sourceButtonEl);
  syncAllProfileUI(
    (actionType === "watched" && state.hideWatched) ||
      actionType === "dislike" ||
      (actionType === "like" && state.selectedMovieId === null)
  );
}

function syncCardElementState(cardEl, movieId) {
  const inWatch = isInWatchlist(movieId);
  const watched = isWatched(movieId);
  const reaction = getReaction(movieId);

  const watchBtn = cardEl.querySelector('[data-action="watchlist"]');
  const watchedBtn = cardEl.querySelector('[data-action="watched"]');
  const likeBtn = cardEl.querySelector('[data-action="like"]');
  const dislikeBtn = cardEl.querySelector('[data-action="dislike"]');
  const ribbon = cardEl.querySelector(".watched-ribbon");

  if (watchBtn) {
    watchBtn.classList.toggle("is-watchlist", inWatch);
    watchBtn.innerHTML = inWatch ? ICONS.bookmarkFilled : ICONS.bookmark;
    watchBtn.title = inWatch ? "Quitar de Mi Lista" : "Guardar para ver más tarde";
  }
  if (watchedBtn) {
    watchedBtn.classList.toggle("is-watched", watched);
    watchedBtn.title = watched ? "Marcar como no vista" : "Marcar como vista";
  }
  if (likeBtn) {
    likeBtn.classList.toggle("is-liked", reaction === "like");
  }
  if (dislikeBtn) {
    dislikeBtn.classList.toggle("is-disliked", reaction === "dislike");
  }
  if (ribbon) {
    ribbon.hidden = !watched;
  }
}

function syncAllProfileUI(shouldRefreshRecs = false) {
  syncHeaderProfile();
  renderCurrentHeroSlide(false);
  if (state.modalMovie) {
    syncModalActions(state.modalMovie);
  }
  document.querySelectorAll("[data-movie-card-id]").forEach((card) => {
    syncCardElementState(card, Number(card.dataset.movieCardId));
  });
  renderDiscoveryShelves();

  if (state.loadedTabs.library) {
    renderLibraryView();
  }
  if (state.activeView === "catalog" && state.catalog.watchFilter !== "all") {
    loadCatalogPage(state.catalog.page);
  }
  if (shouldRefreshRecs) {
    runRecommendations();
  }
}

/* ---------- Google TV Hero Carousel + Ambient Color Morphing ---------- */
function buildHeroSlides(movies, seedMovieId) {
  if (!movies.length) return [];
  const preferredTitles = [
    "Interstellar",
    "Dune",
    "Baby Driver",
    "Inception",
    "Oppenheimer",
    "Spider-Man: Into the Spider-Verse",
    "The Dark Knight",
  ];
  const slides = [];

  if (seedMovieId) {
    const seed = movies.find((m) => Number(m.movieId) === Number(seedMovieId));
    if (seed) slides.push(seed);
  }

  preferredTitles.forEach((title) => {
    const match = movies.find((m) => m.title.toLowerCase() === title.toLowerCase());
    if (match && !slides.some((s) => s.movieId === match.movieId)) {
      slides.push(match);
    }
  });

  movies.forEach((m) => {
    if (slides.length < 5 && !slides.some((s) => s.movieId === m.movieId)) {
      slides.push(m);
    }
  });

  return slides.slice(0, 5);
}

function renderHeroDots() {
  const dotsWrap = document.getElementById("heroDots");
  if (!dotsWrap) return;
  dotsWrap.innerHTML = "";
  state.heroSlides.forEach((slide, idx) => {
    const dot = document.createElement("button");
    dot.type = "button";
    dot.className = `hero-dot ${idx === state.heroIndex ? "active" : ""}`;
    dot.setAttribute("aria-label", `Ver ${slide.title}`);
    dot.addEventListener("click", () => {
      state.heroIndex = idx;
      renderCurrentHeroSlide(true);
      renderHeroDots();
    });
    dotsWrap.appendChild(dot);
  });
}

function renderCurrentHeroSlide(animate = false) {
  const movie = state.heroSlides[state.heroIndex];
  if (!movie) return;

  const carouselEl = document.getElementById("heroCarousel");
  const stageEl = document.getElementById("heroStage");
  if (carouselEl) {
    const primaryGenre = (movie.genres && movie.genres[0]) || "Sci-Fi";
    const [tintA, tintB] = HERO_GENRE_TINTS[primaryGenre] || ["rgba(10, 132, 255, 0.22)", "rgba(94, 92, 230, 0.14)"];
    carouselEl.style.setProperty("--hero-tint-a", tintA);
    carouselEl.style.setProperty("--hero-tint-b", tintB);
  }
  if (animate && stageEl) {
    stageEl.classList.remove("is-switching");
    void stageEl.offsetWidth;
    stageEl.classList.add("is-switching");
  }

  const posterEl = document.getElementById("heroPoster");
  const badgeEl = document.getElementById("heroBadge");
  const watchedBadgeEl = document.getElementById("heroWatchedBadge");
  const titleEl = document.getElementById("heroTitle");
  const metaEl = document.getElementById("heroMeta");
  const synEl = document.getElementById("heroSynopsis");
  const genresEl = document.getElementById("heroGenres");

  if (posterEl) {
    bindMoviePoster(posterEl, movie);
  }

  const isSeed = Number(movie.movieId) === Number(state.selectedMovieId);
  if (badgeEl) {
    badgeEl.textContent = isSeed ? "Película Base Activa" : `Destacada #${state.heroIndex + 1} · Cine Plus`;
  }
  if (watchedBadgeEl) {
    watchedBadgeEl.hidden = !isWatched(movie.movieId);
  }
  if (titleEl) titleEl.textContent = movie.title;
  if (metaEl) {
    metaEl.innerHTML = `
      <span>${movie.year}</span>
      <span>·</span>
      <span class="star-rating">★ ${Number(movie.avg_rating).toFixed(2)}</span>
      <span>·</span>
      <span>${Number(movie.vote_count).toLocaleString()} reseñas</span>
    `;
  }
  if (animate) {
    _translatedViewState.hero = false;
  }
  const translateBtn = document.getElementById("heroBtnTranslate");
  syncTranslateButton(
    translateBtn,
    synEl,
    movie,
    "hero",
    "Explora recomendaciones similares basadas en vectores de contenido y afinidad."
  );
  if (genresEl) {
    genresEl.innerHTML = (movie.genres || [])
      .map((g) => `<span class="badge badge-blue">${escapeHtml(g)}</span>`)
      .join("");
  }

  const watchBtn = document.getElementById("heroBtnWatchlist");
  const watchedBtn = document.getElementById("heroBtnWatched");
  const likeBtn = document.getElementById("heroBtnLike");
  const dislikeBtn = document.getElementById("heroBtnDislike");

  const inWatch = isInWatchlist(movie.movieId);
  const watched = isWatched(movie.movieId);
  const reaction = getReaction(movie.movieId);

  if (watchBtn) {
    watchBtn.classList.toggle("is-watchlist", inWatch);
    watchBtn.innerHTML = `${inWatch ? ICONS.bookmarkFilled : ICONS.bookmark}<span>${inWatch ? "En Mi Lista" : "Mi Lista"}</span>`;
  }
  if (watchedBtn) {
    watchedBtn.classList.toggle("is-watched", watched);
    watchedBtn.innerHTML = `${ICONS.check}<span>${watched ? "Vista" : "Ya la vi"}</span>`;
  }
  likeBtn?.classList.toggle("is-liked", reaction === "like");
  dislikeBtn?.classList.toggle("is-disliked", reaction === "dislike");
}

function initHeroCarousel() {
  const carousel = document.getElementById("heroCarousel");
  if (!carousel) return;

  document.getElementById("heroPrevBtn")?.addEventListener("click", () => {
    if (!state.heroSlides.length) return;
    state.heroIndex = (state.heroIndex - 1 + state.heroSlides.length) % state.heroSlides.length;
    renderCurrentHeroSlide(true);
    renderHeroDots();
  });

  document.getElementById("heroNextBtn")?.addEventListener("click", () => {
    if (!state.heroSlides.length) return;
    state.heroIndex = (state.heroIndex + 1) % state.heroSlides.length;
    renderCurrentHeroSlide(true);
    renderHeroDots();
  });

  document.getElementById("heroBtnSimilar")?.addEventListener("click", () => {
    const movie = state.heroSlides[state.heroIndex];
    if (!movie) return;
    setSeedMovie(movie.movieId, true);
    document.getElementById("moviesGrid")?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  });

  document.getElementById("heroBtnDetails")?.addEventListener("click", () => {
    const movie = state.heroSlides[state.heroIndex];
    if (movie) openMovieModal(movie);
  });

  document.getElementById("heroBtnWatchlist")?.addEventListener("click", (e) => {
    handleMovieAction("watchlist", state.heroSlides[state.heroIndex], e.currentTarget);
  });
  document.getElementById("heroBtnWatched")?.addEventListener("click", (e) => {
    handleMovieAction("watched", state.heroSlides[state.heroIndex], e.currentTarget);
  });
  document.getElementById("heroBtnLike")?.addEventListener("click", (e) => {
    handleMovieAction("like", state.heroSlides[state.heroIndex], e.currentTarget);
  });
  document.getElementById("heroBtnDislike")?.addEventListener("click", (e) => {
    handleMovieAction("dislike", state.heroSlides[state.heroIndex], e.currentTarget);
  });
  document.getElementById("heroBtnTranslate")?.addEventListener("click", () => {
    const movie = state.heroSlides[state.heroIndex];
    toggleSynopsisTranslation(
      document.getElementById("heroBtnTranslate"),
      document.getElementById("heroSynopsis"),
      movie,
      "hero",
      () => state.heroSlides[state.heroIndex]
    );
  });

  carousel.addEventListener("mouseenter", () => {
    state.heroPaused = true;
  });
  carousel.addEventListener("mouseleave", () => {
    state.heroPaused = false;
  });

  clearInterval(state.heroTimer);
  state.heroTimer = setInterval(() => {
    if (state.heroPaused || state.activeView !== "discover" || state.heroSlides.length < 2) return;
    state.heroIndex = (state.heroIndex + 1) % state.heroSlides.length;
    renderCurrentHeroSlide(true);
    renderHeroDots();
  }, 9000);
}

/* ---------- Architecture Status (Governance Tab) ---------- */
async function loadHealth() {
  const teamStatusEl = document.getElementById("teamIntegrationStatus");
  if (!teamStatusEl) return;

  try {
    const health = await ApiClient.getHealth();
    const mods = health.modules;

    teamStatusEl.innerHTML = `
      <div class="team-row">
        <div>
          <strong>Interfaz Editorial &amp; API Gateway</strong>
          <div class="card-subtitle">Daniels · FastAPI, Dashboard Adaptativo Dark/Light, Perfil Local y Pósters SVG</div>
        </div>
        <span class="badge badge-emerald">Activo</span>
      </div>
      <div class="team-row">
        <div>
          <strong>Motor Estadístico &amp; Red Bayesiana</strong>
          <div class="card-subtitle">Cristian · Estadística descriptiva, pruebas de hipótesis e inferencia (<code>src/models/probabilistic.py</code>)</div>
        </div>
        <span class="badge ${mods.probabilistic_model.connected ? "badge-emerald" : "badge-blue"}">
          ${mods.probabilistic_model.connected ? "Modelo Real Activo" : "Motor de Demostración Activo"}
        </span>
      </div>
      <div class="team-row">
        <div>
          <strong>Motor de Recomendación &amp; Predictor ML</strong>
          <div class="card-subtitle">Juan Manuel · Similitud coseno KNN, Contenido, Baseline y Predictor (<code>src/models/ml_recommender.py</code>)</div>
        </div>
        <span class="badge ${mods.ml_recommender.connected ? "badge-emerald" : "badge-blue"}">
          ${mods.ml_recommender.connected ? "Modelo Real Activo" : "Motor de Demostración Activo"}
        </span>
      </div>
      <div class="team-row">
        <div>
          <strong>Servicio de Carátulas Cinematográficas</strong>
          <div class="card-subtitle">${
            mods.tmdb_posters.configured
              ? "Integración TMDB API activa con respaldo SVG automático"
              : "Generador editorial SVG en memoria con soporte directo para poster_path"
          }</div>
        </div>
        <span class="badge ${mods.tmdb_posters.configured ? "badge-emerald" : "badge-blue"}">
          ${mods.tmdb_posters.configured ? "TMDB Activa" : "Pósters Editoriales Dinámicos"}
        </span>
      </div>
    `;
  } catch (err) {
    teamStatusEl.innerHTML = `<div class="card-subtitle" style="color:var(--accent-rose);">No se pudo consultar el estado del sistema: ${escapeHtml(err.message)}</div>`;
  }
}

/* ---------- Discover View: Command Bar, Filters Drawer, Quick Picks, Shelves ---------- */
function updateActiveFiltersBadge() {
  const badge = document.getElementById("activeFiltersBadge");
  if (!badge) return;
  const count =
    state.selectedGenres.length +
    (state.eraPreference && state.eraPreference !== "auto" ? 1 : 0) +
    (state.hideWatched ? 1 : 0) +
    (state.compareMode ? 1 : 0);
  badge.textContent = String(count);
  badge.hidden = count === 0;
}

function syncEraSegmentUI() {
  document.querySelectorAll("#eraSegment .seg-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.era === state.eraPreference);
  });
}

function initFiltersDrawer() {
  const toggleBtn = document.getElementById("btnToggleFilters");
  const drawer = document.getElementById("filtersDrawer");
  if (!toggleBtn || !drawer) return;

  toggleBtn.addEventListener("click", () => {
    const isOpen = drawer.classList.toggle("open");
    toggleBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
  });

  document.querySelectorAll("#eraSegment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.eraPreference = btn.dataset.era || "modern_2000";
      syncEraSegmentUI();
      updateProfilePreferences({ eraPreference: state.eraPreference });
      updateActiveFiltersBadge();
      runRecommendations();
    });
  });

  document.getElementById("btnClearGenres")?.addEventListener("click", () => {
    state.selectedGenres = [];
    updateProfilePreferences({ favoriteGenres: [] });
    renderGenreChips();
    updateActiveFiltersBadge();
    runRecommendations();
    showToast("Géneros limpiados");
  });

  syncEraSegmentUI();
  updateActiveFiltersBadge();
}

function setSeedMovie(movieId, shouldRun = true, { resetFilters = true, announce = true } = {}) {
  const nextId = movieId ? Number(movieId) : null;
  state.selectedMovieId = nextId;

  const searchInput = document.getElementById("movieSearchInput");
  const clearBtn = document.getElementById("clearSearchBtn");
  const seedMovieObj = nextId
    ? state.movies.find((m) => Number(m.movieId) === nextId) || null
    : null;

  if (nextId !== null) {
    if (seedMovieObj && searchInput) {
      searchInput.value = seedMovieObj.title;
      if (clearBtn) clearBtn.hidden = false;
    }

    if (resetFilters) {
      const hadFilters = state.selectedGenres.length > 0 || state.eraPreference !== "auto";
      state.selectedGenres = [];
      state.eraPreference = "auto";
      renderGenreChips();
      syncEraSegmentUI();
      updateActiveFiltersBadge();

      if (announce && hadFilters && seedMovieObj) {
        showToast(`Película base: ${seedMovieObj.title} · Filtros limpiados`);
      }
    }
  } else {
    if (searchInput) searchInput.value = "";
    if (clearBtn) clearBtn.hidden = true;

    if (resetFilters) {
      const profile = getProfile();
      const taste = getProfileTastePayload(profile, state.movies);
      state.selectedGenres = taste.favorite_genres.filter((g) => state.genres.includes(g));
      state.eraPreference = taste.era_preference || "modern_2000";
      renderGenreChips();
      syncEraSegmentUI();
      updateActiveFiltersBadge();
    }
  }

  state.heroSlides = buildHeroSlides(state.movies, state.selectedMovieId);
  state.heroIndex = 0;
  renderCurrentHeroSlide(true);
  renderHeroDots();

  document.querySelectorAll(".quick-pick-btn").forEach((btn) => {
    btn.classList.toggle("active", Number(btn.dataset.movieId) === state.selectedMovieId);
  });

  if (shouldRun) {
    runRecommendations();
  }
}

function renderQuickPicks(movies) {
  const bar = document.getElementById("quickPickBar");
  if (!bar || !movies.length) return;

  const preferredTitles = [
    "Interstellar",
    "Dune",
    "Baby Driver",
    "Inception",
    "Oppenheimer",
    "Spider-Man: Into the Spider-Verse",
  ];
  const picked = [];
  preferredTitles.forEach((t) => {
    const match = movies.find((m) => m.title.toLowerCase() === t.toLowerCase());
    if (match) picked.push(match);
  });
  movies.forEach((m) => {
    if (picked.length < 6 && !picked.some((p) => p.movieId === m.movieId)) {
      picked.push(m);
    }
  });

  bar.innerHTML = `<span class="form-label" style="margin-right:4px;">Base rápida:</span>`;
  picked.forEach((m) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `quick-pick-btn ${Number(m.movieId) === state.selectedMovieId ? "active" : ""}`;
    btn.dataset.movieId = String(m.movieId);
    btn.textContent = m.title;
    btn.addEventListener("click", () => setSeedMovie(m.movieId, true));
    bar.appendChild(btn);
  });
}

let _genreDebounce = null;
function renderGenreChips() {
  const chipsContainer = document.getElementById("genreChips");
  if (!chipsContainer) return;
  chipsContainer.innerHTML = `<span class="form-label" style="margin-right:4px;">Géneros:</span>`;
  state.genres.forEach((g) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `genre-chip ${state.selectedGenres.includes(g) ? "selected" : ""}`;
    chip.textContent = g;
    chip.addEventListener("click", () => {
      if (state.selectedGenres.includes(g)) {
        state.selectedGenres = state.selectedGenres.filter((x) => x !== g);
      } else {
        state.selectedGenres.push(g);
      }
      chip.classList.toggle("selected");
      updateProfilePreferences({ favoriteGenres: state.selectedGenres });
      updateActiveFiltersBadge();
      clearTimeout(_genreDebounce);
      _genreDebounce = setTimeout(runRecommendations, 160);
    });
    chipsContainer.appendChild(chip);
  });
}

function initLiveSearch() {
  const input = document.getElementById("movieSearchInput");
  const clearBtn = document.getElementById("clearSearchBtn");
  const dropdown = document.getElementById("searchDropdown");
  if (!input || !dropdown) return;

  let debounceTimer = null;

  const renderDropdown = (matches) => {
    if (!matches.length) {
      dropdown.innerHTML = `<div class="search-result-item" style="cursor:default;"><div class="search-result-info"><div class="search-result-title">Sin coincidencias</div><div class="search-result-meta">Prueba con otro título o año</div></div></div>`;
      dropdown.hidden = false;
      return;
    }

    dropdown.innerHTML = "";
    matches.slice(0, 8).forEach((m) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "search-result-item";
      const fallback = generateFallbackPoster(m);
      btn.innerHTML = `
        <img class="search-result-thumb" src="${fallback}" alt="${escapeHtml(m.title)}" />
        <div class="search-result-info">
          <div class="search-result-title">${escapeHtml(m.title)}</div>
          <div class="search-result-meta">${m.year} · ★ ${Number(m.avg_rating).toFixed(1)} · ${escapeHtml((m.genres || []).slice(0, 2).join(", "))}</div>
        </div>
      `;
      bindMoviePoster(btn.querySelector("img"), m);
      btn.addEventListener("click", () => {
        if (!state.movies.some((x) => x.movieId === m.movieId)) {
          state.movies.unshift(m);
        }
        input.value = m.title;
        if (clearBtn) clearBtn.hidden = false;
        dropdown.hidden = true;
        setSeedMovie(m.movieId, true);
      });
      dropdown.appendChild(btn);
    });
    dropdown.hidden = false;
  };

  input.addEventListener("input", () => {
    const q = input.value.trim();
    if (clearBtn) clearBtn.hidden = q.length === 0;
    clearTimeout(debounceTimer);

    if (!q) {
      dropdown.hidden = true;
      return;
    }

    debounceTimer = setTimeout(async () => {
      try {
        const resp = await ApiClient.getMovies(q, "", 12);
        renderDropdown(resp.movies || []);
      } catch (err) {
        console.error("Error en búsqueda en vivo:", err);
      }
    }, 180);
  });

  clearBtn?.addEventListener("click", () => {
    input.value = "";
    clearBtn.hidden = true;
    dropdown.hidden = true;
    if (state.selectedMovieId !== null) {
      setSeedMovie(null, true);
    }
    input.focus();
  });

  document.addEventListener("click", (e) => {
    if (!e.target.closest(".search-input-wrap")) {
      dropdown.hidden = true;
    }
  });

  input.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      dropdown.hidden = true;
    }
  });
}

function applyPersonalTaste(clearSeed = false) {
  const affinityGenres = getTopAffinityGenres(state.movies, 4);
  if (!affinityGenres.length) {
    showToast("Marca alguna película con Me gusta o guárdala en Mi Lista primero");
    return false;
  }
  state.selectedGenres = affinityGenres;
  renderGenreChips();
  updateActiveFiltersBadge();
  if (clearSeed) {
    setSeedMovie(null, false, { resetFilters: false, announce: false });
  }
  showToast(`Personalizando con tus gustos: ${affinityGenres.join(", ")}`);
  runRecommendations();
  return true;
}

async function initDiscover() {
  const grid = document.getElementById("moviesGrid");
  renderSkeletonGrid(5);

  try {
    const [genresResp, moviesResp] = await Promise.all([
      ApiClient.getGenres(),
      ApiClient.getMovies("", "", 100),
    ]);

    state.genres = genresResp.genres || [];
    state.movies = moviesResp.movies || [];

    const profile = getProfile();
    const profileGenres = (profile.favoriteGenres || []).filter((g) => state.genres.includes(g));
    const preferredDefaults = state.genres.includes("Science Fiction")
      ? ["Science Fiction", "Action", "Thriller"]
      : ["Sci-Fi", "Action", "Thriller"];
    state.selectedGenres = profileGenres.length
      ? profileGenres
      : preferredDefaults.filter((g) => state.genres.includes(g));
    if (!state.selectedGenres.length && state.genres.length) {
      state.selectedGenres = state.genres.slice(0, 2);
    }
    state.eraPreference = profile.eraPreference || "modern_2000";

    const totalCatalog = Number(moviesResp.total_catalog || state.movies.length);
    const countBadge = document.getElementById("catalogCountBadge");
    if (countBadge) {
      countBadge.textContent = `${totalCatalog.toLocaleString()} títulos`;
    }

    if (profile.likes.length > 0) {
      state.selectedMovieId = null;
    } else {
      const defaultMovie =
        state.movies.find((m) => m.title.toLowerCase() === "interstellar") ||
        state.movies.find((m) => m.title.toLowerCase() === "inception") ||
        state.movies[0] ||
        null;
      state.selectedMovieId = defaultMovie ? Number(defaultMovie.movieId) : null;
    }

    state.heroSlides = buildHeroSlides(state.movies, state.selectedMovieId);
    state.heroIndex = 0;
    renderCurrentHeroSlide(false);
    renderHeroDots();
    initHeroCarousel();

    renderQuickPicks(state.movies);
    renderGenreChips();
    initFiltersDrawer();
    initLiveSearch();
    syncHeaderProfile();

    document.querySelectorAll("#strategySegment .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.strategy = btn.dataset.strategy;
        document.querySelectorAll("#strategySegment .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        runRecommendations();
      });
    });

    document.querySelectorAll("#topKSegment .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.topK = Number(btn.dataset.topk);
        document.querySelectorAll("#topKSegment .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        runRecommendations();
      });
    });

    const hideWatchedBtn = document.getElementById("btnHideWatched");
    hideWatchedBtn?.addEventListener("click", () => {
      state.hideWatched = !state.hideWatched;
      hideWatchedBtn.setAttribute("aria-pressed", state.hideWatched ? "true" : "false");
      updateActiveFiltersBadge();
      showToast(state.hideWatched ? "Ocultando películas ya vistas" : "Mostrando películas ya vistas");
      runRecommendations();
    });

    document.getElementById("btnUseTaste")?.addEventListener("click", () => {
      applyPersonalTaste(false);
    });

    const compareBtn = document.getElementById("btnCompareToggle");
    compareBtn?.addEventListener("click", () => {
      state.compareMode = !state.compareMode;
      compareBtn.setAttribute("aria-pressed", state.compareMode ? "true" : "false");
      updateActiveFiltersBadge();
      runRecommendations();
    });

    await runRecommendations();
    renderDiscoveryShelves();
  } catch (err) {
    if (grid) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--accent-rose);">Error al inicializar Cine Plus: ${escapeHtml(err.message)}</div>`;
    }
  }
}

function renderSkeletonGrid(count = 5, gridId = "moviesGrid") {
  const grid = document.getElementById(gridId);
  if (!grid) return;
  grid.innerHTML = "";
  for (let i = 0; i < count; i += 1) {
    const sk = document.createElement("div");
    sk.className = "skeleton-card";
    sk.innerHTML = `
      <div class="skeleton-poster"></div>
      <div class="skeleton-line"></div>
      <div class="skeleton-line short"></div>
    `;
    grid.appendChild(sk);
  }
}

function buildMovieCard(movie, index, { showRank = true, extraClass = "" } = {}) {
  const card = document.createElement("article");
  card.className = `movie-card ${extraClass}`.trim();
  card.dataset.movieCardId = String(movie.movieId);
  card.style.setProperty("--i", String(Math.min(index, 12)));

  const fallbackSrc = generateFallbackPoster(movie);
  const matchPct = Math.round((movie.similarity_score || 0.78) * 100);
  const safeTitle = escapeHtml(movie.title);
  const primaryGenre = (movie.genres && movie.genres[0]) || "Cine";

  const inWatch = isInWatchlist(movie.movieId);
  const watched = isWatched(movie.movieId);
  const reaction = getReaction(movie.movieId);

  card.innerHTML = `
    <div class="poster-wrapper">
      <img src="${fallbackSrc}" alt="${safeTitle}" loading="lazy" />
      ${showRank ? `<span class="rank-pill">#${index + 1}</span>` : ""}
      ${movie.similarity_score != null ? `<span class="match-pill">${matchPct}% Match</span>` : ""}
      <span class="watched-ribbon ${showRank ? "has-rank" : ""}" ${watched ? "" : "hidden"}>${ICONS.check} Vista</span>
      <div class="poster-hover-dock">
        <button type="button" class="act-btn ${inWatch ? "is-watchlist" : ""}" data-action="watchlist" title="${inWatch ? "Quitar de Mi Lista" : "Guardar para ver más tarde"}">
          ${inWatch ? ICONS.bookmarkFilled : ICONS.bookmark}
        </button>
        <button type="button" class="act-btn ${watched ? "is-watched" : ""}" data-action="watched" title="${watched ? "Marcar como no vista" : "Marcar como vista"}">
          ${ICONS.check}
        </button>
        <button type="button" class="act-btn ${reaction === "like" ? "is-liked" : ""}" data-action="like" title="Me gusta">
          ${ICONS.thumbUp}
        </button>
        <button type="button" class="act-btn ${reaction === "dislike" ? "is-disliked" : ""}" data-action="dislike" title="No me gusta">
          ${ICONS.thumbDown}
        </button>
      </div>
    </div>
    <div class="movie-body">
      <h3 class="movie-title" title="${safeTitle}">${safeTitle}</h3>
      <div class="movie-meta-line">
        <span class="movie-meta-genre">${movie.year} · ${escapeHtml(primaryGenre)}</span>
        <span class="star-rating">★ ${Number(movie.avg_rating).toFixed(1)}</span>
      </div>
    </div>
  `;

  bindMoviePoster(card.querySelector("img"), movie);
  attachPosterTilt(card);

  card.querySelectorAll("[data-action]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      handleMovieAction(btn.dataset.action, movie, btn);
    });
  });

  card.addEventListener("click", () => openMovieModal(movie));
  return card;
}

function filterUserPreferences(items) {
  const profile = getProfile();
  const dislikedSet = new Set(profile.dislikes);
  const watchedSet = new Set(profile.watched);

  let filteredCount = 0;
  const kept = [];
  for (const m of items) {
    const id = Number(m.movieId);
    if (dislikedSet.has(id) || (state.hideWatched && watchedSet.has(id))) {
      filteredCount += 1;
      continue;
    }
    kept.push(m);
  }
  return { items: kept.slice(0, state.topK), filteredCount };
}

function renderCompareView(primaryRes, baselineRes) {
  const banner = document.getElementById("compareSummaryBanner");
  const container = document.getElementById("compareContainer");
  if (!banner || !container) return;

  const baseIds = new Set((baselineRes.recommendations || []).map((m) => m.movieId));
  const personalized = primaryRes.recommendations || [];
  const novelCount = personalized.filter((m) => !baseIds.has(m.movieId)).length;
  const noveltyPct = personalized.length ? Math.round((novelCount / personalized.length) * 100) : 0;

  banner.innerHTML = `
    <div>
      <strong>Comparativa en vivo:</strong> ${escapeHtml(primaryRes.strategy_label)} vs. Baseline de Popularidad
    </div>
    <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
      <span class="badge badge-emerald">${novelCount} de ${personalized.length} títulos distintos al Baseline (${noveltyPct}% descubrimiento)</span>
      <span class="badge badge-blue">Cobertura: ${(primaryRes.catalog_coverage * 100).toFixed(0)}% vs ${(baselineRes.catalog_coverage * 100).toFixed(0)}%</span>
    </div>
  `;
  banner.hidden = false;

  const renderColumn = (title, badgeText, badgeCls, items) => {
    const col = document.createElement("div");
    col.className = "compare-column";
    col.innerHTML = `
      <div class="compare-col-header">
        <strong>${escapeHtml(title)}</strong>
        <span class="badge ${badgeCls}">${escapeHtml(badgeText)}</span>
      </div>
      <div class="compare-list"></div>
    `;
    const list = col.querySelector(".compare-list");
    items.forEach((m, idx) => {
      const row = document.createElement("div");
      row.className = "compare-row";
      const fallback = generateFallbackPoster(m);
      const matchPct = Math.round((m.similarity_score || 0.75) * 100);
      row.innerHTML = `
        <span class="compare-rank">#${idx + 1}</span>
        <img class="compare-thumb" src="${fallback}" alt="${escapeHtml(m.title)}" />
        <div class="compare-info">
          <div class="compare-title">${escapeHtml(m.title)}</div>
          <div class="compare-sub">${m.year} · ★ ${Number(m.avg_rating).toFixed(2)} · ${escapeHtml((m.genres || []).slice(0, 2).join(", "))}</div>
        </div>
        <span class="badge badge-emerald">${matchPct}%</span>
      `;
      bindMoviePoster(row.querySelector("img"), m);
      row.addEventListener("click", () => openMovieModal(m));
      list.appendChild(row);
    });
    return col;
  };

  container.innerHTML = "";
  container.appendChild(
    renderColumn(primaryRes.strategy_label, `Cobertura ${(primaryRes.catalog_coverage * 100).toFixed(0)}%`, "badge-blue", primaryRes.recommendations || [])
  );
  container.appendChild(
    renderColumn(baselineRes.strategy_label, `Cobertura ${(baselineRes.catalog_coverage * 100).toFixed(0)}%`, "badge-amber", baselineRes.recommendations || [])
  );
  container.hidden = false;
}

async function runRecommendations() {
  const grid = document.getElementById("moviesGrid");
  const compareContainer = document.getElementById("compareContainer");
  const compareBanner = document.getElementById("compareSummaryBanner");
  const filteredBadge = document.getElementById("filteredNoticeBadge");

  const profile = getProfile();
  const excludedPotential = profile.dislikes.length + (state.hideWatched ? profile.watched.length : 0);
  const requestTopK = Math.min(20, state.topK + Math.min(10, excludedPotential));

  const payload = {
    movie_id: state.selectedMovieId,
    favorite_genres: state.selectedGenres,
    strategy: state.strategy,
    top_k: requestTopK,
    era_preference: state.eraPreference || "modern_2000",
    liked_movie_ids: [...(profile.likes || [])],
    disliked_movie_ids: [...(profile.dislikes || [])],
    exclude_movie_ids: state.hideWatched ? [...(profile.watched || [])] : [],
  };

  try {
    if (state.compareMode) {
      const personalStrategy = state.strategy === "baseline" ? "knn_cosine" : state.strategy;
      const [primaryRes, baselineRes] = await Promise.all([
        ApiClient.getRecommendations({ ...payload, strategy: personalStrategy, top_k: state.topK }),
        ApiClient.getRecommendations({ ...payload, strategy: "baseline", top_k: state.topK }),
      ]);

      document.getElementById("activeStrategyBadge").textContent = `${primaryRes.strategy_label} vs Baseline`;
      document.getElementById("coverageBadge").textContent = `Cobertura: ${(primaryRes.catalog_coverage * 100).toFixed(0)}%`;
      if (filteredBadge) filteredBadge.hidden = true;

      grid.hidden = true;
      renderCompareView(primaryRes, baselineRes);
      return;
    }

    compareContainer.hidden = true;
    compareBanner.hidden = true;
    grid.hidden = false;

    const res = await ApiClient.getRecommendations(payload);
    document.getElementById("activeStrategyBadge").textContent = res.strategy_label;
    document.getElementById("coverageBadge").textContent = `Cobertura: ${(res.catalog_coverage * 100).toFixed(0)}%`;

    const { items, filteredCount } = filterUserPreferences(res.recommendations || []);
    if (filteredBadge) {
      if (filteredCount > 0) {
        filteredBadge.textContent = `${filteredCount} filtradas por vistas / no me gusta`;
        filteredBadge.hidden = false;
      } else {
        filteredBadge.hidden = true;
      }
    }

    if (state.selectedMovieId === null && items.length) {
      const mergedPool = [...items];
      state.movies.forEach((m) => {
        if (!mergedPool.some((x) => Number(x.movieId) === Number(m.movieId))) {
          mergedPool.push(m);
        }
      });
      state.heroSlides = mergedPool.slice(0, 5);
      state.heroIndex = 0;
      renderCurrentHeroSlide(false);
      renderHeroDots();
    }

    grid.innerHTML = "";
    if (!items.length) {
      grid.innerHTML = `<div class="card library-empty"><p class="card-subtitle">Todas las recomendaciones actuales están ocultas por tus filtros de vistas o reacciones. Abre Filtros y desactiva "Ocultar vistas" o cambia de película base.</p></div>`;
      return;
    }

    const frag = document.createDocumentFragment();
    items.forEach((movie, idx) => {
      frag.appendChild(buildMovieCard(movie, idx));
    });
    grid.appendChild(frag);
  } catch (err) {
    compareContainer.hidden = true;
    compareBanner.hidden = true;
    grid.hidden = false;
    grid.innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--accent-rose);">Error al obtener recomendaciones: ${escapeHtml(err.message)}</div>`;
  }
}

/* ---------- Google TV Horizontal Discovery Shelves (4-5 Large Posters) ---------- */
function createShelfElement(title, badgeText, badgeClass, movies) {
  if (!movies.length) return null;
  const shelf = document.createElement("section");
  shelf.className = "tv-shelf reveal-on-scroll";
  shelf.innerHTML = `
    <div class="shelf-header">
      <div class="shelf-title-wrap">
        <h3 class="section-heading">${escapeHtml(title)}</h3>
        ${badgeText ? `<span class="badge ${badgeClass}">${escapeHtml(badgeText)}</span>` : ""}
      </div>
      <div class="shelf-controls">
        <button type="button" class="shelf-arrow-btn" data-dir="-1" aria-label="Desplazar izquierda">${ICONS.chevronLeft}</button>
        <button type="button" class="shelf-arrow-btn" data-dir="1" aria-label="Desplazar derecha">${ICONS.chevronRight}</button>
      </div>
    </div>
    <div class="shelf-rail"></div>
  `;

  const rail = shelf.querySelector(".shelf-rail");
  const frag = document.createDocumentFragment();
  movies.forEach((movie, idx) => {
    frag.appendChild(buildMovieCard(movie, idx, { showRank: false, extraClass: "rail-card" }));
  });
  rail.appendChild(frag);

  shelf.querySelectorAll(".shelf-arrow-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dir = Number(btn.dataset.dir);
      const pageStep = Math.max(320, Math.round(rail.clientWidth * 0.84));
      rail.scrollBy({ left: dir * pageStep, behavior: "smooth" });
    });
  });

  return shelf;
}

function renderDiscoveryShelves() {
  const container = document.getElementById("tvShelvesContainer");
  if (!container || !state.movies.length) return;

  const profile = getProfile();
  const dislikedSet = new Set(profile.dislikes);
  const catalog = state.movies.filter((m) => !dislikedSet.has(Number(m.movieId)));

  container.innerHTML = "";

  const watchlistMovies = getLibraryMovies("watchlist", state.movies);
  if (watchlistMovies.length > 0) {
    const shelf = createShelfElement(
      "Tu Lista · Para ver más tarde",
      `${watchlistMovies.length} guardadas`,
      "badge-blue",
      watchlistMovies
    );
    if (shelf) container.appendChild(shelf);
  }

  const topGenres = getTopAffinityGenres(state.movies, 3);
  const likedMovies = getLibraryMovies("likes", state.movies);
  if (topGenres.length > 0) {
    const likedIds = new Set(profile.likes);
    const tastePicks = catalog
      .filter((m) => !likedIds.has(Number(m.movieId)) && (m.genres || []).some((g) => topGenres.includes(g)))
      .sort((a, b) => {
        const aHits = (a.genres || []).filter((g) => topGenres.includes(g)).length;
        const bHits = (b.genres || []).filter((g) => topGenres.includes(g)).length;
        return bHits - aHits || b.avg_rating - a.avg_rating;
      })
      .slice(0, 12);

    const subtitle = likedMovies.length ? `Porque te gustó ${likedMovies[0].title}` : `Basado en tu biblioteca`;
    const shelf = createShelfElement(subtitle, topGenres.join(" · "), "badge-emerald", tastePicks);
    if (shelf) container.appendChild(shelf);
  }

  const popular = [...catalog].sort((a, b) => b.vote_count - a.vote_count).slice(0, 12);
  const popShelf = createShelfElement("Populares en Cine Plus", "Tendencia global", "badge-amber", popular);
  if (popShelf) container.appendChild(popShelf);

  const topRated = [...catalog].sort((a, b) => b.avg_rating - a.avg_rating).slice(0, 12);
  const ratedShelf = createShelfElement("Aclamadas por el público", "Top Rating", "badge-blue", topRated);
  if (ratedShelf) container.appendChild(ratedShelf);

  requestAnimationFrame(observeScrollReveals);
}

/* ---------- Mi Biblioteca & Perfil Local ---------- */
function initLibraryControls() {
  const nameInput = document.getElementById("profileNameInput");
  if (nameInput) {
    nameInput.value = getProfile().name;
    nameInput.addEventListener("input", () => {
      setProfileName(nameInput.value);
      syncHeaderProfile();
      const lg = document.getElementById("profileAvatarLg");
      if (lg) lg.textContent = getProfileInitials(nameInput.value);
    });
  }

  document.querySelectorAll("#librarySegment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.libraryTab = btn.dataset.list;
      document.querySelectorAll("#librarySegment .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderLibraryView();
    });
  });

  document.getElementById("btnLoadDemoProfile")?.addEventListener("click", () => {
    loadDemoProfile(state.movies);
    showToast("Cargados gustos y biblioteca de ejemplo");
    syncAllProfileUI(state.hideWatched);
  });

  document.getElementById("btnResetProfile")?.addEventListener("click", () => {
    resetProfile();
    showToast("Biblioteca limpiada");
    syncAllProfileUI(state.hideWatched);
  });

  document.getElementById("btnExploreFromLibrary")?.addEventListener("click", async () => {
    const ok = applyPersonalTaste(true);
    if (ok) {
      await switchToView("discover");
    }
  });

  document.getElementById("btnOpenCreateProfile")?.addEventListener("click", openCreateProfileModal);
  document.getElementById("btnOpenCompareProfiles")?.addEventListener("click", openCompareProfilesModal);

  document.getElementById("btnDeleteProfile")?.addEventListener("click", async () => {
    const active = getProfile();
    if (active.isPrimary) return;
    const removedName = active.name;
    if (deleteProfile(active.id)) {
      showToast(`Perfil eliminado: ${removedName}`);
      await activateProfileById(getProfile().id);
      renderLibraryView();
    }
  });
}

function renderLibraryView() {
  const profile = getProfile();
  const counts = getLibraryCounts();

  const avatarLg = document.getElementById("profileAvatarLg");
  const nameInput = document.getElementById("profileNameInput");
  const deleteBtn = document.getElementById("btnDeleteProfile");
  if (avatarLg) {
    avatarLg.textContent = getProfileInitials(profile.name);
    avatarLg.style.background = profile.avatarColor || "#0a84ff";
  }
  if (nameInput && document.activeElement !== nameInput) nameInput.value = profile.name;
  if (deleteBtn) deleteBtn.hidden = Boolean(profile.isPrimary);

  const dnaWrap = document.getElementById("tasteDnaPills");
  if (dnaWrap) {
    const dna = getTopAffinityGenres(state.movies, 4, profile);
    const eraBadge = `<span class="badge badge-emerald">${escapeHtml(ERA_LABELS[profile.eraPreference] || "Modernas (2000+)")}</span>`;
    dnaWrap.innerHTML = dna.length
      ? `<span class="form-label" style="margin-right:2px;">ADN Cinematográfico:</span>` +
        dna.map((g) => `<span class="badge badge-blue">${escapeHtml(g)}</span>`).join("") +
        eraBadge
      : `<span class="card-subtitle">Marca películas con Me gusta o Mi Lista para descubrir tu ADN cinematográfico.</span>` +
        eraBadge;
  }

  const kpisEl = document.getElementById("libraryKpis");
  if (kpisEl) {
    kpisEl.innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Para ver más tarde</div>
        <div class="kpi-value">${counts.watchlist}</div>
        <div class="kpi-foot">Tu lista personal pendiente</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Ya vistas</div>
        <div class="kpi-value">${counts.watched}</div>
        <div class="kpi-foot">Historial marcado por ti</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Me gustaron</div>
        <div class="kpi-value">${counts.likes}</div>
        <div class="kpi-foot">Señal positiva de afinidad</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">No me gustaron</div>
        <div class="kpi-value">${counts.dislikes}</div>
        <div class="kpi-foot">Excluidas de tus Tops</div>
      </div>
    `;
  }

  const grid = document.getElementById("libraryGrid");
  if (!grid) return;

  const listMovies = getLibraryMovies(state.libraryTab, state.movies);
  grid.innerHTML = "";

  if (!listMovies.length) {
    const labels = {
      watchlist: "Tu lista para ver más tarde está vacía.",
      watched: "Aún no has marcado ninguna película como vista.",
      likes: "Todavía no has marcado películas con Me gusta.",
      dislikes: "No tienes películas marcadas como No me gusta.",
    };
    grid.innerHTML = `
      <div class="card library-empty">
        <h3 class="card-title">${labels[state.libraryTab]}</h3>
        <p class="card-subtitle">Explora la cartelera en Para ti o carga gustos de ejemplo para probar la personalización al instante.</p>
        <div style="display:flex;gap:0.65rem;flex-wrap:wrap;justify-content:center;">
          <button type="button" class="btn-primary" id="emptyGoDiscoverBtn">Ir a Para ti</button>
          <button type="button" class="btn-secondary" id="emptyLoadDemoBtn">Cargar gustos de ejemplo</button>
        </div>
      </div>
    `;
    document.getElementById("emptyGoDiscoverBtn")?.addEventListener("click", () => switchToView("discover"));
    document.getElementById("emptyLoadDemoBtn")?.addEventListener("click", () => {
      loadDemoProfile(state.movies);
      showToast("Cargados gustos y biblioteca de ejemplo");
      syncAllProfileUI(state.hideWatched);
    });
    return;
  }

  const frag = document.createDocumentFragment();
  listMovies.forEach((m, idx) => {
    frag.appendChild(buildMovieCard(m, idx, { showRank: false }));
  });
  grid.appendChild(frag);
}

/* ---------- Catálogo Completo (45,433 películas con orden y filtros) ---------- */
async function initCatalogView() {
  const genreSelect = document.getElementById("catalogGenreSelect");
  const sortSelect = document.getElementById("catalogSortSelect");
  const searchInput = document.getElementById("catalogSearchInput");
  const watchSegment = document.getElementById("catalogWatchSegment");

  if (genreSelect && state.genres.length) {
    genreSelect.innerHTML =
      `<option value="Todos">Todas las categorías</option>` +
      state.genres.map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`).join("");
    genreSelect.value = state.catalog.genre;
  }

  let searchTimer = null;
  searchInput?.addEventListener("input", () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      state.catalog.q = searchInput.value.trim();
      loadCatalogPage(1);
    }, 240);
  });

  sortSelect?.addEventListener("change", () => {
    state.catalog.sort = sortSelect.value;
    loadCatalogPage(1);
  });

  genreSelect?.addEventListener("change", () => {
    state.catalog.genre = genreSelect.value;
    loadCatalogPage(1);
  });

  watchSegment?.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.catalog.watchFilter = btn.dataset.watch;
      watchSegment.querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      loadCatalogPage(1);
    });
  });

  await loadCatalogPage(1);
}

function renderCatalogPagination() {
  const bar = document.getElementById("catalogPagination");
  if (!bar) return;
  const { page, totalPages } = state.catalog;
  if (totalPages <= 1) {
    bar.innerHTML = "";
    return;
  }

  bar.innerHTML = "";
  const makeBtn = (label, targetPage, disabled = false, active = false) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `page-btn ${active ? "active" : ""}`.trim();
    btn.textContent = label;
    btn.disabled = disabled;
    if (!disabled && !active) {
      btn.addEventListener("click", () => {
        loadCatalogPage(targetPage);
        document.getElementById("view-catalog")?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
    return btn;
  };

  bar.appendChild(makeBtn("Anterior", page - 1, page <= 1));

  const startPage = Math.max(1, page - 2);
  const endPage = Math.min(totalPages, page + 2);
  if (startPage > 1) {
    bar.appendChild(makeBtn("1", 1));
    if (startPage > 2) {
      const dots = document.createElement("span");
      dots.className = "page-info";
      dots.textContent = "…";
      bar.appendChild(dots);
    }
  }
  for (let p = startPage; p <= endPage; p += 1) {
    bar.appendChild(makeBtn(String(p), p, false, p === page));
  }
  if (endPage < totalPages) {
    if (endPage < totalPages - 1) {
      const dots = document.createElement("span");
      dots.className = "page-info";
      dots.textContent = "…";
      bar.appendChild(dots);
    }
    bar.appendChild(makeBtn(totalPages.toLocaleString(), totalPages));
  }

  bar.appendChild(makeBtn("Siguiente", page + 1, page >= totalPages));
}

async function loadCatalogPage(page = 1) {
  const grid = document.getElementById("catalogGrid");
  const summaryEl = document.getElementById("catalogSummaryText");
  if (!grid) return;

  renderSkeletonGrid(10, "catalogGrid");

  try {
    const watchedIds = getProfile().watched;
    const res = await ApiClient.getCatalog({
      q: state.catalog.q,
      genre: state.catalog.genre,
      sort: state.catalog.sort,
      watchFilter: state.catalog.watchFilter,
      watchedIds,
      page,
      pageSize: state.catalog.pageSize,
    });

    state.catalog.page = res.page;
    state.catalog.totalPages = res.total_pages;

    const genreSelect = document.getElementById("catalogGenreSelect");
    if (genreSelect && res.genres && res.genres.length && genreSelect.options.length <= 1) {
      genreSelect.innerHTML =
        `<option value="Todos">Todas las categorías</option>` +
        res.genres.map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`).join("");
      genreSelect.value = state.catalog.genre;
    }

    if (summaryEl) {
      summaryEl.textContent =
        `Mostrando ${res.movies.length} de ${res.filtered_total.toLocaleString()} resultados (Catálogo total: ${res.total_catalog.toLocaleString()} películas) · Página ${res.page} de ${res.total_pages.toLocaleString()}`;
    }

    grid.innerHTML = "";
    if (!res.movies.length) {
      grid.innerHTML = `<div class="card library-empty"><h3 class="card-title">Sin resultados</h3><p class="card-subtitle">No encontramos películas con esos filtros en el catálogo.</p></div>`;
      renderCatalogPagination();
      return;
    }

    const frag = document.createDocumentFragment();
    res.movies.forEach((m, idx) => {
      frag.appendChild(buildMovieCard(m, idx, { showRank: false }));
    });
    grid.appendChild(frag);
    renderCatalogPagination();
  } catch (err) {
    grid.innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--accent-rose);">Error cargando el catálogo: ${escapeHtml(err.message)}</div>`;
  }
}

/* ---------- Modal / Mobile Bottom Sheet ---------- */
function syncModalActions(movie) {
  const watchBtn = document.getElementById("modalBtnWatchlist");
  const watchedBtn = document.getElementById("modalBtnWatched");
  const likeBtn = document.getElementById("modalBtnLike");
  const dislikeBtn = document.getElementById("modalBtnDislike");

  const inWatch = isInWatchlist(movie.movieId);
  const watched = isWatched(movie.movieId);
  const reaction = getReaction(movie.movieId);

  if (watchBtn) {
    watchBtn.classList.toggle("is-watchlist", inWatch);
    watchBtn.innerHTML = `${inWatch ? ICONS.bookmarkFilled : ICONS.bookmark}<span>${inWatch ? "En Mi Lista" : "Mi Lista"}</span>`;
  }
  if (watchedBtn) {
    watchedBtn.classList.toggle("is-watched", watched);
    watchedBtn.innerHTML = `${ICONS.check}<span>${watched ? "Vista" : "Ya la vi"}</span>`;
  }
  likeBtn?.classList.toggle("is-liked", reaction === "like");
  dislikeBtn?.classList.toggle("is-disliked", reaction === "dislike");
}

function initModal() {
  const backdrop = document.getElementById("movieModal");
  document.getElementById("closeModalBtn")?.addEventListener("click", () => backdrop.classList.remove("open"));
  backdrop?.addEventListener("click", (e) => {
    if (e.target === backdrop) backdrop.classList.remove("open");
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      backdrop?.classList.remove("open");
      document.getElementById("createProfileModal")?.classList.remove("open");
      document.getElementById("compareProfilesModal")?.classList.remove("open");
    }
  });

  document.getElementById("modalBtnWatchlist")?.addEventListener("click", (e) => handleMovieAction("watchlist", state.modalMovie, e.currentTarget));
  document.getElementById("modalBtnWatched")?.addEventListener("click", (e) => handleMovieAction("watched", state.modalMovie, e.currentTarget));
  document.getElementById("modalBtnLike")?.addEventListener("click", (e) => handleMovieAction("like", state.modalMovie, e.currentTarget));
  document.getElementById("modalBtnDislike")?.addEventListener("click", (e) => handleMovieAction("dislike", state.modalMovie, e.currentTarget));
  document.getElementById("modalBtnTranslate")?.addEventListener("click", () => {
    toggleSynopsisTranslation(
      document.getElementById("modalBtnTranslate"),
      document.getElementById("modalSynopsis"),
      state.modalMovie,
      "modal",
      () => state.modalMovie
    );
  });

  document.getElementById("btnUseAsSeed")?.addEventListener("click", async () => {
    if (!state.modalMovie) return;
    const chosen = state.modalMovie;
    if (!state.movies.some((m) => m.movieId === chosen.movieId)) {
      state.movies.unshift(chosen);
    }
    backdrop.classList.remove("open");
    await switchToView("discover");
    setSeedMovie(chosen.movieId, true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
}

function openMovieModal(movie) {
  state.modalMovie = movie;
  const modalImg = document.getElementById("modalPosterImg");
  bindMoviePoster(modalImg, movie);

  document.getElementById("modalTitle").textContent = `${movie.title} (${movie.year})`;
  document.getElementById("modalGenres").innerHTML = (movie.genres || [])
    .map((g) => `<span class="badge badge-blue">${escapeHtml(g)}</span>`)
    .join(" ");
  _translatedViewState.modal = false;
  syncTranslateButton(
    document.getElementById("modalBtnTranslate"),
    document.getElementById("modalSynopsis"),
    movie,
    "modal",
    "Sinopsis disponible al conectar metadatos externos o enriquecer el catálogo."
  );
  document.getElementById("modalReason").textContent =
    movie.reason || "Recomendación calculada por proximidad vectorial y afinidad histórica.";
  document.getElementById("modalMetrics").innerHTML = `
    <span class="badge badge-amber">Rating real: ★ ${Number(movie.avg_rating).toFixed(2)}</span>
    <span class="badge badge-emerald">Predicción ML: ${Number(movie.predicted_rating || movie.avg_rating).toFixed(2)}★</span>
    <span class="badge badge-blue">Similitud: ${Math.round((movie.similarity_score || 0.8) * 100)}%</span>
    <span class="badge badge-emerald">Afinidad: ${Math.round((movie.prob_like || 0.8) * 100)}%</span>
  `;

  syncModalActions(movie);
  document.getElementById("movieModal").classList.add("open");
}

/* ---------- Probabilistic View (Lazy Loaded) ---------- */
function populateSelectWithGenres(selectId) {
  const sel = document.getElementById(selectId);
  if (!sel || !state.genres.length) return;
  sel.innerHTML = state.genres
    .map((g) => `<option value="${escapeHtml(g)}">${escapeHtml(g)}</option>`)
    .join("");
  if (state.genres.includes("Science Fiction")) {
    sel.value = "Science Fiction";
  } else if (state.genres.includes("Sci-Fi")) {
    sel.value = "Sci-Fi";
  } else {
    sel.value = state.genres[0];
  }
}

function wirePillGroup(groupId, hiddenInputId, onChange) {
  const group = document.getElementById(groupId);
  const hidden = document.getElementById(hiddenInputId);
  if (!group || !hidden) return;
  group.querySelectorAll(".pill-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      hidden.value = btn.dataset.value;
      group.querySelectorAll(".pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
      onChange();
    });
  });
}

async function initProbabilistic() {
  populateSelectWithGenres("probGenre");

  try {
    const data = await ApiClient.getProbabilisticSummary();
    state.probSummary = data;

    const stats = data.descriptive_stats;
    const ds = data.dataset_info;
    document.getElementById("probKpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Catálogo Analizado</div>
        <div class="kpi-value" id="kpiProbMovies">0</div>
        <div class="kpi-foot">${ds.total_ratings.toLocaleString()} calificaciones · ${ds.total_users} usuarios</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Media / Mediana</div>
        <div class="kpi-value" id="kpiProbMean">0.00★</div>
        <div class="kpi-foot">Mediana: ${stats.median_rating.toFixed(2)} · Moda: ${stats.mode_rating.toFixed(1)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Desviación Estándar</div>
        <div class="kpi-value" id="kpiProbStd">±0.00</div>
        <div class="kpi-foot">Rango Intercuartil (IQR): ${stats.iqr_rating.toFixed(2)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">P(Rating ≥ ${stats.high_rating_threshold ?? 4.0})</div>
        <div class="kpi-value" id="kpiProbGe4">0.0%</div>
        <div class="kpi-foot">Probabilidad empírica de nota alta</div>
      </div>
    `;

    animateNumber(document.getElementById("kpiProbMovies"), ds.total_movies, (v) => Math.round(v).toLocaleString());
    animateNumber(document.getElementById("kpiProbMean"), stats.mean_rating, (v) => `${v.toFixed(2)}★`);
    animateNumber(document.getElementById("kpiProbStd"), stats.std_rating, (v) => `±${v.toFixed(2)}`);
    animateNumber(document.getElementById("kpiProbGe4"), stats.prob_rating_ge_4 * 100, (v) => `${v.toFixed(1)}%`);

    renderRatingDistributionChart(data.rating_distribution);
    renderGenreRatingsChart(data.genre_avg_ratings);

    const ht = data.hypothesis_test;
    const chi = data.chi_square_test;
    document.getElementById("hypothesisContainer").innerHTML = `
      <div class="hypothesis-box">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
          <strong>${escapeHtml(ht.title)}</strong>
          <span class="badge ${ht.reject_h0 ? "badge-emerald" : "badge-amber"}">p = ${ht.p_value}</span>
        </div>
        <p class="card-subtitle" style="margin-top:0.4rem;">${escapeHtml(ht.question)}</p>
        <div class="hypothesis-formula">${escapeHtml(ht.h0)}<br/>${escapeHtml(ht.h1)}</div>
        <p style="font-size:0.86rem;">${escapeHtml(ht.decision_summary)}</p>
      </div>
      <div class="hypothesis-box" style="margin-bottom:0;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;">
          <strong>${escapeHtml(chi.title)}</strong>
          <span class="badge badge-blue">χ² = ${chi.chi2_stat} · p = ${chi.p_value}</span>
        </div>
        <p class="card-subtitle" style="margin-top:0.4rem;">${escapeHtml(chi.question)}</p>
        <p style="font-size:0.86rem;margin-top:0.45rem;">${escapeHtml(chi.decision_summary)}</p>
      </div>
    `;

    wirePillGroup("probPopularityGroup", "probPopularity", runBayesianInference);
    wirePillGroup("probAffinityGroup", "probAffinity", runBayesianInference);
    document.getElementById("probGenre")?.addEventListener("change", runBayesianInference);
    document.getElementById("probDecade")?.addEventListener("change", runBayesianInference);
    document.getElementById("btnRunBayes")?.addEventListener("click", runBayesianInference);

    await runBayesianInference();
  } catch (err) {
    document.getElementById("probKpis").innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--accent-rose);">Error al cargar el análisis probabilístico: ${escapeHtml(err.message)}</div>`;
  }
}

async function runBayesianInference() {
  const payload = {
    genre: document.getElementById("probGenre")?.value || "Sci-Fi",
    decade: document.getElementById("probDecade")?.value || "1990s",
    popularity_tier: document.getElementById("probPopularity")?.value || "Alta",
    user_affinity: document.getElementById("probAffinity")?.value || "Alta",
  };

  try {
    const res = await ApiClient.inferProbabilistic(payload);
    state.lastBayesResult = res;

    const prob = Math.max(0, Math.min(1, res.prob_recommended));
    const pct = (prob * 100).toFixed(1);
    const radius = 44;
    const circumference = 2 * Math.PI * radius;
    const targetOffset = circumference * (1 - prob);

    const badgeClass =
      res.decision_level === "high"
        ? "badge-emerald"
        : res.decision_level === "medium"
        ? "badge-amber"
        : "badge-rose";

    const strokeColor =
      res.decision_level === "high"
        ? "var(--accent-emerald)"
        : res.decision_level === "medium"
        ? "var(--accent-amber)"
        : "var(--accent-rose)";

    document.getElementById("bayesOutput").innerHTML = `
      <div class="bayes-gauge-layout">
        <div class="gauge-ring-wrap">
          <svg class="gauge-svg" viewBox="0 0 108 108">
            <circle class="gauge-track" cx="54" cy="54" r="${radius}"></circle>
            <circle
              id="bayesGaugeCircle"
              class="gauge-fill"
              cx="54"
              cy="54"
              r="${radius}"
              stroke-dasharray="${circumference.toFixed(2)}"
              stroke-dashoffset="${circumference.toFixed(2)}"
              style="stroke:${strokeColor};"
            ></circle>
          </svg>
          <div class="gauge-center">${pct}%</div>
        </div>
        <div style="flex:1;min-width:200px;">
          <div style="display:flex;align-items:center;justify-content:space-between;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem;">
            <span class="kpi-label">P(Recomendada | Evidencia)</span>
            <span class="badge ${badgeClass}">${escapeHtml(res.decision_label)}</span>
          </div>
          <p style="font-size:0.88rem;color:var(--text-secondary);line-height:1.5;">${escapeHtml(res.explanation)}</p>
        </div>
      </div>
    `;

    requestAnimationFrame(() => {
      const circle = document.getElementById("bayesGaugeCircle");
      if (circle) {
        circle.style.strokeDashoffset = `${targetOffset.toFixed(2)}`;
      }
    });

    renderBayesianFactorsChart(res.factor_contributions);
  } catch (err) {
    document.getElementById("bayesOutput").innerHTML = `<p style="color:var(--accent-rose);">Error en inferencia bayesiana: ${escapeHtml(err.message)}</p>`;
  }
}

/* ---------- ML View (Lazy Loaded + Live Interactive Sliders) ---------- */
async function initMLView() {
  populateSelectWithGenres("mlGenre");

  try {
    const evalData = await ApiClient.getMLEvaluation();
    state.mlEval = evalData;

    const reg = evalData.regression_metrics;
    const cm = evalData.confusion_matrix;

    document.getElementById("mlKpis").innerHTML = `
      <div class="kpi-card">
        <div class="kpi-label">Exactitud (Accuracy)</div>
        <div class="kpi-value" id="kpiMlAcc">0.0%</div>
        <div class="kpi-foot">Clasificador supervisado</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Precisión / Recall</div>
        <div class="kpi-value" id="kpiMlPrec">0.0%</div>
        <div class="kpi-foot">Recall: ${(cm.recall * 100).toFixed(1)}% · F1: ${(cm.f1_score * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Error RMSE</div>
        <div class="kpi-value" id="kpiMlRmse">0.00</div>
        <div class="kpi-foot">Baseline RMSE: ${reg.baseline_rmse.toFixed(2)} (Mejora real)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">MAE / R² Score</div>
        <div class="kpi-value" id="kpiMlMae">0.00</div>
        <div class="kpi-foot">Varianza explicada R²: ${(reg.r2_score * 100).toFixed(0)}%</div>
      </div>
    `;

    animateNumber(document.getElementById("kpiMlAcc"), cm.accuracy * 100, (v) => `${v.toFixed(1)}%`);
    animateNumber(document.getElementById("kpiMlPrec"), cm.precision * 100, (v) => `${v.toFixed(1)}%`);
    animateNumber(document.getElementById("kpiMlRmse"), reg.rmse, (v) => v.toFixed(2));
    animateNumber(document.getElementById("kpiMlMae"), reg.mae, (v) => v.toFixed(2));

    renderRankingComparisonChart(evalData.ranking_comparison);

    document.getElementById("confusionMatrixBox").innerHTML = `
      <div class="cm-wrapper">
        <div></div>
        <div class="cm-header">Predijo No (&lt;4.0)</div>
        <div class="cm-header">Predijo Sí (≥4.0)</div>
        <div class="cm-row-label">Real No</div>
        <div class="cm-cell good"><strong>${cm.tn}</strong><span>Verdaderos Negativos</span></div>
        <div class="cm-cell bad"><strong>${cm.fp}</strong><span>Falsos Positivos</span></div>
        <div class="cm-row-label">Real Sí</div>
        <div class="cm-cell bad"><strong>${cm.fn}</strong><span>Falsos Negativos</span></div>
        <div class="cm-cell good"><strong>${cm.tp}</strong><span>Verdaderos Positivos</span></div>
      </div>
    `;

    let sliderTimer = null;
    const triggerDebouncedPredict = () => {
      clearTimeout(sliderTimer);
      sliderTimer = setTimeout(runMLPredictor, 140);
    };

    const yearEl = document.getElementById("mlYear");
    const votesEl = document.getElementById("mlVotes");
    const priorEl = document.getElementById("mlPrior");

    yearEl?.addEventListener("input", () => {
      document.getElementById("mlYearValue").textContent = yearEl.value;
      triggerDebouncedPredict();
    });
    votesEl?.addEventListener("input", () => {
      document.getElementById("mlVotesValue").textContent = votesEl.value;
      triggerDebouncedPredict();
    });
    priorEl?.addEventListener("input", () => {
      document.getElementById("mlPriorValue").textContent = `${Number(priorEl.value).toFixed(1)}★`;
      triggerDebouncedPredict();
    });

    document.getElementById("mlGenre")?.addEventListener("change", runMLPredictor);
    document.getElementById("btnRunMLPredict")?.addEventListener("click", runMLPredictor);

    await runMLPredictor();
  } catch (err) {
    document.getElementById("mlKpis").innerHTML = `<div class="card" style="grid-column:1/-1;color:var(--accent-rose);">Error al cargar métricas ML: ${escapeHtml(err.message)}</div>`;
  }
}

async function runMLPredictor() {
  const payload = {
    genre: document.getElementById("mlGenre")?.value || "Sci-Fi",
    year: Number(document.getElementById("mlYear")?.value || 2014),
    vote_count: Number(document.getElementById("mlVotes")?.value || 180),
    avg_genre_rating: Number(document.getElementById("mlPrior")?.value || 3.8),
  };

  try {
    const res = await ApiClient.predictML(payload);
    const isSuccess =
      res.predicted_rating >= 3.85 ||
      String(res.predicted_class || "").toLowerCase().includes("éxito");
    const badgeClass = isSuccess ? "badge-emerald" : "badge-amber";

    const ciLow = Math.max(0, Math.min(5, Number(res.confidence_interval[0])));
    const ciHigh = Math.max(ciLow, Math.min(5, Number(res.confidence_interval[1])));
    const leftPct = (ciLow / 5) * 100;
    const widthPct = Math.max(4, ((ciHigh - ciLow) / 5) * 100);

    document.getElementById("mlPredictOutput").innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
        <div>
          <div class="kpi-label">Calificación Predicha (Regresión)</div>
          <div class="big-prob">★ ${Number(res.predicted_rating).toFixed(2)}</div>
          <div class="card-subtitle">Intervalo estimado: [${ciLow.toFixed(2)} – ${ciHigh.toFixed(2)}] en escala 0–5</div>
        </div>
        <div style="text-align:right;">
          <span class="badge ${badgeClass}" style="font-size:0.84rem;padding:0.42rem 0.9rem;">${escapeHtml(res.predicted_class)}</span>
          <div class="card-subtitle" style="margin-top:0.35rem;">Confianza: ${(res.class_probability * 100).toFixed(1)}%</div>
        </div>
      </div>
      <div class="ci-track" aria-label="Intervalo de confianza">
        <div class="ci-band" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%;"></div>
      </div>
      <ul class="rule-list">
        ${(res.decision_rule_path || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("")}
      </ul>
    `;
  } catch (err) {
    document.getElementById("mlPredictOutput").innerHTML = `<p style="color:var(--accent-rose);">Error en predicción ML: ${escapeHtml(err.message)}</p>`;
  }
}

/* ---------- Modal: Asistente Crear Nuevo Usuario ---------- */
const _wizardState = {
  color: AVATAR_COLORS[2],
  genres: ["Comedy", "Drama"],
  era: "modern_2000",
  selectedMovies: new Map(),
  searchQuery: "",
};

function renderWizardColorPicker() {
  const row = document.getElementById("wizardColorPicker");
  const preview = document.getElementById("wizardAvatarPreview");
  const nameInput = document.getElementById("newProfileNameInput");
  if (preview) {
    preview.style.background = _wizardState.color;
    preview.textContent = getProfileInitials(nameInput?.value || "PR");
  }
  if (!row) return;
  row.innerHTML = "";
  AVATAR_COLORS.forEach((col) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `avatar-swatch ${col === _wizardState.color ? "active" : ""}`;
    btn.style.background = col;
    btn.setAttribute("aria-label", `Color ${col}`);
    btn.addEventListener("click", () => {
      _wizardState.color = col;
      renderWizardColorPicker();
    });
    row.appendChild(btn);
  });
}

function renderWizardGenres() {
  const grid = document.getElementById("wizardGenreGrid");
  if (!grid) return;
  const preferredOrder = [
    "Action",
    "Science Fiction",
    "Thriller",
    "Drama",
    "Comedy",
    "Adventure",
    "Animation",
    "Crime",
    "Mystery",
    "Horror",
    "Romance",
    "Fantasy",
    "Family",
    "Music",
  ];
  const genrePool = preferredOrder.filter((g) => !state.genres.length || state.genres.includes(g));
  const finalGenres = genrePool.length ? genrePool : state.genres.slice(0, 14);

  grid.innerHTML = "";
  finalGenres.forEach((g) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `genre-chip ${_wizardState.genres.includes(g) ? "selected" : ""}`;
    chip.textContent = g;
    chip.addEventListener("click", () => {
      if (_wizardState.genres.includes(g)) {
        _wizardState.genres = _wizardState.genres.filter((x) => x !== g);
      } else {
        _wizardState.genres.push(g);
      }
      chip.classList.toggle("selected");
      refreshWizardMovieOptions();
    });
    grid.appendChild(chip);
  });
}

function updateWizardPickedBadge() {
  const badge = document.getElementById("wizardPickedCount");
  if (badge) {
    const n = _wizardState.selectedMovies.size;
    badge.textContent = `${n} ${n === 1 ? "seleccionada" : "seleccionadas"}`;
  }
}

async function refreshWizardMovieOptions() {
  const grid = document.getElementById("wizardMovieGrid");
  if (!grid) return;

  try {
    let candidates = [];
    if (_wizardState.searchQuery.trim()) {
      const resp = await ApiClient.getMovies(_wizardState.searchQuery.trim(), "", 8);
      candidates = resp.movies || [];
    } else if (_wizardState.genres.length) {
      const topGenre = _wizardState.genres[0];
      const sortMode = _wizardState.era === "classics" ? "rating_desc" : "popular_desc";
      const resp = await ApiClient.getCatalog({
        genre: topGenre,
        sort: sortMode,
        page: 1,
        pageSize: 12,
      });
      candidates = (resp.movies || [])
        .filter((m) => (_wizardState.era === "classics" ? m.year < 2005 : m.year >= 2000))
        .slice(0, 8);
      if (candidates.length < 4) {
        candidates = (resp.movies || []).slice(0, 8);
      }
    } else {
      candidates = state.movies.slice(0, 8);
    }

    grid.innerHTML = "";
    if (!candidates.length) {
      grid.innerHTML = `<div class="card-subtitle" style="grid-column:1/-1;">No se encontraron títulos con esa búsqueda.</div>`;
      return;
    }

    candidates.slice(0, 8).forEach((m) => {
      const id = Number(m.movieId);
      const isSelected = _wizardState.selectedMovies.has(id);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `wizard-pick-card ${isSelected ? "selected" : ""}`;
      btn.innerHTML = `
        <img src="${generateFallbackPoster(m)}" alt="${escapeHtml(m.title)}" loading="lazy" />
        <span class="wizard-pick-check">✓</span>
        <div class="wizard-pick-caption">
          <div>${escapeHtml(m.title)}</div>
          <div class="wizard-pick-sub">${m.year} · ★ ${Number(m.avg_rating).toFixed(1)}</div>
        </div>
      `;
      bindMoviePoster(btn.querySelector("img"), m);
      btn.addEventListener("click", () => {
        if (_wizardState.selectedMovies.has(id)) {
          _wizardState.selectedMovies.delete(id);
        } else {
          _wizardState.selectedMovies.set(id, m);
        }
        btn.classList.toggle("selected");
        updateWizardPickedBadge();
      });
      grid.appendChild(btn);
    });
  } catch {
    grid.innerHTML = `<div class="card-subtitle" style="grid-column:1/-1;">No se pudieron cargar películas de ejemplo.</div>`;
  }
}

function openCreateProfileModal() {
  const modal = document.getElementById("createProfileModal");
  if (!modal) return;

  _wizardState.color = AVATAR_COLORS[listProfiles().length % AVATAR_COLORS.length];
  _wizardState.genres = ["Action", "Comedy"].filter((g) => !state.genres.length || state.genres.includes(g));
  _wizardState.era = "modern_2000";
  _wizardState.selectedMovies.clear();
  _wizardState.searchQuery = "";

  const nameInput = document.getElementById("newProfileNameInput");
  const movieSearch = document.getElementById("wizardMovieSearchInput");
  if (nameInput) nameInput.value = "";
  if (movieSearch) movieSearch.value = "";

  document.querySelectorAll("#wizardEraSegment .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.era === _wizardState.era);
  });

  renderWizardColorPicker();
  renderWizardGenres();
  updateWizardPickedBadge();
  modal.classList.add("open");
  refreshWizardMovieOptions();
  setTimeout(() => nameInput?.focus(), 60);
}

function initCreateProfileModal() {
  const modal = document.getElementById("createProfileModal");
  if (!modal) return;

  const closeModal = () => modal.classList.remove("open");
  document.getElementById("closeCreateProfileBtn")?.addEventListener("click", closeModal);
  document.getElementById("cancelCreateProfileBtn")?.addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });

  document.getElementById("newProfileNameInput")?.addEventListener("input", (e) => {
    const preview = document.getElementById("wizardAvatarPreview");
    if (preview) preview.textContent = getProfileInitials(e.target.value || "PR");
  });

  document.querySelectorAll("#wizardEraSegment .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      _wizardState.era = btn.dataset.era || "modern_2000";
      document.querySelectorAll("#wizardEraSegment .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      refreshWizardMovieOptions();
    });
  });

  let wizTimer = null;
  document.getElementById("wizardMovieSearchInput")?.addEventListener("input", (e) => {
    clearTimeout(wizTimer);
    wizTimer = setTimeout(() => {
      _wizardState.searchQuery = e.target.value;
      refreshWizardMovieOptions();
    }, 220);
  });

  document.getElementById("createProfileForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    const rawName = document.getElementById("newProfileNameInput")?.value?.trim();
    if (!rawName) {
      showToast("Escribe un nombre para el nuevo perfil");
      return;
    }

    const created = createProfile({
      name: rawName,
      avatarColor: _wizardState.color,
      favoriteGenres: _wizardState.genres,
      eraPreference: _wizardState.era,
      seedMovies: Array.from(_wizardState.selectedMovies.values()),
    });

    closeModal();
    await switchToView("discover");
    await activateProfileById(created.id);
    showToast(`Perfil '${created.name}' creado · Recomendaciones personalizadas listas`);
  });
}

/* ---------- Modal: Comparador de Perfiles en Vivo ---------- */
async function renderProfilesComparison() {
  const bodyEl = document.getElementById("compareProfilesBody");
  const bannerEl = document.getElementById("compareProfilesBanner");
  const selectA = document.getElementById("compareProfileSelectA");
  const selectB = document.getElementById("compareProfileSelectB");
  if (!bodyEl || !bannerEl || !selectA || !selectB) return;

  const profiles = listProfiles();
  if (profiles.length < 2) {
    bannerEl.hidden = true;
    bodyEl.innerHTML = `
      <div class="compare-profile-empty">
        <h3 class="card-title">Solo hay 1 perfil registrado (${escapeHtml(profiles[0]?.name || "Daniels")})</h3>
        <p class="card-subtitle">Crea un segundo usuario en vivo (por ejemplo, el perfil de tu maestro) para contrastar las recomendaciones en tiempo real.</p>
        <button id="emptyCreateSecondProfileBtn" type="button" class="btn-primary">+ Crear perfil del maestro ahora</button>
      </div>
    `;
    document.getElementById("emptyCreateSecondProfileBtn")?.addEventListener("click", () => {
      document.getElementById("compareProfilesModal")?.classList.remove("open");
      openCreateProfileModal();
    });
    return;
  }

  const profileA = getProfileById(selectA.value) || profiles[0];
  const profileB = getProfileById(selectB.value) || profiles[profiles.length - 1];
  const tasteA = getProfileTastePayload(profileA, state.movies);
  const tasteB = getProfileTastePayload(profileB, state.movies);

  bodyEl.innerHTML = `<div class="card-subtitle" style="grid-column:1/-1;text-align:center;padding:1.5rem;">Calculando recomendaciones personalizadas para ${escapeHtml(profileA.name)} y ${escapeHtml(profileB.name)}...</div>`;

  try {
    const [resA, resB] = await Promise.all([
      ApiClient.getRecommendations({
        movie_id: null,
        favorite_genres: tasteA.favorite_genres,
        era_preference: tasteA.era_preference,
        liked_movie_ids: tasteA.liked_movie_ids,
        disliked_movie_ids: tasteA.disliked_movie_ids,
        strategy: "knn_cosine",
        top_k: 6,
      }),
      ApiClient.getRecommendations({
        movie_id: null,
        favorite_genres: tasteB.favorite_genres,
        era_preference: tasteB.era_preference,
        liked_movie_ids: tasteB.liked_movie_ids,
        disliked_movie_ids: tasteB.disliked_movie_ids,
        strategy: "knn_cosine",
        top_k: 6,
      }),
    ]);

    const recsA = resA.recommendations || [];
    const recsB = resB.recommendations || [];
    const idsA = new Set(recsA.map((m) => Number(m.movieId)));
    const uniqueInB = recsB.filter((m) => !idsA.has(Number(m.movieId))).length;
    const diffPct = recsB.length ? Math.round((uniqueInB / recsB.length) * 100) : 0;

    bannerEl.innerHTML = `
      <div>
        <strong>Comparación en vivo:</strong> ${escapeHtml(profileA.name)} vs. ${escapeHtml(profileB.name)}
      </div>
      <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
        <span class="badge badge-emerald">${uniqueInB} de ${recsB.length} títulos distintos (${diffPct}% personalización diferencial)</span>
      </div>
    `;
    bannerEl.hidden = false;

    const buildCol = (prof, taste, recs) => {
      const col = document.createElement("div");
      col.className = "compare-profile-col";
      const dnaGenres = getTopAffinityGenres(state.movies, 4, prof);
      const likedMovies = getLibraryMovies("likes", state.movies, prof).slice(0, 3);
      const eraTxt = ERA_LABELS[taste.era_preference] || "Modernas";

      col.innerHTML = `
        <div class="compare-profile-head">
          <div class="compare-profile-id">
            <span class="profile-avatar-sm" style="background:${escapeHtml(prof.avatarColor || "#0a84ff")};">${escapeHtml(getProfileInitials(prof.name))}</span>
            <div>
              <strong>${escapeHtml(prof.name)}</strong>
              <div class="card-subtitle">${escapeHtml(eraTxt)} · ${prof.likes.length} Me gusta</div>
            </div>
          </div>
          <button type="button" class="btn-secondary btn-activate-prof">Activar perfil</button>
        </div>
        <div class="compare-profile-dna">
          ${dnaGenres.map((g) => `<span class="badge badge-blue">${escapeHtml(g)}</span>`).join("")}
          ${likedMovies.map((m) => `<span class="badge badge-amber">👍 ${escapeHtml(m.title)}</span>`).join("")}
        </div>
        <div class="compare-list"></div>
      `;

      col.querySelector(".btn-activate-prof")?.addEventListener("click", async () => {
        document.getElementById("compareProfilesModal")?.classList.remove("open");
        await switchToView("discover");
        await activateProfileById(prof.id);
      });

      const listEl = col.querySelector(".compare-list");
      recs.forEach((m, idx) => {
        const row = document.createElement("div");
        row.className = "compare-row";
        const matchPct = Math.round((m.similarity_score || 0.8) * 100);
        row.innerHTML = `
          <span class="compare-rank">#${idx + 1}</span>
          <img class="compare-thumb" src="${generateFallbackPoster(m)}" alt="${escapeHtml(m.title)}" />
          <div class="compare-info">
            <div class="compare-title">${escapeHtml(m.title)}</div>
            <div class="compare-sub">${m.year} · ★ ${Number(m.avg_rating).toFixed(2)} · ${escapeHtml((m.genres || []).slice(0, 2).join(", "))}</div>
          </div>
          <span class="badge badge-emerald">${matchPct}%</span>
        `;
        bindMoviePoster(row.querySelector("img"), m);
        row.addEventListener("click", () => {
          document.getElementById("compareProfilesModal")?.classList.remove("open");
          openMovieModal(m);
        });
        listEl.appendChild(row);
      });

      return col;
    };

    bodyEl.innerHTML = "";
    bodyEl.appendChild(buildCol(profileA, tasteA, recsA));
    bodyEl.appendChild(buildCol(profileB, tasteB, recsB));
  } catch (err) {
    bodyEl.innerHTML = `<div class="card-subtitle" style="grid-column:1/-1;color:var(--accent-rose);">Error comparando perfiles: ${escapeHtml(err.message)}</div>`;
  }
}

function openCompareProfilesModal() {
  const modal = document.getElementById("compareProfilesModal");
  const selectA = document.getElementById("compareProfileSelectA");
  const selectB = document.getElementById("compareProfileSelectB");
  if (!modal || !selectA || !selectB) return;

  const profiles = listProfiles();
  const optsHtml = profiles
    .map((p) => `<option value="${escapeHtml(p.id)}">${escapeHtml(p.name)}</option>`)
    .join("");
  selectA.innerHTML = optsHtml;
  selectB.innerHTML = optsHtml;

  if (profiles.length >= 2) {
    selectA.value = profiles[0].id;
    const activeId = getProfile().id;
    const second = activeId !== profiles[0].id ? activeId : profiles[profiles.length - 1].id;
    selectB.value = second;
  }

  modal.classList.add("open");
  renderProfilesComparison();
}

function initCompareProfilesModal() {
  const modal = document.getElementById("compareProfilesModal");
  if (!modal) return;
  const closeModal = () => modal.classList.remove("open");

  document.getElementById("closeCompareProfilesBtn")?.addEventListener("click", closeModal);
  modal.addEventListener("click", (e) => {
    if (e.target === modal) closeModal();
  });
  document.getElementById("compareProfileSelectA")?.addEventListener("change", renderProfilesComparison);
  document.getElementById("compareProfileSelectB")?.addEventListener("change", renderProfilesComparison);
}

/* ---------- Bootstrap ---------- */
document.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  initTabs();
  initModal();
  initCreateProfileModal();
  initCompareProfilesModal();
  await initDiscover();
});
