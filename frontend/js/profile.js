/**
 * Gestión de perfil local MVP y biblioteca personalizada para Cine Plus.
 * Persiste en localStorage sin requerir login ni base de datos.
 */

const STORAGE_KEY = "cineplus_user_profile_v1";

function createDefaultProfile() {
  return {
    name: "Daniels",
    watchlist: [],
    watched: [],
    likes: [],
    dislikes: [],
    snapshots: {},
  };
}

function readStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return createDefaultProfile();
    const parsed = JSON.parse(raw);
    return {
      name: typeof parsed.name === "string" && parsed.name.trim() ? parsed.name.trim() : "Daniels",
      watchlist: Array.isArray(parsed.watchlist) ? parsed.watchlist.map(Number) : [],
      watched: Array.isArray(parsed.watched) ? parsed.watched.map(Number) : [],
      likes: Array.isArray(parsed.likes) ? parsed.likes.map(Number) : [],
      dislikes: Array.isArray(parsed.dislikes) ? parsed.dislikes.map(Number) : [],
      snapshots: parsed.snapshots && typeof parsed.snapshots === "object" ? parsed.snapshots : {},
    };
  } catch {
    return createDefaultProfile();
  }
}

let _profile = readStorage();

function saveStorage() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(_profile));
  } catch {
    // Ignorar errores de cuota si localStorage está restringido
  }
}

function rememberSnapshot(movie) {
  if (!movie || movie.movieId == null) return;
  const id = String(movie.movieId);
  _profile.snapshots[id] = {
    movieId: Number(movie.movieId),
    title: movie.title || "Sin título",
    year: Number(movie.year || 2000),
    genres: Array.isArray(movie.genres) ? movie.genres : [],
    avg_rating: Number(movie.avg_rating || 4.0),
    vote_count: Number(movie.vote_count || 0),
    tmdbId: movie.tmdbId ?? null,
    poster_url: movie.poster_url ?? null,
    synopsis: movie.synopsis ?? null,
    similarity_score: movie.similarity_score ?? null,
    predicted_rating: movie.predicted_rating ?? null,
    prob_like: movie.prob_like ?? null,
    reason: movie.reason ?? null,
  };
}

function pruneOrphanSnapshots() {
  const activeIds = new Set(
    [..._profile.watchlist, ..._profile.watched, ..._profile.likes, ..._profile.dislikes].map(String)
  );
  Object.keys(_profile.snapshots).forEach((key) => {
    if (!activeIds.has(key)) {
      delete _profile.snapshots[key];
    }
  });
}

export function getProfile() {
  return {
    ..._profile,
    watchlist: [..._profile.watchlist],
    watched: [..._profile.watched],
    likes: [..._profile.likes],
    dislikes: [..._profile.dislikes],
  };
}

export function setProfileName(name) {
  const cleaned = String(name || "").trim().slice(0, 28);
  _profile.name = cleaned || "Invitado";
  saveStorage();
  return _profile.name;
}

export function resetProfile() {
  const currentName = _profile.name;
  _profile = createDefaultProfile();
  _profile.name = currentName;
  saveStorage();
  return getProfile();
}

export function loadDemoProfile(catalogMovies = []) {
  const byTitle = (title) =>
    catalogMovies.find((m) => String(m.title).toLowerCase() === title.toLowerCase());

  const pick = (titles, fallbackStart, count) => {
    const out = [];
    titles.forEach((t) => {
      const m = byTitle(t);
      if (m) out.push(m);
    });
    for (let i = fallbackStart; i < catalogMovies.length && out.length < count; i += 1) {
      const cand = catalogMovies[i];
      if (cand && !out.some((x) => x.movieId === cand.movieId)) {
        out.push(cand);
      }
    }
    return out;
  };

  const liked = pick(["Inception", "Interstellar", "The Matrix"], 0, 3);
  const watchlist = pick(["Spirited Away", "Memento", "Eternal Sunshine of the Spotless Mind"], 3, 3);
  const watched = pick(["The Dark Knight", "The Shawshank Redemption", "Pulp Fiction"], 6, 3);
  const disliked = pick(["Deadpool"], 9, 1);

  _profile.likes = liked.map((m) => Number(m.movieId));
  _profile.watchlist = watchlist.map((m) => Number(m.movieId));
  _profile.watched = watched.map((m) => Number(m.movieId));
  _profile.dislikes = disliked.map((m) => Number(m.movieId));
  _profile.snapshots = {};

  [...liked, ...watchlist, ...watched, ...disliked].forEach(rememberSnapshot);
  saveStorage();
  return getProfile();
}

export function isInWatchlist(movieId) {
  return _profile.watchlist.includes(Number(movieId));
}

export function isWatched(movieId) {
  return _profile.watched.includes(Number(movieId));
}

export function getReaction(movieId) {
  const id = Number(movieId);
  if (_profile.likes.includes(id)) return "like";
  if (_profile.dislikes.includes(id)) return "dislike";
  return null;
}

export function toggleWatchlist(movie) {
  const id = Number(movie.movieId);
  const idx = _profile.watchlist.indexOf(id);
  let active = false;
  if (idx >= 0) {
    _profile.watchlist.splice(idx, 1);
  } else {
    _profile.watchlist.unshift(id);
    rememberSnapshot(movie);
    active = true;
  }
  pruneOrphanSnapshots();
  saveStorage();
  return { active };
}

export function toggleWatched(movie) {
  const id = Number(movie.movieId);
  const idx = _profile.watched.indexOf(id);
  let active = false;
  if (idx >= 0) {
    _profile.watched.splice(idx, 1);
  } else {
    _profile.watched.unshift(id);
    rememberSnapshot(movie);
    active = true;
  }
  pruneOrphanSnapshots();
  saveStorage();
  return { active };
}

export function toggleLike(movie) {
  const id = Number(movie.movieId);
  const idx = _profile.likes.indexOf(id);
  let active = false;
  if (idx >= 0) {
    _profile.likes.splice(idx, 1);
  } else {
    _profile.likes.unshift(id);
    _profile.dislikes = _profile.dislikes.filter((x) => x !== id);
    rememberSnapshot(movie);
    active = true;
  }
  pruneOrphanSnapshots();
  saveStorage();
  return { active };
}

export function toggleDislike(movie) {
  const id = Number(movie.movieId);
  const idx = _profile.dislikes.indexOf(id);
  let active = false;
  if (idx >= 0) {
    _profile.dislikes.splice(idx, 1);
  } else {
    _profile.dislikes.unshift(id);
    _profile.likes = _profile.likes.filter((x) => x !== id);
    rememberSnapshot(movie);
    active = true;
  }
  pruneOrphanSnapshots();
  saveStorage();
  return { active };
}

export function getLibraryCounts() {
  const uniqueTotal = new Set([
    ..._profile.watchlist,
    ..._profile.watched,
    ..._profile.likes,
    ..._profile.dislikes,
  ]).size;

  return {
    watchlist: _profile.watchlist.length,
    watched: _profile.watched.length,
    likes: _profile.likes.length,
    dislikes: _profile.dislikes.length,
    total: uniqueTotal,
  };
}

export function getLibraryMovies(listKey, catalogMovies = []) {
  const ids = Array.isArray(_profile[listKey]) ? _profile[listKey] : [];
  const catalogMap = new Map(catalogMovies.map((m) => [Number(m.movieId), m]));
  return ids
    .map((id) => catalogMap.get(Number(id)) || _profile.snapshots[String(id)] || null)
    .filter(Boolean);
}

export function getTopAffinityGenres(catalogMovies = [], limit = 4) {
  const catalogMap = new Map(catalogMovies.map((m) => [Number(m.movieId), m]));
  const scores = new Map();

  const applyWeight = (ids, weight) => {
    ids.forEach((id) => {
      const movie = catalogMap.get(Number(id)) || _profile.snapshots[String(id)];
      if (!movie || !Array.isArray(movie.genres)) return;
      movie.genres.forEach((g) => {
        scores.set(g, (scores.get(g) || 0) + weight);
      });
    });
  };

  applyWeight(_profile.likes, 3);
  applyWeight(_profile.watchlist, 2);
  applyWeight(_profile.watched, 1);
  applyWeight(_profile.dislikes, -2);

  return [...scores.entries()]
    .filter(([, score]) => score > 0)
    .sort((a, b) => b[1] - a[1])
    .slice(0, limit)
    .map(([genre]) => genre);
}

export function getProfileInitials(name) {
  const parts = String(name || "C").trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "CP";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
}
