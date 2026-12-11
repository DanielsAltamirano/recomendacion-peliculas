/**
 * Gestión multi-perfil local MVP y biblioteca personalizada para Cine Plus.
 * Migra automáticamente cualquier perfil previo (v1) hacia cineplus_profiles_v2 sin pérdida de datos.
 */

const LEGACY_STORAGE_KEY = "cineplus_user_profile_v1";
const STORAGE_KEY = "cineplus_profiles_v2";

export const AVATAR_COLORS = [
  "#0a84ff",
  "#5e5ce6",
  "#10b981",
  "#f59e0b",
  "#ec4899",
  "#06b6d4",
];

export const ERA_LABELS = {
  auto: "Automática",
  modern_2000: "Modernas (2000+)",
  recent_2010: "Recientes (2010+)",
  classics: "Clásicos (<1995)",
  all: "Todas las épocas",
};

function sanitizeIdList(arr) {
  if (!Array.isArray(arr)) return [];
  const out = [];
  const seen = new Set();
  arr.forEach((x) => {
    const n = Number(x);
    if (Number.isFinite(n) && !seen.has(n)) {
      seen.add(n);
      out.push(n);
    }
  });
  return out;
}

function createProfileRecord({
  id = "daniels",
  name = "Daniels",
  isPrimary = false,
  avatarColor = AVATAR_COLORS[0],
  favoriteGenres = ["Science Fiction", "Action", "Thriller"],
  eraPreference = "modern_2000",
  watchlist = [],
  watched = [],
  likes = [],
  dislikes = [],
  snapshots = {},
} = {}) {
  return {
    id: String(id),
    name: String(name || "Usuario").trim().slice(0, 28) || "Usuario",
    isPrimary: Boolean(isPrimary),
    avatarColor: AVATAR_COLORS.includes(avatarColor) ? avatarColor : AVATAR_COLORS[0],
    favoriteGenres: Array.isArray(favoriteGenres) ? [...new Set(favoriteGenres.filter(Boolean))] : [],
    eraPreference: ERA_LABELS[eraPreference] ? eraPreference : "modern_2000",
    watchlist: sanitizeIdList(watchlist),
    watched: sanitizeIdList(watched),
    likes: sanitizeIdList(likes),
    dislikes: sanitizeIdList(dislikes),
    snapshots: snapshots && typeof snapshots === "object" ? snapshots : {},
  };
}

function createInitialStore() {
  let primary = createProfileRecord({
    id: "daniels",
    name: "Daniels",
    isPrimary: true,
    avatarColor: AVATAR_COLORS[0],
    favoriteGenres: ["Science Fiction", "Action", "Thriller"],
    eraPreference: "modern_2000",
  });

  try {
    const legacyRaw = localStorage.getItem(LEGACY_STORAGE_KEY);
    if (legacyRaw) {
      const parsed = JSON.parse(legacyRaw);
      primary = createProfileRecord({
        id: "daniels",
        name: typeof parsed.name === "string" && parsed.name.trim() ? parsed.name.trim() : "Daniels",
        isPrimary: true,
        avatarColor: AVATAR_COLORS[0],
        favoriteGenres: ["Science Fiction", "Action", "Thriller"],
        eraPreference: "modern_2000",
        watchlist: parsed.watchlist,
        watched: parsed.watched,
        likes: parsed.likes,
        dislikes: parsed.dislikes,
        snapshots: parsed.snapshots,
      });
    }
  } catch {
    // Ignorar error de lectura heredada
  }

  return {
    activeProfileId: primary.id,
    profiles: [primary],
  };
}

function readStore() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) {
      const migrated = createInitialStore();
      localStorage.setItem(STORAGE_KEY, JSON.stringify(migrated));
      return migrated;
    }
    const parsed = JSON.parse(raw);
    const profiles = Array.isArray(parsed.profiles)
      ? parsed.profiles.map((p, idx) =>
          createProfileRecord({
            ...p,
            id: p?.id || (idx === 0 ? "daniels" : `user_${idx}`),
            isPrimary: Boolean(p?.isPrimary || idx === 0),
          })
        )
      : [];

    if (!profiles.length) {
      return createInitialStore();
    }

    const hasActive = profiles.some((p) => p.id === parsed.activeProfileId);
    return {
      activeProfileId: hasActive ? parsed.activeProfileId : profiles[0].id,
      profiles,
    };
  } catch {
    return createInitialStore();
  }
}

let _store = readStore();

function saveStore() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(_store));
  } catch {
    // Ignorar errores de cuota si localStorage está restringido
  }
}

function _getActiveRef() {
  let active = _store.profiles.find((p) => p.id === _store.activeProfileId);
  if (!active) {
    active = _store.profiles[0];
    _store.activeProfileId = active.id;
  }
  return active;
}

function cloneProfile(profile) {
  return {
    ...profile,
    favoriteGenres: [...(profile.favoriteGenres || [])],
    watchlist: [...(profile.watchlist || [])],
    watched: [...(profile.watched || [])],
    likes: [...(profile.likes || [])],
    dislikes: [...(profile.dislikes || [])],
    snapshots: { ...(profile.snapshots || {}) },
  };
}

function buildSnapshot(movie) {
  return {
    movieId: Number(movie.movieId),
    title: movie.title || "Sin título",
    year: Number(movie.year || 2000),
    genres: Array.isArray(movie.genres) ? movie.genres : [],
    avg_rating: Number(movie.avg_rating || 4.0),
    vote_count: Number(movie.vote_count || 0),
    tmdbId: movie.tmdbId ?? null,
    imdbId: movie.imdbId ?? null,
    poster_url: movie.poster_url ?? null,
    synopsis: movie.synopsis ?? null,
    similarity_score: movie.similarity_score ?? null,
    predicted_rating: movie.predicted_rating ?? null,
    prob_like: movie.prob_like ?? null,
    reason: movie.reason ?? null,
  };
}

function rememberSnapshot(profile, movie) {
  if (!profile || !movie || movie.movieId == null) return;
  profile.snapshots[String(movie.movieId)] = buildSnapshot(movie);
}

function pruneOrphanSnapshots(profile) {
  const activeIds = new Set(
    [...profile.watchlist, ...profile.watched, ...profile.likes, ...profile.dislikes].map(String)
  );
  Object.keys(profile.snapshots).forEach((key) => {
    if (!activeIds.has(key)) {
      delete profile.snapshots[key];
    }
  });
}

/* ---------- API Multi-Perfil ---------- */
export function listProfiles() {
  return _store.profiles.map(cloneProfile);
}

export function getActiveProfileId() {
  return _getActiveRef().id;
}

export function getProfile() {
  return cloneProfile(_getActiveRef());
}

export function getProfileById(id) {
  const found = _store.profiles.find((p) => p.id === String(id));
  return found ? cloneProfile(found) : null;
}

export function switchProfile(id) {
  const found = _store.profiles.find((p) => p.id === String(id));
  if (!found) return null;
  _store.activeProfileId = found.id;
  saveStore();
  return cloneProfile(found);
}

export function createProfile({
  name,
  avatarColor,
  favoriteGenres = [],
  eraPreference = "modern_2000",
  seedMovies = [],
} = {}) {
  const cleanName = String(name || "").trim().slice(0, 28) || "Invitado";
  const slugBase = cleanName
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "") || "user";
  let uniqueId = slugBase;
  let counter = 2;
  while (_store.profiles.some((p) => p.id === uniqueId)) {
    uniqueId = `${slugBase}_${counter}`;
    counter += 1;
  }

  const chosenColor =
    AVATAR_COLORS.includes(avatarColor)
      ? avatarColor
      : AVATAR_COLORS[_store.profiles.length % AVATAR_COLORS.length];

  const likedIds = [];
  const snaps = {};
  (Array.isArray(seedMovies) ? seedMovies : []).forEach((m) => {
    if (m && m.movieId != null) {
      const mid = Number(m.movieId);
      if (!likedIds.includes(mid)) likedIds.push(mid);
      snaps[String(mid)] = buildSnapshot(m);
    }
  });

  const record = createProfileRecord({
    id: uniqueId,
    name: cleanName,
    isPrimary: false,
    avatarColor: chosenColor,
    favoriteGenres: Array.isArray(favoriteGenres) ? favoriteGenres : [],
    eraPreference: eraPreference || "modern_2000",
    likes: likedIds,
    snapshots: snaps,
  });

  _store.profiles.push(record);
  _store.activeProfileId = record.id;
  saveStore();
  return cloneProfile(record);
}

export function updateProfilePreferences({ favoriteGenres, eraPreference, avatarColor } = {}) {
  const active = _getActiveRef();
  if (Array.isArray(favoriteGenres)) {
    active.favoriteGenres = [...new Set(favoriteGenres.filter(Boolean))];
  }
  if (eraPreference && ERA_LABELS[eraPreference]) {
    active.eraPreference = eraPreference;
  }
  if (avatarColor && AVATAR_COLORS.includes(avatarColor)) {
    active.avatarColor = avatarColor;
  }
  saveStore();
  return cloneProfile(active);
}

export function deleteProfile(id) {
  const target = _store.profiles.find((p) => p.id === String(id));
  if (!target || target.isPrimary || _store.profiles.length <= 1) {
    return false;
  }
  _store.profiles = _store.profiles.filter((p) => p.id !== target.id);
  if (_store.activeProfileId === target.id) {
    _store.activeProfileId = _store.profiles[0].id;
  }
  saveStore();
  return true;
}

export function getProfileTastePayload(profileOrNull = null, catalogMovies = []) {
  const p = profileOrNull || _getActiveRef();
  const explicitGenres = Array.isArray(p.favoriteGenres) ? p.favoriteGenres.filter(Boolean) : [];
  const derivedGenres = getTopAffinityGenres(catalogMovies, 4, p);
  const combinedGenres = explicitGenres.length
    ? explicitGenres
    : derivedGenres;

  return {
    favorite_genres: combinedGenres,
    era_preference: p.eraPreference || "modern_2000",
    liked_movie_ids: [...(p.likes || [])],
    disliked_movie_ids: [...(p.dislikes || [])],
  };
}

/* ---------- Acciones sobre el Perfil Activo ---------- */
export function setProfileName(name) {
  const active = _getActiveRef();
  const cleaned = String(name || "").trim().slice(0, 28);
  active.name = cleaned || "Invitado";
  saveStore();
  return active.name;
}

export function resetProfile() {
  const active = _getActiveRef();
  active.watchlist = [];
  active.watched = [];
  active.likes = [];
  active.dislikes = [];
  active.snapshots = {};
  saveStore();
  return cloneProfile(active);
}

export function loadDemoProfile(catalogMovies = []) {
  const active = _getActiveRef();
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

  const liked = pick(["Interstellar", "Dune", "Inception"], 0, 3);
  const watchlist = pick(["Spider-Man: Into the Spider-Verse", "Oppenheimer", "Arrival"], 3, 3);
  const watched = pick(["The Dark Knight", "The Matrix", "Top Gun: Maverick"], 6, 3);
  const disliked = pick(["The Room"], 9, 1);

  active.likes = liked.map((m) => Number(m.movieId));
  active.watchlist = watchlist.map((m) => Number(m.movieId));
  active.watched = watched.map((m) => Number(m.movieId));
  active.dislikes = disliked.map((m) => Number(m.movieId));
  active.snapshots = {};

  [...liked, ...watchlist, ...watched, ...disliked].forEach((m) => rememberSnapshot(active, m));
  saveStore();
  return cloneProfile(active);
}

export function isInWatchlist(movieId) {
  return _getActiveRef().watchlist.includes(Number(movieId));
}

export function isWatched(movieId) {
  return _getActiveRef().watched.includes(Number(movieId));
}

export function getReaction(movieId) {
  const active = _getActiveRef();
  const id = Number(movieId);
  if (active.likes.includes(id)) return "like";
  if (active.dislikes.includes(id)) return "dislike";
  return null;
}

export function toggleWatchlist(movie) {
  const active = _getActiveRef();
  const id = Number(movie.movieId);
  const idx = active.watchlist.indexOf(id);
  let isActive = false;
  if (idx >= 0) {
    active.watchlist.splice(idx, 1);
  } else {
    active.watchlist.unshift(id);
    rememberSnapshot(active, movie);
    isActive = true;
  }
  pruneOrphanSnapshots(active);
  saveStore();
  return { active: isActive };
}

export function toggleWatched(movie) {
  const active = _getActiveRef();
  const id = Number(movie.movieId);
  const idx = active.watched.indexOf(id);
  let isActive = false;
  if (idx >= 0) {
    active.watched.splice(idx, 1);
  } else {
    active.watched.unshift(id);
    rememberSnapshot(active, movie);
    isActive = true;
  }
  pruneOrphanSnapshots(active);
  saveStore();
  return { active: isActive };
}

export function toggleLike(movie) {
  const active = _getActiveRef();
  const id = Number(movie.movieId);
  const idx = active.likes.indexOf(id);
  let isActive = false;
  if (idx >= 0) {
    active.likes.splice(idx, 1);
  } else {
    active.likes.unshift(id);
    active.dislikes = active.dislikes.filter((x) => x !== id);
    rememberSnapshot(active, movie);
    isActive = true;
  }
  pruneOrphanSnapshots(active);
  saveStore();
  return { active: isActive };
}

export function toggleDislike(movie) {
  const active = _getActiveRef();
  const id = Number(movie.movieId);
  const idx = active.dislikes.indexOf(id);
  let isActive = false;
  if (idx >= 0) {
    active.dislikes.splice(idx, 1);
  } else {
    active.dislikes.unshift(id);
    active.likes = active.likes.filter((x) => x !== id);
    rememberSnapshot(active, movie);
    isActive = true;
  }
  pruneOrphanSnapshots(active);
  saveStore();
  return { active: isActive };
}

export function getLibraryCounts(profileOrNull = null) {
  const p = profileOrNull || _getActiveRef();
  const uniqueTotal = new Set([
    ...p.watchlist,
    ...p.watched,
    ...p.likes,
    ...p.dislikes,
  ]).size;

  return {
    watchlist: p.watchlist.length,
    watched: p.watched.length,
    likes: p.likes.length,
    dislikes: p.dislikes.length,
    total: uniqueTotal,
  };
}

export function getLibraryMovies(listKey, catalogMovies = [], profileOrNull = null) {
  const p = profileOrNull || _getActiveRef();
  const ids = Array.isArray(p[listKey]) ? p[listKey] : [];
  const catalogMap = new Map(catalogMovies.map((m) => [Number(m.movieId), m]));
  return ids
    .map((id) => catalogMap.get(Number(id)) || p.snapshots[String(id)] || null)
    .filter(Boolean);
}

export function getTopAffinityGenres(catalogMovies = [], limit = 4, profileOrNull = null) {
  const p = profileOrNull || _getActiveRef();
  const catalogMap = new Map(catalogMovies.map((m) => [Number(m.movieId), m]));
  const scores = new Map();

  if (Array.isArray(p.favoriteGenres)) {
    p.favoriteGenres.forEach((g, idx) => {
      if (g) scores.set(g, (scores.get(g) || 0) + (3.2 - idx * 0.15));
    });
  }

  const applyWeight = (ids, weight) => {
    (ids || []).forEach((id) => {
      const movie = catalogMap.get(Number(id)) || (p.snapshots && p.snapshots[String(id)]);
      if (!movie || !Array.isArray(movie.genres)) return;
      movie.genres.forEach((g) => {
        scores.set(g, (scores.get(g) || 0) + weight);
      });
    });
  };

  applyWeight(p.likes, 3);
  applyWeight(p.watchlist, 2);
  applyWeight(p.watched, 1);
  applyWeight(p.dislikes, -2);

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
