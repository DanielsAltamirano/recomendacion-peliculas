/**
 * Cliente HTTP desacoplado para conectar el Dashboard con el backend FastAPI.
 */
const API_BASE = "";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`HTTP ${res.status}: ${text}`);
  }
  return res.json();
}

export const ApiClient = {
  getHealth: () => request("/api/health"),
  getGenres: () => request("/api/genres"),
  getMovies: (q = "", genre = "", limit = 40) => {
    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (genre) params.set("genre", genre);
    params.set("limit", String(limit));
    return request(`/api/movies?${params.toString()}`);
  },
  getCatalog: ({
    q = "",
    genre = "",
    sort = "popular_desc",
    watchFilter = "all",
    watchedIds = [],
    page = 1,
    pageSize = 30,
  } = {}) => {
    const params = new URLSearchParams();
    if (q) params.set("q", q);
    if (genre && genre !== "Todos") params.set("genre", genre);
    params.set("sort", sort);
    params.set("watch_filter", watchFilter);
    if (watchFilter !== "all" && watchedIds.length) {
      params.set("watched_ids", watchedIds.join(","));
    }
    params.set("page", String(page));
    params.set("page_size", String(pageSize));
    return request(`/api/catalog?${params.toString()}`);
  },
  resolvePoster: ({ tmdbId = null, imdbId = null, title, year = null }) => {
    const params = new URLSearchParams();
    params.set("title", title);
    if (tmdbId) params.set("tmdb_id", String(tmdbId));
    if (imdbId) params.set("imdb_id", String(imdbId));
    if (year) params.set("year", String(year));
    return request(`/api/poster?${params.toString()}`);
  },
  getRecommendations: (payload) =>
    request("/api/recommendations", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getProbabilisticSummary: () => request("/api/probabilistic/summary"),
  inferProbabilistic: (payload) =>
    request("/api/probabilistic/infer", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getMLEvaluation: () => request("/api/ml/evaluation"),
  predictML: (payload) =>
    request("/api/ml/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  translateText: (text, sourceLang = "en", targetLang = "es") =>
    request("/api/translate", {
      method: "POST",
      body: JSON.stringify({
        text,
        source_lang: sourceLang,
        target_lang: targetLang,
      }),
    }),
};
