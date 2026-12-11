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
};
