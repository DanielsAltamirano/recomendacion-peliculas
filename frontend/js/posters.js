/**
 * Generador memoizado de carátulas cinematográficas SVG editoriales para Cine Plus.
 * Si TMDB devuelve `poster_url`, se usa la imagen real; si no hay API Key o falla la red,
 * se genera (y cachea en memoria) un póster editorial de alta definición basado en género, año y título.
 */

const GENRE_PALETTES = {
  "Sci-Fi": ["#070b14", "#0a4c86", "#38bdf8"],
  "Science Fiction": ["#070b14", "#0a4c86", "#38bdf8"],
  "Action": ["#140a0a", "#991b1b", "#fb923c"],
  "Drama": ["#0f0f24", "#3730a3", "#a5b4fc"],
  "Crime": ["#0b0f17", "#334155", "#fbbf24"],
  "Comedy": ["#191207", "#b45309", "#fde047"],
  "Animation": ["#071318", "#5b21b6", "#34d399"],
  "Adventure": ["#041b15", "#047857", "#6ee7b7"],
  "Thriller": ["#08080c", "#6b1111", "#f87171"],
  "Mystery": ["#0f0d1b", "#3730a3", "#c084fc"],
  "Romance": ["#1f071c", "#be185d", "#f9a8d4"],
  "Horror": ["#070709", "#7f1d1d", "#ef4444"],
  "Fantasy": ["#0e0c24", "#5b21b6", "#38bdf8"],
  "War": ["#12100e", "#44403c", "#d6d3d1"],
  "Documentary": ["#071618", "#0f766e", "#5eead4"],
  "Children": ["#0c1938", "#1d4ed8", "#93c5fd"],
  "Family": ["#0c1938", "#1d4ed8", "#93c5fd"],
  "History": ["#1c140d", "#78350f", "#fcd34d"],
  "Music": ["#170b24", "#7e22ce", "#f472b6"],
  "Western": ["#1a120b", "#7c2d12", "#fdba74"],
  "Foreign": ["#0a1612", "#0f766e", "#99f6e4"],
  "TV Movie": ["#111827", "#1e40af", "#93c5fd"],
};

const _POSTER_CACHE = new Map();
let _svgUidCounter = 0;

function escapeXml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function wrapTitle(title, maxChars = 15) {
  const words = String(title || "Película").split(/\s+/);
  const lines = [];
  let current = "";
  for (const w of words) {
    if ((current + " " + w).trim().length <= maxChars) {
      current = (current + " " + w).trim();
    } else {
      if (current) lines.push(current);
      current = w;
    }
    if (lines.length === 3) break;
  }
  if (current && lines.length < 3) lines.push(current);
  return lines;
}

export function generateFallbackPoster(movie) {
  const cacheKey = `${movie?.movieId ?? "m"}-${movie?.title ?? ""}-${movie?.year ?? ""}`;
  if (_POSTER_CACHE.has(cacheKey)) {
    return _POSTER_CACHE.get(cacheKey);
  }

  _svgUidCounter += 1;
  const uid = movie?.movieId != null ? `${movie.movieId}_${_svgUidCounter}` : `u_${_svgUidCounter}`;

  const primaryGenre = (movie?.genres && movie.genres[0]) || "Drama";
  const [c1, c2, c3] = GENRE_PALETTES[primaryGenre] || ["#090c14", "#1d4ed8", "#60a5fa"];
  const titleLines = wrapTitle(movie?.title || "Película");
  const rating = movie?.avg_rating ? Number(movie.avg_rating).toFixed(1) : "4.0";
  const year = movie?.year || "2000";

  const titleSvg = titleLines
    .map(
      (line, idx) =>
        `<text x="28" y="${302 + idx * 34}" fill="#ffffff" font-family="'Plus Jakarta Sans', Inter, -apple-system, sans-serif" font-size="25" font-weight="800" letter-spacing="-0.6">${escapeXml(
          line
        )}</text>`
    )
    .join("");

  const svg = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 320 480">
  <defs>
    <linearGradient id="bg-${uid}" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="${c1}"/>
      <stop offset="58%" stop-color="${c2}"/>
      <stop offset="100%" stop-color="#050507"/>
    </linearGradient>
    <radialGradient id="glow-${uid}" cx="78%" cy="20%" r="58%">
      <stop offset="0%" stop-color="${c3}" stop-opacity="0.46"/>
      <stop offset="100%" stop-color="${c3}" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="fade-${uid}" x1="0" y1="0.42" x2="0" y2="1">
      <stop offset="0%" stop-color="#050507" stop-opacity="0"/>
      <stop offset="100%" stop-color="#050507" stop-opacity="0.94"/>
    </linearGradient>
  </defs>
  <rect width="320" height="480" fill="url(#bg-${uid})"/>
  <rect width="320" height="480" fill="url(#glow-${uid})"/>
  <g opacity="0.16" stroke="#ffffff" stroke-width="0.6">
    <line x1="28" y1="0" x2="28" y2="480"/>
    <line x1="292" y1="0" x2="292" y2="480"/>
    <line x1="0" y1="120" x2="320" y2="120"/>
  </g>
  <circle cx="248" cy="96" r="76" fill="none" stroke="${c3}" stroke-opacity="0.24" stroke-width="1.2"/>
  <circle cx="248" cy="96" r="48" fill="none" stroke="${c3}" stroke-opacity="0.34" stroke-width="1"/>
  <circle cx="248" cy="96" r="14" fill="${c3}" fill-opacity="0.18"/>
  <rect width="320" height="480" fill="url(#fade-${uid})"/>
  <text x="28" y="264" fill="${c3}" font-family="'Plus Jakarta Sans', Inter, sans-serif" font-size="11.5" font-weight="700" letter-spacing="2.4">${escapeXml(
    primaryGenre.toUpperCase()
  )} · ${escapeXml(year)}</text>
  ${titleSvg}
  <line x1="28" y1="422" x2="292" y2="422" stroke="#ffffff" stroke-opacity="0.16"/>
  <text x="28" y="448" fill="#cbd5e1" font-family="'Plus Jakarta Sans', Inter, sans-serif" font-size="11" font-weight="700" letter-spacing="1.6">CINE PLUS</text>
  <text x="292" y="448" text-anchor="end" fill="#ffd60a" font-family="'Plus Jakarta Sans', Inter, sans-serif" font-size="13" font-weight="800">★ ${rating}</text>
</svg>`;

  const uri = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  _POSTER_CACHE.set(cacheKey, uri);
  return uri;
}

export function resolvePosterUrl(movie) {
  return movie?.poster_url || generateFallbackPoster(movie);
}
