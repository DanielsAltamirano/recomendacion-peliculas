/**
 * Módulo de visualizaciones interactivas con Chart.js para Cine Plus.
 * Sincronizado con tokens de diseño Apple / Google y modo Dark / Light.
 */

const chartRegistry = {};

const FONT_FAMILY = "'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif";

function getThemeColors() {
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  return {
    isDark,
    text: isDark ? "#a1a1aa" : "#4b5563",
    textStrong: isDark ? "#f5f5f7" : "#1d1d1f",
    grid: isDark ? "rgba(255, 255, 255, 0.06)" : "rgba(15, 23, 42, 0.06)",
    tooltipBg: isDark ? "rgba(18, 18, 24, 0.96)" : "rgba(255, 255, 255, 0.97)",
    tooltipBorder: isDark ? "rgba(255, 255, 255, 0.14)" : "rgba(15, 23, 42, 0.12)",
    blue: isDark ? "#0a84ff" : "#0071e3",
    indigo: isDark ? "#7d7aff" : "#6366f1",
    emerald: isDark ? "#30d158" : "#16a34a",
    amber: isDark ? "#ffd60a" : "#d97706",
    rose: isDark ? "#ff453a" : "#dc2626",
    slate: isDark ? "#64748b" : "#94a3b8",
  };
}

function baseOptions(c, extra = {}) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: {
      duration: 500,
      easing: "easeOutQuart",
    },
    plugins: {
      legend: {
        labels: {
          color: c.text,
          font: { family: FONT_FAMILY, size: 12, weight: "600" },
          usePointStyle: true,
          boxWidth: 8,
          boxHeight: 8,
        },
        ...(extra.legend || {}),
      },
      tooltip: {
        backgroundColor: c.tooltipBg,
        titleColor: c.textStrong,
        bodyColor: c.text,
        borderColor: c.tooltipBorder,
        borderWidth: 1,
        cornerRadius: 12,
        padding: 12,
        titleFont: { family: FONT_FAMILY, size: 13, weight: "700" },
        bodyFont: { family: FONT_FAMILY, size: 12, weight: "500" },
        displayColors: true,
        boxPadding: 5,
      },
    },
    ...extra.root,
  };
}

function mountChart(key, canvasId, config) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) return;
  if (chartRegistry[key]) {
    chartRegistry[key].destroy();
  }
  chartRegistry[key] = new Chart(canvas.getContext("2d"), config);
}

export function renderRatingDistributionChart(dist) {
  const c = getThemeColors();
  const opts = baseOptions(c);
  mountChart("ratingDist", "chartRatingDist", {
    type: "bar",
    data: {
      labels: dist.labels,
      datasets: [
        {
          type: "bar",
          label: "Frecuencia Observada",
          data: dist.observed_counts,
          backgroundColor: `${c.blue}99`,
          borderColor: c.blue,
          borderWidth: 1,
          borderRadius: 8,
        },
        {
          type: "line",
          label: "Curva Normal Teórica",
          data: dist.normal_pdf_scaled,
          borderColor: c.amber,
          backgroundColor: c.amber,
          borderWidth: 2.5,
          tension: 0.42,
          pointRadius: 3,
          pointHoverRadius: 5,
        },
      ],
    },
    options: {
      ...opts,
      scales: {
        x: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11 } },
          grid: { display: false },
          border: { display: false },
        },
        y: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11 } },
          grid: { color: c.grid },
          border: { display: false },
        },
      },
    },
  });
}

export function renderGenreRatingsChart(genreRatings) {
  const c = getThemeColors();
  const opts = baseOptions(c, { legend: { display: false } });
  const vals = genreRatings.map((g) => Number(g.avg));
  const minVal = vals.length ? Math.max(0, Math.floor((Math.min(...vals) - 0.6) * 2) / 2) : 2.8;
  const maxVal = vals.length ? Math.ceil((Math.max(...vals) + 0.4) * 2) / 2 : 4.2;
  mountChart("genreRatings", "chartGenreRatings", {
    type: "bar",
    data: {
      labels: genreRatings.map((g) => g.genre),
      datasets: [
        {
          label: "Rating Promedio",
          data: vals,
          backgroundColor: `${c.indigo}cc`,
          borderRadius: 7,
        },
      ],
    },
    options: {
      ...opts,
      indexAxis: "y",
      scales: {
        x: {
          min: minVal,
          max: maxVal,
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11 } },
          grid: { color: c.grid },
          border: { display: false },
        },
        y: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11, weight: "600" } },
          grid: { display: false },
          border: { display: false },
        },
      },
    },
  });
}

export function renderBayesianFactorsChart(factors) {
  const c = getThemeColors();
  const opts = baseOptions(c, { legend: { display: false } });
  mountChart("bayesFactors", "chartBayesFactors", {
    type: "bar",
    data: {
      labels: factors.map((f) => f.factor),
      datasets: [
        {
          label: "Contribución (%)",
          data: factors.map((f) => f.impact),
          backgroundColor: factors.map((f) => (f.impact >= 0 ? `${c.emerald}cc` : `${c.rose}cc`)),
          borderRadius: 7,
        },
      ],
    },
    options: {
      ...opts,
      indexAxis: "y",
      scales: {
        x: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11 } },
          grid: { color: c.grid },
          border: { display: false },
        },
        y: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11, weight: "600" } },
          grid: { display: false },
          border: { display: false },
        },
      },
    },
  });
}

export function renderRankingComparisonChart(comp) {
  const c = getThemeColors();
  const opts = baseOptions(c);
  mountChart("rankingComp", "chartRankingComp", {
    type: "bar",
    data: {
      labels: comp.labels,
      datasets: [
        {
          label: "Baseline Popularidad",
          data: comp.baseline_popularity.map((v) => +(v * 100).toFixed(1)),
          backgroundColor: `${c.slate}99`,
          borderRadius: 7,
        },
        {
          label: "Filtrado por Contenido",
          data: comp.content_based.map((v) => +(v * 100).toFixed(1)),
          backgroundColor: `${c.indigo}cc`,
          borderRadius: 7,
        },
        {
          label: "KNN Similitud Coseno",
          data: comp.knn_cosine.map((v) => +(v * 100).toFixed(1)),
          backgroundColor: `${c.emerald}dd`,
          borderRadius: 7,
        },
      ],
    },
    options: {
      ...opts,
      scales: {
        x: {
          ticks: { color: c.text, font: { family: FONT_FAMILY, size: 11, weight: "600" } },
          grid: { display: false },
          border: { display: false },
        },
        y: {
          max: 100,
          ticks: {
            color: c.text,
            font: { family: FONT_FAMILY, size: 11 },
            callback: (v) => `${v}%`,
          },
          grid: { color: c.grid },
          border: { display: false },
        },
      },
    },
  });
}

export function refreshAllChartThemes(cachedState) {
  if (cachedState.probSummary) {
    renderRatingDistributionChart(cachedState.probSummary.rating_distribution);
    renderGenreRatingsChart(cachedState.probSummary.genre_avg_ratings);
  }
  if (cachedState.lastBayesResult) {
    renderBayesianFactorsChart(cachedState.lastBayesResult.factor_contributions);
  }
  if (cachedState.mlEval) {
    renderRankingComparisonChart(cachedState.mlEval.ranking_comparison);
  }
}

export function resizeAllCharts() {
  Object.values(chartRegistry).forEach((chart) => {
    if (chart && typeof chart.resize === "function") {
      chart.resize();
    }
  });
}
