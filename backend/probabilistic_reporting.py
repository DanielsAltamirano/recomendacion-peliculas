"""Informes reproducibles del modelo probabilístico y de sus análisis de apoyo.

Recibe resultados ya calculados; no reentrena modelos ni consulta las fuentes.
Todos los archivos se escriben dentro de reports/probabilistic del staging.
"""
from __future__ import annotations

import csv
import math
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODEL_NAMES = {
    "baseline_prior": "Prevalencia de entrenamiento",
    "naive_bayes_raw": "Naive Bayes original",
    "naive_bayes_calibrated": "Naive Bayes calibrado",
}
COLORS = {"baseline_prior": "#64748b", "naive_bayes_raw": "#dc782d", "naive_bayes_calibrated": "#176b93"}


def _number(value, digits: int = 4) -> str:
    if value is None or not math.isfinite(float(value)):
        return "No estimable"
    if value != 0 and abs(value) < 10 ** (-digits):
        return f"{value:.3g}"
    return f"{value:.{digits}f}"


def _interval(values, digits: int = 4) -> str:
    if not values or any(x is None for x in values):
        return "No estimable"
    return "[" + "; ".join(_number(x, digits) for x in values) + "]"


def _csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _markdown_table(headers: list[str], rows: list[list]) -> str:
    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(cell(value) for value in row) + " |" for row in rows),
    ])


def _save(fig, path: Path, caption: str = "") -> None:
    bottom = 0
    if caption:
        width = max(60, int(fig.get_figwidth() * 14))
        caption = "\n".join(textwrap.fill(line, width=width) for line in caption.splitlines())
        bottom = (0.19 * len(caption.splitlines()) + .14) / fig.get_figheight()
        fig.text(.02, .012, caption, ha="left", va="bottom", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, bottom, 1, .95))
    fig.savefig(path, dpi=160, facecolor="white", metadata={"Software": "Pelis-CienciaDatos"})
    plt.close(fig)


def _distribution_figures(folder: Path, statistics: dict) -> None:
    normal, binomial, poisson = (statistics[name] for name in ("normal", "binomial", "poisson"))
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    fig.suptitle("Distribuciones candidatas · datos de entrenamiento", fontsize=17, fontweight="bold")
    counts = np.asarray(normal["histogram"]["counts"])
    edges = np.asarray(normal["histogram"]["edges"])
    if counts.sum():
        axes[0].bar(edges[:-1], counts / (counts.sum() * np.diff(edges)), width=np.diff(edges),
                    align="edge", color="#93c5dd", edgecolor="white", label="Notas observadas")
    axes[0].plot(normal["grid"]["x"], normal["grid"]["pdf"], color="#b45309", lw=2.2, label="Normal ajustada")
    normal_p = (normal.get("goodness_of_fit") or {}).get("p_value")
    axes[0].set(title=f"Normal · p KS = {_number(normal_p, 3)}", xlabel="Nota media TMDB", ylabel="Densidad", xlim=(0, 10))
    axes[0].legend(fontsize=9)
    axes[1].bar(binomial["pmf"]["k"], binomial["pmf"]["probability"], color="#176b93")
    axes[1].set(title=f"Binomial · n = {binomial['trials']}, p = {binomial['p']:.3f}",
                xlabel="Películas con nota alta", ylabel="Probabilidad", xticks=binomial["pmf"]["k"])
    observed = np.asarray([row["observed"] for row in poisson["month_series"]])
    values, frequencies = np.unique(observed, return_counts=True)
    axes[2].bar(values, frequencies / len(observed), width=.95, color="#cbd5e1", label="Frecuencia mensual observada")
    pmf = poisson["reference_pmf"]
    axes[2].plot(pmf["k"], pmf["probability"], color="#b45309", lw=2, label="Poisson de un mes medio")
    axes[2].set(title=f"Poisson · media mensual = {poisson['mean_per_month']:.2f}",
                xlabel="Estrenos representados por mes", ylabel="Masa / frecuencia relativa")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    _save(fig, folder / "01_distributions.png",
          "Normal y Poisson son candidatos comprobados; Binomial es un escenario hipotético. "
          f"Cola Poisson omitida por encima de k = {pmf['k'][-1]}: {pmf['tail_probability_above_max_k']:.3g}.")

    fig, axis = plt.subplots(figsize=(13, 5.5))
    fig.suptitle("Estrenos representados en entrenamiento por mes", fontsize=17, fontweight="bold")
    positions = np.arange(len(observed))
    axis.plot(positions, observed, color="#176b93", lw=1.4, label="Conteo observado")
    axis.plot(positions, [row["expected"] for row in poisson["month_series"]], color="#dc782d", lw=2,
              label="Esperado con tasa diaria constante")
    ticks = positions[::24]
    axis.set(xticks=ticks, xticklabels=[poisson["month_series"][i]["month"] for i in ticks],
             xlabel="Mes del estreno", ylabel="Películas del subconjunto de entrenamiento", ylim=(0, None))
    axis.grid(alpha=.2)
    axis.legend(loc="upper left")
    goodness = poisson.get("goodness_of_fit") or {}
    _save(fig, folder / "02_release_counts.png",
          f"{poisson['months']} meses completos; se incluyen meses sin observaciones. "
          f"Prueba Poisson con exposición por días: p = {_number(goodness.get('p_value'), 3)}. No son conteos de toda la industria.")


def _conditional_figure(folder: Path, statistics: dict) -> None:
    rows = sorted(statistics["conditional_probabilities"], key=lambda row: row["posterior_mean"])
    fig, axis = plt.subplots(figsize=(11.5, max(5, .37 * len(rows) + 2.3)))
    fig.suptitle("Frecuencia de nota alta condicionada al género", fontsize=17, fontweight="bold")
    means = np.asarray([row["posterior_mean"] for row in rows])
    low = np.asarray([row["credible_interval_95"][0] for row in rows])
    high = np.asarray([row["credible_interval_95"][1] for row in rows])
    y = np.arange(len(rows))
    axis.errorbar(means, y, xerr=np.vstack([means - low, high - means]), fmt="o", color="#176b93", capsize=3)
    axis.axvline(statistics["sample"]["high_rating_frequency"], color="#dc782d", ls="--", label="Frecuencia global de entrenamiento")
    axis.set(yticks=y, yticklabels=[f"{row['genre']}  ·  n = {row['n']:,}" for row in rows],
             xlabel="Media posterior e intervalo creíble marginal del 95 %", xlim=(0, 1))
    axis.grid(axis="x", alpha=.2)
    axis.legend(loc="lower right", fontsize=9)
    _save(fig, folder / "03_genre_conditionals.png",
          "Prior Beta(1,1). Una película puede pertenecer a varios géneros. "
          "Los intervalos describen tasas de grupo; no incertidumbre individual ni cobertura simultánea.")


def _evaluation_figures(folder: Path, evaluation: dict) -> None:
    models = evaluation["models"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.7))
    fig.suptitle("Discriminación en el conjunto de prueba reservado", fontsize=17, fontweight="bold")
    for name, metrics in models.items():
        curve = evaluation["curves"][name]
        style = "--" if name == "naive_bayes_raw" else "-"
        axes[0].plot(curve["fpr"], curve["tpr"], color=COLORS[name], ls=style, lw=2,
                     label=f"{MODEL_NAMES[name]} · AUC {metrics['roc_auc']:.3f}")
        if name == "baseline_prior":
            axes[1].axhline(metrics["average_precision"], color=COLORS[name], lw=1.6,
                            label=f"{MODEL_NAMES[name]} · AP {metrics['average_precision']:.3f}")
        else:
            axes[1].step(curve["recall"], curve["precision"], where="post", color=COLORS[name], ls=style, lw=1.7,
                         label=f"{MODEL_NAMES[name]} · AP {metrics['average_precision']:.3f}")
    axes[0].set(title="ROC", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos")
    axes[1].set(title="Precisión–exhaustividad", xlabel="Exhaustividad (recall)", ylabel="Precisión")
    for axis in axes:
        axis.set(xlim=(0, 1), ylim=(0, 1.02))
        axis.grid(alpha=.2)
        axis.legend(loc="lower right" if axis is axes[0] else "upper right", fontsize=8)
    _save(fig, folder / "04_roc_pr.png",
          "Original y calibrado son dos salidas del mismo clasificador. AP resume precisión media; "
          "el umbral de decisión no modifica estas curvas.")

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 9), gridspec_kw={"height_ratios": [2.2, 1]})
    fig.suptitle("Calibración y distribución de probabilidades en prueba", fontsize=17, fontweight="bold")
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", ls=":", label="Calibración ideal")
    for offset, (name, bins) in enumerate(evaluation["reliability"].items()):
        filled = [row for row in bins if row["n"]]
        probability = np.asarray([row["mean_probability"] for row in filled])
        frequency = np.asarray([row["observed_fraction"] for row in filled])
        bounds = np.asarray([row["observed_wilson95"] for row in filled])
        axes[0].errorbar(probability, frequency,
                         yerr=np.maximum(0, np.vstack([frequency - bounds[:, 0], bounds[:, 1] - frequency])),
                         fmt="o--" if name == "naive_bayes_raw" else "o-", color=COLORS[name],
                         capsize=3, ms=5, lw=1.5, label=MODEL_NAMES[name])
        centers = np.asarray([(row["lower"] + row["upper"]) / 2 for row in bins])
        width = (bins[0]["upper"] - bins[0]["lower"]) * .25
        axes[1].bar(centers + (offset - 1) * width, [row["n"] for row in bins], width=width,
                    color=COLORS[name], alpha=.9, label=MODEL_NAMES[name])
    axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel="Probabilidad media predicha por intervalo",
                ylabel="Fracción observada de notas altas")
    axes[0].legend(loc="upper left", fontsize=9)
    axes[1].set(xlim=(0, 1), xlabel="Intervalos de probabilidad predicha", ylabel="Películas", xticks=np.linspace(0, 1, 11))
    for axis in axes:
        axis.grid(alpha=.2, axis="y")
    _save(fig, folder / "05_calibration.png",
          "Diez intervalos fijos. Barras verticales: Wilson 95 % para la frecuencia observada; cobertura marginal.\n"
          "Los intervalos vacíos no aparecen en la curva. Las frecuencias agregadas no garantizan una probabilidad individual.")

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5))
    fig.suptitle("Matrices de confusión en prueba", fontsize=17, fontweight="bold")
    maximum = max(max(max(row) for row in m["confusion_matrix"]) for m in models.values())
    for axis, (name, metrics) in zip(axes, models.items()):
        matrix = np.asarray(metrics["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, maximum))
        for i in range(2):
            for j in range(2):
                axis.text(j, i, f"{int(matrix[i, j]):,}", ha="center", va="center", fontsize=21,
                          color="white" if matrix[i, j] > maximum * .5 else "#0f172a")
        axis.set(title=f"{MODEL_NAMES[name]}\nn = {metrics['rows']:,}", xlabel="Clase predicha", ylabel="Clase observada",
                 xticks=[0, 1], yticks=[0, 1], xticklabels=["Otra (0)", "Alta (1)"], yticklabels=["Otra (0)", "Alta (1)"])
        axis.tick_params(length=0)
    threshold = next(iter(models.values()))["decision_threshold"]
    _save(fig, folder / "06_confusion.png",
          f"Predicción alta cuando p ≥ {threshold:g}. Filas: clase real; columnas: clase predicha. "
          "La decisión usa un umbral fijado antes de evaluar prueba.")


def _write_tables(folder: Path, artifact: dict, evaluation: dict, statistics: dict) -> None:
    _csv(folder / "model_metrics.csv", [{"output": key, **{k: v for k, v in values.items() if not isinstance(v, (dict, list))}}
                                           for key, values in evaluation["models"].items()])
    _csv(folder / "partitions.csv", [{"partition": name, **values} for name, values in evaluation["partitions"].items()])
    _csv(folder / "genre_conditionals.csv", [
        {**{k: row[k] for k in ("genre", "n", "high_rating", "other_rating", "frequency", "posterior_mean", "sample_share")},
         "credible_low": row["credible_interval_95"][0], "credible_high": row["credible_interval_95"][1]}
        for row in statistics["conditional_probabilities"]])
    _csv(folder / "genre_tests.csv", [
        {**{k: row.get(k) for k in ("genre", "n", "method", "statistic", "p_value", "p_value_holm", "reject_after_holm", "minimum_expected", "cramers_v", "holm_family_size")},
         "present_high": row["table"][0][0], "present_other": row["table"][0][1],
         "absent_high": row["table"][1][0], "absent_other": row["table"][1][1]}
        for row in statistics["genre_tests"]])
    numeric_rows = []
    for feature, specification in artifact["encoder"]["numeric"].items():
        numeric_rows.append({"feature": feature, "category": 0, "lower_inclusive": "missing", "upper_exclusive": "missing",
                             "training_minimum": specification["minimum"], "training_maximum": specification["maximum"],
                             "missing_training_rows": specification["missing_training_rows"]})
        edges = ["-infinity", *specification["edges"], "infinity"]
        for index in range(len(edges) - 1):
            numeric_rows.append({"feature": feature, "category": index + 1,
                                 "lower_inclusive": edges[index], "upper_exclusive": edges[index + 1],
                                 "training_minimum": specification["minimum"], "training_maximum": specification["maximum"]})
    _csv(folder / "numeric_bins.csv", numeric_rows)
    _csv(folder / "reliability.csv", [{"output": name, **{k: v for k, v in row.items() if k != "observed_wilson95"},
                                       "wilson_low": row["observed_wilson95"][0], "wilson_high": row["observed_wilson95"][1]}
                                      for name, bins in evaluation["reliability"].items() for row in bins])
    _csv(folder / "monthly_counts.csv", statistics["poisson"]["month_series"])


def _write_report(path: Path, artifact: dict, evaluation: dict, statistics: dict) -> None:
    config, cohort = evaluation["config"], evaluation["cohort"]
    models, partitions = evaluation["models"], evaluation["partitions"]
    uncertainty = evaluation["uncertainty"]
    normal, binomial, poisson = (statistics[name] for name in ("normal", "binomial", "poisson"))
    welch = statistics["welch_test"]
    genre_tests = statistics["genre_tests"]
    estimable = [row for row in genre_tests if row.get("p_value") is not None]
    rejected = sum(bool(row.get("reject_after_holm")) for row in estimable)
    normal_test, poisson_test = normal.get("goodness_of_fit") or {}, poisson.get("goodness_of_fit") or {}
    metric_names = {"roc_auc": "ROC AUC", "average_precision": "Precisión media (AP)", "accuracy": "Exactitud",
                    "balanced_accuracy": "Exactitud balanceada", "precision": "Precisión", "recall": "Exhaustividad",
                    "f1": "F1", "brier": "Brier", "log_loss": "Pérdida logarítmica"}
    metric_table = _markdown_table(["Métrica de prueba", *MODEL_NAMES.values()],
        [[title, *[_number(models[name][key]) for name in MODEL_NAMES]] for key, title in metric_names.items()])
    partition_table = _markdown_table(["Partición", "Películas", "Nota alta", "Fracción de nota alta", "Uso"],
        [[name, f"{row['rows']:,}", f"{row['positive_rows']:,}", _number(row['positive_fraction']),
          {"train": "Codificación, modelo y estadísticas", "calibration": "Ajuste de la sigmoide", "test": "Evaluación reservada"}[name]]
         for name, row in partitions.items()])
    exclusion_labels = {"insufficient_votes": "Votos insuficientes o ausentes", "missing_rating": "Nota ausente",
                        "missing_release_date": "Fecha de estreno ausente", "release_after_snapshot": "Estreno posterior al corte"}
    exclusions = _markdown_table(["Primer motivo de exclusión", "Películas"],
        [[exclusion_labels.get(name, name), f"{count:,}"] for name, count in cohort["excluded_by_first_reason"].items()])
    descriptives = _markdown_table(["Variable", "n disponible", "Media", "Mediana", "Desv. muestral", "Q25", "Q75"],
        [[name, row["n"], *[_number(row[k], 3) for k in ("mean", "median", "std_sample", "q25", "q75")]]
         for name, row in statistics["descriptives"].items()])
    conditional_table = _markdown_table(["Género", "n", "Alta", "Frecuencia", "Media posterior", "Intervalo creíble 95 %"],
        [[row["genre"], row["n"], row["high_rating"], _number(row["frequency"]), _number(row["posterior_mean"]), _interval(row["credible_interval_95"])]
         for row in statistics["conditional_probabilities"]])
    tests_table = _markdown_table(["Género", "Prueba", "p", "p Holm", "Rechazo tras Holm", "V de Cramér"],
        [[row["genre"], row["method"], _number(row.get("p_value")), _number(row.get("p_value_holm")),
          "Sí" if row.get("reject_after_holm") else ("No" if row.get("p_value") is not None else "No estimable"),
          _number(row.get("cramers_v"))] for row in genre_tests])
    numeric_table = _markdown_table(["Variable", "Cortes interiores aprendidos", "Ausentes en entrenamiento"],
        [[name, ", ".join(_number(x, 3) for x in row["edges"]) or "Sin cortes", row["missing_training_rows"]]
         for name, row in artifact["encoder"]["numeric"].items()])
    references = statistics["methodology"]["references"]
    if isinstance(references, dict):
        reference_lines = [f"- [{name}]({url})" for name, url in references.items()]
    else:
        reference_lines = [f"- {url}" for url in references]
    reference_lines.extend([
        "- [scikit-learn: CategoricalNB](https://scikit-learn.org/1.8/modules/generated/sklearn.naive_bayes.CategoricalNB.html)",
        "- [scikit-learn: calibración de probabilidades](https://scikit-learn.org/1.8/modules/calibration.html)",
        "- [scikit-learn: CalibratedClassifierCV](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)",
        "- [scikit-learn: métricas de evaluación](https://scikit-learn.org/1.8/modules/model_evaluation.html)",
    ])
    def decision(test):
        if not test:
            return "no estimable"
        return "se rechaza" if test["reject_at_alpha"] else "no se rechaza"
    report = f"""# Modelo probabilístico de calificación de películas

## Objetivo y alcance

El modelo `{artifact['model_id']}` estima la probabilidad de que una película tenga una nota media TMDB **mayor o igual a {config['high_rating_threshold']:g}**, dentro de una cohorte histórica con **al menos {config['minimum_votes']} votos**, fecha de estreno presente y no posterior a **{config['snapshot_date']}**. El umbral de la nota define la etiqueta; el umbral de probabilidad para emitir la clase alta es **{config['decision_threshold']:g}**. Son conceptos distintos.

La salida usa géneros, duración, popularidad y presupuesto. Describe una asociación con la calificación agregada contemporánea a los datos; no predice preferencias personales ni demuestra éxito antes del estreno. La popularidad procede del mismo snapshot que la nota. Este informe se genera a partir de los resultados calculados por el proyecto y las tablas enlazadas contienen sus valores sin redondeo de presentación.

## Cohorte y separación de datos

El catálogo limpio contiene **{cohort['catalogue_rows']:,}** películas; **{cohort['eligible_rows']:,}** cumplen las reglas ({cohort['eligible_catalogue_fraction']:.2%} del catálogo). Hay **{cohort['positive_rows']:,}** películas con nota alta en esta cohorte. Las exclusiones se cuentan por el primer motivo aplicable, de modo que no se duplican:

{exclusions}

La división aleatoria estratificada por etiqueta usa la semilla **{config['random_seed']}**, con fracciones configuradas {config['training_fraction']:.0%}/{config['calibration_fraction']:.0%}/{config['test_fraction']:.0%}. Las particiones son disjuntas por identificador TMDB y cubren exactamente la cohorte. Sus asignaciones quedan guardadas en `models/probabilistic/split_assignments.csv`.

{partition_table}

El vocabulario de géneros, los intervalos numéricos, el clasificador y todas las estadísticas inferenciales se calculan únicamente con entrenamiento. La calibración usa exclusivamente su partición y prueba queda reservada para medir resultados. No se utilizan sus métricas para seleccionar variables, cortes o umbrales. El catálogo completo fue explorado durante el EDA anterior, por lo que esta reserva constituye una validación interna y no un estudio externo independiente.

## Modelo, codificación y calibración

Se entrena **un clasificador CategoricalNB** con suavizado de Laplace **α = {config['laplace_alpha']:g}**. Cada uno de los **{len(artifact['encoder']['genres'])}** géneros observados en entrenamiento se representa por presencia/ausencia. Duración, popularidad y presupuesto se discretizan por cuantiles de entrenamiento, con hasta **{config['numeric_bins']}** intervalos por variable; cortes repetidos se unifican. La categoría 0 representa valores ausentes; las categorías numéricas empiezan en 1. Un valor igual a un corte pertenece al intervalo de la derecha. Los ceros de duración/presupuesto ya se tratan como ausentes en la limpieza.

{numeric_table}

`vote_average` define la etiqueta y no entra como predictor. `vote_count` limita la cohorte y tampoco entra. Se excluyen ingresos, identificadores y banderas de limpieza del modelo. Los hiperparámetros y reglas se fijan en `config/probabilistic_model.json`; estos resultados no son una búsqueda sobre prueba. Naive Bayes aproxima independencia condicional entre variables, aunque los géneros y otros atributos puedan depender entre sí.

Una sigmoide ajustada sobre la partición de calibración transforma la probabilidad original mediante la implementación de `CalibratedClassifierCV` con el estimador congelado. No vuelve a entrenar Naive Bayes. Se comparan tres **salidas**: una referencia constante igual a la prevalencia de entrenamiento (**{artifact['training_prevalence']:.4f}**), Naive Bayes original y el mismo Naive Bayes calibrado. La calibración debe comprobarse; no se presupone que mejore todas las métricas.

El modelo se exporta a JSON con categorías, probabilidades y parámetros de la sigmoide. La inferencia propia reproduce las probabilidades de scikit-learn; el máximo error absoluto medido en prueba es **{evaluation['export_parity_test_max_abs_error']:.3g}**. Los datos originales no se incorporan al archivo del modelo.

## Evaluación reservada

Las métricas siguientes usan las **{partitions['test']['rows']:,}** películas de prueba. ROC AUC y AP evalúan ordenamiento sin usar el umbral de decisión. Exactitud, precisión, exhaustividad, F1 y matrices de confusión usan p ≥ {config['decision_threshold']:g}. Brier y pérdida logarítmica evalúan probabilidades: valores menores son mejores. Cuando no hay positivos predichos, la precisión se informa como 0 por convención explícita.

{metric_table}

La prevalencia constante es una referencia útil para comprobar si las variables aportan información. Su AP refleja la proporción positiva observada en prueba, mientras que la probabilidad constante proviene de entrenamiento. Una exactitud alta por predecir la clase mayoritaria no garantiza que se identifiquen notas altas; por eso se reportan métricas adicionales.

![Curvas ROC y precisión-exhaustividad](figures/04_roc_pr.png)

### Incertidumbre y calibración

El bootstrap de evaluación usa **{uncertainty['repetitions']}** réplicas: {uncertainty['method']}. Mantiene los modelos ajustados y remuestrea las mismas filas para comparar pérdidas. El intervalo percentil del 95 % para ROC AUC calibrada es **{_interval(uncertainty['roc_auc_ci95'])}**. La ganancia de Brier frente a la referencia (Brier de referencia menos Brier calibrado) es **{_number(uncertainty['brier_gain_vs_prior'])}**, con intervalo **{_interval(uncertainty['brier_gain_vs_prior_ci95'])}**; una ganancia positiva indica una pérdida menor.

Estos intervalos reflejan variación de muestreo bajo el esquema usado, condicionados a las cantidades observadas de cada clase. No incluyen toda la incertidumbre de reentrenamiento, cambio de distribución, selección de la cohorte ni exploración previa. No se calcularon intervalos para todas las métricas.

La curva de calibración utiliza diez intervalos fijos de probabilidad. Los puntos muestran la probabilidad predicha media frente a la fracción de notas altas; las barras verticales son intervalos Wilson marginales del 95 % para esa fracción. La gráfica inferior muestra el soporte de cada intervalo y evita interpretar puntos con pocos casos como evidencia fuerte. No hay cobertura simultánea garantizada y estas barras no son intervalos de predicción de una película.

![Calibración y soporte](figures/05_calibration.png)

![Matrices de confusión](figures/06_confusion.png)

## Estadística descriptiva de entrenamiento

Se analizan únicamente las **{statistics['sample']['movies']:,}** películas de entrenamiento. Los valores ausentes se excluyen por variable en los resúmenes, de ahí que sus tamaños puedan diferir. Los ingresos y el año pueden aparecer como descriptivos sin formar parte del predictor.

{descriptives}

## Distribuciones Normal, Binomial y Poisson

### Normal para notas medias

La Normal candidata tiene media **{_number(normal['mean'])}** y desviación **{_number(normal['sigma'])}**. Se contrasta mediante KS con bootstrap paramétrico y reajuste de media y desviación en cada réplica; no se utiliza la tabla KS para parámetros conocidos sobre parámetros estimados. La media se estima por promedio y la desviación muestral usa ddof = 1, conforme al procedimiento documentado por SciPy.

Estadístico KS: **{_number(normal_test.get('statistic'))}**; p de Monte Carlo: **{_number(normal_test.get('p_value'))}**. A α = 0.05, **{decision(normal_test)}** la Normal candidata. Las notas están acotadas y redondeadas; el contraste puede detectar esa discreción y desviaciones pequeñas con muchas observaciones. No rechazar tampoco probaría normalidad.

### Binomial como escenario hipotético

Se modela el número de notas altas en **{binomial['trials']} selecciones independientes con reemplazo**, usando p = **{_number(binomial['p'])}**, la frecuencia de entrenamiento. El intervalo Wilson del 95 % para p es **{_interval(binomial['p_wilson_95'])}**. El número esperado de notas altas es **{_number(binomial['expected_successes'])}**, y la varianza es **{_number(binomial['variance'])}**. La probabilidad de al menos una es **{_number(binomial['probability_at_least_one'])}**; la de al menos cinco, **{_number(binomial['probability_at_least_five'])}**.

Es un ejemplo probabilístico con supuestos declarados. No ajusta directamente las notas continuas ni mide la calidad de una lista de recomendaciones. Una lista personalizada sin reemplazo y con películas dependientes no satisface automáticamente esos supuestos.

### Poisson para conteos mensuales representados

La ventana fija de **{poisson['period_start']} a {poisson['period_end']}** contiene **{poisson['months']}** meses completos y **{poisson['observed_movies_in_window']:,}** películas de entrenamiento; se incluyen meses con cero observaciones (**{poisson['zero_months']}**). La media mensual es **{_number(poisson['mean_per_month'])}**, la varianza muestral **{_number(poisson['variance_sample'])}** y la razón varianza/media **{_number(poisson['variance_to_mean'])}**. Se excluyen del conteo mensual **{poisson['training_movies_outside_window_or_missing_date']:,}** películas de entrenamiento fuera de la ventana o sin fecha.

El contraste usa una tasa diaria estimada y una esperanza mensual proporcional a los días de cada mes, incluidos años bisiestos. El bootstrap simula conteos Poisson, reajusta esa tasa en cada réplica y recalcula Pearson. Estadístico: **{_number(poisson_test.get('statistic'))}**; p: **{_number(poisson_test.get('p_value'))}**. A α = 0.05, **{decision(poisson_test)}** el supuesto candidato de una tasa constante. La PMF ilustrada corresponde a un mes de duración media; no sustituye el ajuste por exposición usado en la prueba.

Estos conteos describen presencia en una muestra histórica seleccionada por votos y después dividida para entrenamiento. No son conteos de producción de toda la industria ni una predicción de demanda. Tendencias, estacionalidad, cobertura y dependencias pueden quebrantar el supuesto Poisson.

Las pruebas de ajuste usan {statistics['methodology']['bootstrap_resamples']} réplicas y la corrección (b + 1)/(B + 1). Su p mínimo reportable es **{1 / (statistics['methodology']['bootstrap_resamples'] + 1):.3f}**. Alcanzar ese mínimo indica resolución limitada de Monte Carlo; no significa p exacta igual a cero ni permite afirmar cuántos órdenes de magnitud menor sería. Se reportan los resultados de candidatos aunque sean rechazados.

![Distribuciones candidatas](figures/01_distributions.png)

![Conteos mensuales](figures/02_release_counts.png)

## Contrastes e inferencias por género

### Contraste principal de medias: Welch

Se predefine una comparación bilateral entre películas que contienen **Action sin Drama** y películas que contienen **Drama sin Action**. Pueden tener otros géneros; se excluye la intersección para mantener grupos disjuntos. Se excluyeron **{welch['overlapping_movies_excluded']}** películas que contienen ambos y **{welch['other_movies_excluded']}** que no pertenecen a ninguno de los dos grupos.

Action sin Drama: n = **{welch['group_a_summary']['n']}**, media = **{_number(welch['group_a_summary']['mean'])}**. Drama sin Action: n = **{welch['group_b_summary']['n']}**, media = **{_number(welch['group_b_summary']['mean'])}**. Diferencia Action − Drama: **{_number(welch.get('mean_difference_a_minus_b'))}**, intervalo del 95 % **{_interval(welch.get('mean_difference_ci95'))}**. Estadístico t = **{_number(welch.get('statistic_t'))}**, grados de libertad aproximados = **{_number(welch.get('degrees_of_freedom'), 2)}**, p = **{_number(welch.get('p_value'))}**. El g de Hedges descriptivo es **{_number(welch.get('hedges_g_descriptive'))}**.

Welch permite varianzas distintas, pero la validez de la inferencia depende de observaciones suficientemente independientes y del alcance de la muestra. Franquicias o selección por votos limitan esa interpretación. La diferencia es una asociación entre grupos; no demuestra un efecto del género sobre la nota. Este contraste principal predefinido se mantiene separado de la familia exploratoria siguiente.

### Asociación entre presencia de género y nota alta

Cada género forma una tabla 2 × 2: presencia/ausencia frente a nota alta/otra. Una película cuenta una sola vez dentro de cada tabla. Se usa Pearson sin corrección de continuidad cuando todas las celdas observadas y esperadas alcanzan 5; en tablas pequeñas se usa Fisher bilateral. Las tablas degeneradas se identifican como no estimables. No se fuerza un género principal artificial ni se reúnen las membresías solapadas en una tabla global que duplique películas.

Se corrigen conjuntamente las **{len(estimable)}** pruebas estimables mediante Holm, con α familiar = 0.05; **{rejected}** rechazan tras el ajuste. Holm admite la dependencia entre pruebas que introduce el solapamiento de géneros. Las p ajustadas controlan una familia de contrastes y no son probabilidades de que una hipótesis sea verdadera. V de Cramér aporta una magnitud descriptiva de asociación.

{tests_table}

### Probabilidades condicionales y actualización Beta

Para cada género se reporta la frecuencia observada de nota alta y un modelo Beta-Binomial con prior uniforme Beta(1,1). Con k notas altas entre n películas del género, la distribución posterior es Beta(k+1,n−k+1), su media es (k+1)/(n+2) y el intervalo creíble central incluye el 95 % de esa distribución bajo el modelo.

{conditional_table}

Los géneros se solapan; estas estimaciones marginales no deben sumarse ni promediarse para construir una predicción multivariable. Sus intervalos se refieren a tasas de grupo bajo el prior y el supuesto Bernoulli, sin cobertura simultánea para todos los géneros y sin representar un intervalo de predicción individual. La predicción multivariable procede del Naive Bayes calibrado.

![Probabilidades condicionales](figures/03_genre_conditionals.png)

## Integración y trazabilidad

`backend/probabilistic_model.py` expone `predict_probability(payload, root)` y `get_model_summary(root)`, además de la interfaz de línea de comandos. La entrada requiere géneros y los campos de duración y popularidad, que admiten valores ausentes; presupuesto es opcional. Las validaciones rechazan valores inválidos y géneros desconocidos, y señalan valores numéricos fuera del soporte de entrenamiento. El módulo está preparado para integrarse desde Python; esta entrega no añade un endpoint HTTP a FastAPI.

El archivo `models/probabilistic/model.json` contiene el modelo exportado. El manifiesto registra huellas de entradas, configuración, código y salidas; la verificación permite detectar archivos obsoletos o alterados. `metrics.json`, `statistics.json` y `test_predictions.csv` conservan resultados verificables. Las figuras y las tablas de este directorio se generan con esas mismas estructuras, sin resultados escritos a mano.

Tablas exportadas: [métricas](tables/model_metrics.csv), [particiones](tables/partitions.csv), [cortes numéricos](tables/numeric_bins.csv), [calibración](tables/reliability.csv), [probabilidades condicionales](tables/genre_conditionals.csv), [contrastes por género](tables/genre_tests.csv) y [conteos mensuales](tables/monthly_counts.csv).

## Límites de interpretación

"""
    report += "\n".join(f"- {text}" for text in evaluation["limitations"])
    report += "\n\nUna partición interna aleatoria no demuestra transferencia a años futuros. Las inferencias estadísticas tampoco corrigen por sesgo de selección ni establecen causalidad. Los resultados apoyan la evaluación de este módulo bajo su cohorte y configuración declaradas.\n\n## Referencias metodológicas\n\n"
    report += "\n".join(reference_lines) + "\n"
    path.write_text(report, encoding="utf-8", newline="\n")


def write_reports(stage: Path, artifact: dict, evaluation: dict, statistics: dict) -> None:
    """Escribe figuras PNG, tablas CSV e informe Markdown dentro del staging."""
    folder = Path(stage) / "reports" / "probabilistic"
    figures, tables = folder / "figures", folder / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "semibold", "axes.labelcolor": "#334155",
                         "text.color": "#0f172a", "figure.facecolor": "white"}):
        _distribution_figures(figures, statistics)
        _conditional_figure(figures, statistics)
        _evaluation_figures(figures, evaluation)
    _write_tables(tables, artifact, evaluation, statistics)
    _write_report(folder / "model_report.md", artifact, evaluation, statistics)
