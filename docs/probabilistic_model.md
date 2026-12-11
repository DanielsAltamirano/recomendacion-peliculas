# Modelo probabilístico de calificaciones

## Propósito

El módulo estima la probabilidad de que una película alcance una calificación TMDB igual o superior a 7/10 dentro de una cohorte histórica. Utiliza géneros, duración, popularidad y presupuesto. Su resultado se puede mostrar en el dashboard junto con el contexto estadístico del catálogo.

La etiqueta describe valoración crítica de esta fuente. No significa rentabilidad comercial, satisfacción de una persona ni pertenencia a un Top-K de recomendaciones. El motor de recomendaciones y la evaluación de ranking tienen sus propios objetivos.

La implementación pública está en `backend/probabilistic_model.py`. Los cálculos estadísticos están en `backend/probabilistic_statistics.py` y la generación de informes en `backend/probabilistic_reporting.py`. Los tres módulos tienen responsabilidades funcionales y comparten las salidas verificadas del ETL.

## Cohorte y variable objetivo

Los datos provienen de The Movies Dataset, versión 7, fijada en `data/sources.lock.json`. Antes de entrenar se verifican el catálogo procesado y su esquema contra `reports/etl/etl_manifest.json`.

La configuración del modelo se encuentra en `config/probabilistic_model.json`:

| Regla predeterminada | Motivo |
|---|---|
| `vote_count >= 50` | Exigir un soporte mínimo del promedio que se utiliza como etiqueta. Es una decisión de modelado, no un requisito de la fuente ni una garantía de precisión de ese promedio. |
| `vote_average >= 7` define la clase positiva | Operacionaliza «alta calificación» mediante un criterio explícito. |
| Fecha de estreno conocida y no posterior a 2017-11-10 | Delimita la cohorte a obras registradas como estrenadas hasta la fecha de la versión. |
| Una observación por ID TMDB | Mantiene separadas las películas, sin mezclar ratings individuales MovieLens con promedios de TMDB. |

La selección se aplica en memoria para este modelo. El catálogo compartido de `data/processed` permanece completo. `reports/probabilistic/metrics.json` registra cuántas películas se incluyen y cuántas se excluyen por cada motivo, asignando el primer motivo aplicable para evitar dobles conteos.

Los umbrales se fijaron antes de evaluar el conjunto de prueba. No se eligieron buscando el mejor resultado de prueba. Cambiarlos define un experimento diferente que debe justificarse y documentarse; repetir decisiones después de ver el test lo convierte en parte del desarrollo y requiere una nueva evaluación independiente.

## Particiones y prevención de fuga de información

Se ordenan las películas elegibles por ID y se realiza una división aleatoria estratificada con semilla 42:

| Conjunto | Proporción | Uso |
|---|---:|---|
| Entrenamiento | 70 % | Aprender los intervalos numéricos, las probabilidades Naive Bayes y el prior. Calcular las estadísticas exploratorias y pruebas de hipótesis. |
| Calibración | 15 % | Ajustar únicamente la transformación sigmoide de las probabilidades del clasificador ya entrenado. |
| Prueba | 15 % | Calcular métricas, curvas, matriz de confusión e intervalos de evaluación final. |

Los IDs, la etiqueta y la pertenencia a cada conjunto se conservan en `models/probabilistic/split_assignments.csv`. El código comprueba que los conjuntos sean disjuntos y que cubran la cohorte completa. No se seleccionan hiperparámetros utilizando calibración ni prueba.

No son predictores `vote_average`, `vote_count`, `revenue`, identificadores, procedencia, banderas de calidad ni `has_votes`. El promedio solo define la etiqueta y los votos solo delimitan la cohorte. Los conteos de estrenos y los contrastes no modifican la selección de características.

Esta es una evaluación interna por películas del mismo snapshot. No separa franquicias ni representa una prueba temporal en estrenos futuros. Además, el catálogo completo ya había sido descrito durante el EDA; reservar una partición para este modelo no equivale a disponer de un conjunto externo completamente desconocido.

## Naive Bayes y transformación de características

Se utiliza `CategoricalNB(alpha=1)` de scikit-learn. Los géneros se representan mediante indicadores de presencia/ausencia. Duración, popularidad y presupuesto se convierten a intervalos determinados por los cuantiles de entrenamiento, con cinco intervalos solicitados; los bordes repetidos se unifican cuando existen empates.

Esta codificación permite usar un modelo de probabilidades categóricas para las tres variables numéricas y para los indicadores de género. No se impone una distribución Normal a una columna binaria ni se trata un código de género como una magnitud continua. El suavizado de Laplace evita probabilidades exactamente cero por combinaciones escasas.

Para cada variable numérica, la categoría 0 representa un dato desconocido. Los valores observados utilizan categorías 1 en adelante. `min_categories` reserva explícitamente todas las categorías, incluidas las ausencias que no aparezcan en entrenamiento. Una ausencia sin ejemplos de entrenamiento produce un aviso de falta de soporte al consultar el modelo.

Los valores inferiores o superiores a los bordes aprendidos se asignan al primer o último intervalo. La inferencia advierte cuando una entrada queda fuera del mínimo y máximo observados, porque esa extrapolación no cuenta con la misma evidencia.

La independencia condicional de Naive Bayes es aproximada: géneros y características pueden relacionarse entre sí. La evaluación reservada permite observar el desempeño resultante, pero no convierte esa hipótesis en verdadera. La discretización también pierde detalle dentro de cada intervalo.

### Calibración de las probabilidades

Una probabilidad alta de Naive Bayes puede resultar demasiado extrema por su hipótesis de independencia. Se aplica calibración sigmoide usando `CalibratedClassifierCV(FrozenEstimator(...))` sobre el conjunto separado de calibración. El clasificador y sus intervalos permanecen congelados.

El ajuste sigmoide transforma la probabilidad positiva original mediante:

`p_calibrada = expit(-(a * p_original + b))`.

Los parámetros `a` y `b` se guardan en el artefacto. La calibración se comprueba con una curva de confiabilidad y el número de observaciones en cada intervalo. Un menor Brier no prueba por sí solo calibración perfecta: la puntuación también refleja discriminación y dificultad de la muestra.

## Modelo guardado e inferencia

`models/probabilistic/model.json` contiene el vocabulario, los bordes, el prior, las probabilidades categóricas y la transformación sigmoide. No requiere deserializar objetos ejecutables. El exportador se verifica contra scikit-learn con tolerancia absoluta de `1e-12` en las particiones de entrenamiento, calibración y prueba.

El manifiesto `models/probabilistic/manifest.json` registra las huellas de entradas, configuración, implementación y salidas, además del entorno de ejecución. `--verify` comprueba esas huellas. Si cambian el código o la configuración, se debe volver a entrenar para que los resultados correspondan a la implementación vigente.

### Contrato de consulta

```json
{
  "genre": "Sci-Fi",
  "runtime": 120,
  "popularity": 10,
  "budget": null
}
```

| Campo | Tipo y uso |
|---|---|
| `genre` | Un género conocido. Alternativamente puede usarse `genres`, una lista de géneros. |
| `runtime` | Minutos, número positivo o `null` si se desconoce. La clave es obligatoria. |
| `popularity` | Puntuación histórica no negativa o `null`. La clave es obligatoria. |
| `budget` | Importe positivo reportado por la fuente, sin ajuste por inflación; opcional o `null`. |

No se aceptan simultáneamente `genre` y `genres`. Los nombres no distinguen mayúsculas/minúsculas; hay alias documentados como `Sci-Fi` → `Science Fiction`, `acción` → `Action` y `comedia` → `Comedy`. Un género desconocido se rechaza de forma explícita.

Los ceros en duración y presupuesto se tratan como desconocidos, igual que en el ETL, y se informa esa normalización. Cero en popularidad es un valor válido. Se rechazan valores negativos, booleanos utilizados como números, infinitos, NaN y campos extra. No se exige un año de estreno como predictor; la fecha solo interviene al definir la cohorte histórica.

Las claves principales de respuesta son:

- `probability_high_rating`: probabilidad calibrada en escala 0–1.
- `probability_percent`: la misma probabilidad en porcentaje para mostrarla.
- `predicted_high_rating`: clasificación utilizando el umbral fijo de 0.5.
- `target_rating_threshold` y `decision_probability_threshold`: distinguen el umbral de la nota del umbral de decisión.
- `normalized_input`, `cohort`, `model_id` y `warnings`: contexto de la consulta.
- `conditional_estimates_by_genre`: estimaciones univariadas por género, con soporte e intervalos creíbles.
- `exploratory_tests_by_genre`: contrastes exploratorios calculados en entrenamiento.

Las probabilidades por género no se suman ni se promedian para producir la predicción multivariable. Sus intervalos creíbles son de proporciones de grupo, no intervalos de confianza de la predicción de una película concreta.

## Estadística y distribuciones

Todos estos cálculos se realizan únicamente sobre entrenamiento:

**Normal.** Se ajusta a los promedios TMDB y se contrasta mediante KS con bootstrap paramétrico de 499 réplicas, reajustando parámetros en cada réplica. Las notas están acotadas y redondeadas; una Normal continua es una aproximación candidata. Se informa el rechazo cuando los datos no respaldan esa aproximación, en lugar de presentar el ajuste como válido automáticamente.

**Binomial.** Se construye un escenario hipotético con diez selecciones independientes con reemplazo y probabilidad de nota alta igual a la prevalencia de entrenamiento. Se presentan la PMF, la esperanza y un intervalo Wilson para la prevalencia. No representa una lista Top-10 personalizada ni una métrica de calidad del recomendador.

**Poisson.** Se cuentan estrenos de la muestra de entrenamiento por mes, entre enero de 2000 y diciembre de 2016, incluyendo meses con cero observaciones. Se ajusta una tasa por día para tener en cuenta la diferente duración de los meses. Una prueba de Pearson con bootstrap evalúa el supuesto de tasa constante. La muestra seleccionada, las tendencias y la dependencia entre obras limitan la interpretación; no se pronostica producción cinematográfica mundial.

En las dos pruebas Monte Carlo, `0.002` es el mínimo valor p resoluble con 499 réplicas. No equivale a una probabilidad nula y no debe redondearse a cero.

**Welch.** El contraste bilateral predefinido compara la media de Action sin Drama con la de Drama sin Action. Se excluyen las obras que pertenecen a ambos para evitar solapamiento entre los dos grupos. Se informa diferencia, intervalo, tamaño y p, con límites de representatividad e independencia.

**Chi-cuadrado/Fisher.** Para cada género se compara presencia/ausencia con nota alta/otra en una tabla 2×2. Se emplea Pearson cuando los conteos observados y esperados cumplen el mínimo; en celdas pequeñas se utiliza Fisher. Holm corrige la familia de contrastes estimables. Un resultado significativo expresa asociación dentro de esta cohorte y no un efecto causal del género.

**Condicionales bayesianas.** Para cada género se parte de `Beta(1,1)` y se obtiene `Beta(1+altas,1+otras)`. Se conservan la frecuencia empírica, la media posterior, el número de películas y un intervalo creíble marginal del 95 %. Los grupos de género se solapan.

## Evaluación

Se compara un prior constante aprendido en entrenamiento, Naive Bayes sin calibrar y el mismo Naive Bayes calibrado. Estas dos variantes no se presentan como dos algoritmos independientes para cubrir la rúbrica global del recomendador.

Las salidas incluyen ROC-AUC, precisión media sobre la curva precision–recall, Brier, log-loss, accuracy, balanced accuracy, precisión, recall, F1 y matrices de confusión. La clase positiva es nota alta. Las métricas de decisión usan 0.5; cuando no hay predicciones positivas, precisión se reporta como cero con esa convención declarada.

Los intervalos de ROC-AUC y de la mejora de Brier frente al prior usan bootstrap estratificado pareado sobre la prueba, condicionado a sus cantidades de clases. No se reajusta el modelo durante esas réplicas. Las curvas de confiabilidad incluyen conteos e intervalos Wilson de la frecuencia observada por bin; los bins pequeños tienen más incertidumbre.

Los resultados concretos y las decisiones de interpretación están en `reports/probabilistic/model_report.md`. `test_predictions.csv` conserva la evidencia por película de prueba. Ningún resultado de esta clasificación sustituye Precision@K, Recall@K, HitRate@K o cobertura del motor de recomendaciones.

## Uso desde Python y terminal

Desde la raíz del repositorio:

```powershell
.\.venv\Scripts\python.exe -m backend.probabilistic_model --verify
.\.venv\Scripts\python.exe -m backend.probabilistic_model --predict-file examples/probabilistic_request.json
.\.venv\Scripts\python.exe -m backend.probabilistic_model --train
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

`--train` regenera las salidas del modelo. Las notas personales deben guardarse en otros documentos para que no se sustituyan al reproducirlo. Los datos originales y procesados no se modifican.

Para una futura integración web, cargar una instancia al iniciar el servicio:

```python
from pathlib import Path
from backend.probabilistic_model import ProbabilisticPredictor, get_model_summary

project_root = Path(__file__).resolve().parents[1]
predictor = ProbabilisticPredictor.load(project_root)
result = predictor.predict({
    "genre": "Sci-Fi", "runtime": 120, "popularity": 10, "budget": None,
})
summary = get_model_summary(project_root)
```

El consumidor puede convertir `ValueError` en un error de validación de su API y utilizar `summary` para las gráficas. Esta interfaz funcional no registra endpoints ni modifica el servidor compartido. El notebook `notebooks/probabilistic_analysis.ipynb` consulta el modelo guardado, muestra las evidencias y deja el reentrenamiento como operación explícita.

## Referencias

- [Naive Bayes categórico, scikit-learn 1.8](https://scikit-learn.org/1.8/modules/generated/sklearn.naive_bayes.CategoricalNB.html).
- [CalibratedClassifierCV y FrozenEstimator](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html).
- [Interpretación y evaluación de la calibración](https://scikit-learn.org/1.8/modules/calibration.html).
- [Persistencia de modelos](https://scikit-learn.org/1.8/model_persistence.html).
- [Goodness of fit con parámetros estimados, SciPy 1.17](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.goodness_of_fit.html).
- [Welch mediante ttest_ind](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.ttest_ind.html).
- [Chi-cuadrado](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.chi2_contingency.html), [Fisher](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.fisher_exact.html), [Binomial](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.binom.html), [Poisson](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.poisson.html) y [Beta](https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.beta.html).
- [Métodos de ajuste de pruebas múltiples, incluido Holm](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).
- [Procedencia y condiciones de los datos](data_sources.md), [contrato de integración](data_integration.md) y [metodología del EDA](eda_methodology.md).
