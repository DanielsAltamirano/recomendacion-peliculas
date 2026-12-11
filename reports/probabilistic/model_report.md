# Modelo probabilístico de calificación de películas

## Objetivo y alcance

El modelo `tmdb-rating-aa75b9282fda` estima la probabilidad de que una película tenga una nota media TMDB **mayor o igual a 7**, dentro de una cohorte histórica con **al menos 50 votos**, fecha de estreno presente y no posterior a **2017-11-10**. El umbral de la nota define la etiqueta; el umbral de probabilidad para emitir la clase alta es **0.5**. Son conceptos distintos.

La salida usa géneros, duración, popularidad y presupuesto. Describe una asociación con la calificación agregada contemporánea a los datos; no predice preferencias personales ni demuestra éxito antes del estreno. La popularidad procede del mismo snapshot que la nota. Este informe se genera a partir de los resultados calculados por el proyecto y las tablas enlazadas contienen sus valores sin redondeo de presentación.

## Cohorte y separación de datos

El catálogo limpio contiene **45,433** películas; **9,140** cumplen las reglas (20.12% del catálogo). Hay **2,501** películas con nota alta en esta cohorte. Las exclusiones se cuentan por el primer motivo aplicable, de modo que no se duplican:

| Primer motivo de exclusión | Películas |
| --- | --- |
| Votos insuficientes o ausentes | 36,291 |
| Nota ausente | 0 |
| Fecha de estreno ausente | 1 |
| Estreno posterior al corte | 1 |

La división aleatoria estratificada por etiqueta usa la semilla **42**, con fracciones configuradas 70%/15%/15%. Las particiones son disjuntas por identificador TMDB y cubren exactamente la cohorte. Sus asignaciones quedan guardadas en `models/probabilistic/split_assignments.csv`.

| Partición | Películas | Nota alta | Fracción de nota alta | Uso |
| --- | --- | --- | --- | --- |
| train | 6,398 | 1,751 | 0.2737 | Codificación, modelo y estadísticas |
| calibration | 1,371 | 375 | 0.2735 | Ajuste de la sigmoide |
| test | 1,371 | 375 | 0.2735 | Evaluación reservada |

El vocabulario de géneros, los intervalos numéricos, el clasificador y todas las estadísticas inferenciales se calculan únicamente con entrenamiento. La calibración usa exclusivamente su partición y prueba queda reservada para medir resultados. No se utilizan sus métricas para seleccionar variables, cortes o umbrales. El catálogo completo fue explorado durante el EDA anterior, por lo que esta reserva constituye una validación interna y no un estudio externo independiente.

## Modelo, codificación y calibración

Se entrena **un clasificador CategoricalNB** con suavizado de Laplace **α = 1**. Cada uno de los **20** géneros observados en entrenamiento se representa por presencia/ausencia. Duración, popularidad y presupuesto se discretizan por cuantiles de entrenamiento, con hasta **5** intervalos por variable; cortes repetidos se unifican. La categoría 0 representa valores ausentes; las categorías numéricas empiezan en 1. Un valor igual a un corte pertenece al intervalo de la derecha. Los ceros de duración/presupuesto ya se tratan como ausentes en la limpieza.

| Variable | Cortes interiores aprendidos | Ausentes en entrenamiento |
| --- | --- | --- |
| runtime | 90.000, 98.000, 107.000, 119.000 | 28 |
| popularity | 4.964, 6.663, 8.732, 11.464 | 0 |
| budget | 5000000.000, 13000000.000, 25000000.000, 50000000.000 | 2645 |

`vote_average` define la etiqueta y no entra como predictor. `vote_count` limita la cohorte y tampoco entra. Se excluyen ingresos, identificadores y banderas de limpieza del modelo. Los hiperparámetros y reglas se fijan en `config/probabilistic_model.json`; estos resultados no son una búsqueda sobre prueba. Naive Bayes aproxima independencia condicional entre variables, aunque los géneros y otros atributos puedan depender entre sí.

Una sigmoide ajustada sobre la partición de calibración transforma la probabilidad original mediante la implementación de `CalibratedClassifierCV` con el estimador congelado. No vuelve a entrenar Naive Bayes. Se comparan tres **salidas**: una referencia constante igual a la prevalencia de entrenamiento (**0.2737**), Naive Bayes original y el mismo Naive Bayes calibrado. La calibración debe comprobarse; no se presupone que mejore todas las métricas.

El modelo se exporta a JSON con categorías, probabilidades y parámetros de la sigmoide. La inferencia propia reproduce las probabilidades de scikit-learn; el máximo error absoluto medido en prueba es **1.61e-15**. Los datos originales no se incorporan al archivo del modelo.

## Evaluación reservada

Las métricas siguientes usan las **1,371** películas de prueba. ROC AUC y AP evalúan ordenamiento sin usar el umbral de decisión. Exactitud, precisión, exhaustividad, F1 y matrices de confusión usan p ≥ 0.5. Brier y pérdida logarítmica evalúan probabilidades: valores menores son mejores. Cuando no hay positivos predichos, la precisión se informa como 0 por convención explícita.

| Métrica de prueba | Prevalencia de entrenamiento | Naive Bayes original | Naive Bayes calibrado |
| --- | --- | --- | --- |
| ROC AUC | 0.5000 | 0.7561 | 0.7561 |
| Precisión media (AP) | 0.2735 | 0.5231 | 0.5231 |
| Exactitud | 0.7265 | 0.7484 | 0.7513 |
| Exactitud balanceada | 0.5000 | 0.6497 | 0.6268 |
| Precisión | 0.0000 | 0.5510 | 0.5739 |
| Exhaustividad | 0.0000 | 0.4320 | 0.3520 |
| F1 | 0.0000 | 0.4843 | 0.4364 |
| Brier | 0.1987 | 0.1707 | 0.1676 |
| Pérdida logarítmica | 0.5867 | 0.5167 | 0.5081 |

La prevalencia constante es una referencia útil para comprobar si las variables aportan información. Su AP refleja la proporción positiva observada en prueba, mientras que la probabilidad constante proviene de entrenamiento. Una exactitud alta por predecir la clase mayoritaria no garantiza que se identifiquen notas altas; por eso se reportan métricas adicionales.

![Curvas ROC y precisión-exhaustividad](figures/04_roc_pr.png)

### Incertidumbre y calibración

El bootstrap de evaluación usa **499** réplicas: bootstrap percentil estratificado por clase; condicionado a las cantidades de clases observadas. Mantiene los modelos ajustados y remuestrea las mismas filas para comparar pérdidas. El intervalo percentil del 95 % para ROC AUC calibrada es **[0.7284; 0.7840]**. La ganancia de Brier frente a la referencia (Brier de referencia menos Brier calibrado) es **0.0311**, con intervalo **[0.0224; 0.0396]**; una ganancia positiva indica una pérdida menor.

Estos intervalos reflejan variación de muestreo bajo el esquema usado, condicionados a las cantidades observadas de cada clase. No incluyen toda la incertidumbre de reentrenamiento, cambio de distribución, selección de la cohorte ni exploración previa. No se calcularon intervalos para todas las métricas.

La curva de calibración utiliza diez intervalos fijos de probabilidad. Los puntos muestran la probabilidad predicha media frente a la fracción de notas altas; las barras verticales son intervalos Wilson marginales del 95 % para esa fracción. La gráfica inferior muestra el soporte de cada intervalo y evita interpretar puntos con pocos casos como evidencia fuerte. No hay cobertura simultánea garantizada y estas barras no son intervalos de predicción de una película.

![Calibración y soporte](figures/05_calibration.png)

![Matrices de confusión](figures/06_confusion.png)

## Estadística descriptiva de entrenamiento

Se analizan únicamente las **6,398** películas de entrenamiento. Los valores ausentes se excluyen por variable en los resúmenes, de ahí que sus tamaños puedan diferir. Los ingresos y el año pueden aparecer como descriptivos sin formar parte del predictor.

| Variable | n disponible | Media | Mediana | Desv. muestral | Q25 | Q75 |
| --- | --- | --- | --- | --- | --- | --- |
| vote_average | 6398 | 6.361 | 6.400 | 0.884 | 5.800 | 7.000 |
| runtime | 6370 | 105.802 | 102.000 | 29.698 | 92.000 | 116.000 |
| popularity | 6398 | 9.060 | 7.642 | 11.081 | 5.379 | 10.739 |
| budget | 3753 | 32732930.831 | 19000000.000 | 40548095.766 | 6000000.000 | 40000000.000 |
| revenue | 3717 | 95128242.712 | 34604000.000 | 170517670.277 | 9027600.000 | 102616183.000 |
| release_year | 6398 | 1999.983 | 2006.000 | 16.960 | 1994.000 | 2012.000 |

## Distribuciones Normal, Binomial y Poisson

### Normal para notas medias

La Normal candidata tiene media **6.3613** y desviación **0.8837**. Se contrasta mediante KS con bootstrap paramétrico y reajuste de media y desviación en cada réplica; no se utiliza la tabla KS para parámetros conocidos sobre parámetros estimados. La media se estima por promedio y la desviación muestral usa ddof = 1, conforme al procedimiento documentado por SciPy.

Estadístico KS: **0.0470**; p de Monte Carlo: **0.0020**. A α = 0.05, **se rechaza** la Normal candidata. Las notas están acotadas y redondeadas; el contraste puede detectar esa discreción y desviaciones pequeñas con muchas observaciones. No rechazar tampoco probaría normalidad.

### Binomial como escenario hipotético

Se modela el número de notas altas en **10 selecciones independientes con reemplazo**, usando p = **0.2737**, la frecuencia de entrenamiento. El intervalo Wilson del 95 % para p es **[0.2629; 0.2847]**. El número esperado de notas altas es **2.7368**, y la varianza es **1.9878**. La probabilidad de al menos una es **0.9591**; la de al menos cinco, **0.1089**.

Es un ejemplo probabilístico con supuestos declarados. No ajusta directamente las notas continuas ni mide la calidad de una lista de recomendaciones. Una lista personalizada sin reemplazo y con películas dependientes no satisface automáticamente esos supuestos.

### Poisson para conteos mensuales representados

La ventana fija de **2000-01 a 2016-12** contiene **204** meses completos y **4,082** películas de entrenamiento; se incluyen meses con cero observaciones (**0**). La media mensual es **20.0098**, la varianza muestral **82.5221** y la razón varianza/media **4.1241**. Se excluyen del conteo mensual **2,316** películas de entrenamiento fuera de la ventana o sin fecha.

El contraste usa una tasa diaria estimada y una esperanza mensual proporcional a los días de cada mes, incluidos años bisiestos. El bootstrap simula conteos Poisson, reajusta esa tasa en cada réplica y recalcula Pearson. Estadístico: **838.3000**; p: **0.0020**. A α = 0.05, **se rechaza** el supuesto candidato de una tasa constante. La PMF ilustrada corresponde a un mes de duración media; no sustituye el ajuste por exposición usado en la prueba.

Estos conteos describen presencia en una muestra histórica seleccionada por votos y después dividida para entrenamiento. No son conteos de producción de toda la industria ni una predicción de demanda. Tendencias, estacionalidad, cobertura y dependencias pueden quebrantar el supuesto Poisson.

Las pruebas de ajuste usan 499 réplicas y la corrección (b + 1)/(B + 1). Su p mínimo reportable es **0.002**. Alcanzar ese mínimo indica resolución limitada de Monte Carlo; no significa p exacta igual a cero ni permite afirmar cuántos órdenes de magnitud menor sería. Se reportan los resultados de candidatos aunque sean rechazados.

![Distribuciones candidatas](figures/01_distributions.png)

![Conteos mensuales](figures/02_release_counts.png)

## Contrastes e inferencias por género

### Contraste principal de medias: Welch

Se predefine una comparación bilateral entre películas que contienen **Action sin Drama** y películas que contienen **Drama sin Action**. Pueden tener otros géneros; se excluye la intersección para mantener grupos disjuntos. Se excluyeron **435** películas que contienen ambos y **2444** que no pertenecen a ninguno de los dos grupos.

Action sin Drama: n = **1007**, media = **6.0590**. Drama sin Action: n = **2512**, media = **6.6793**. Diferencia Action − Drama: **-0.6203**, intervalo del 95 % **[-0.6823; -0.5583]**. Estadístico t = **-19.6153**, grados de libertad aproximados = **1667.60**, p = **3e-77**. El g de Hedges descriptivo es **-0.7713**.

Welch permite varianzas distintas, pero la validez de la inferencia depende de observaciones suficientemente independientes y del alcance de la muestra. Franquicias o selección por votos limitan esa interpretación. La diferencia es una asociación entre grupos; no demuestra un efecto del género sobre la nota. Este contraste principal predefinido se mantiene separado de la familia exploratoria siguiente.

### Asociación entre presencia de género y nota alta

Cada género forma una tabla 2 × 2: presencia/ausencia frente a nota alta/otra. Una película cuenta una sola vez dentro de cada tabla. Se usa Pearson sin corrección de continuidad cuando todas las celdas observadas y esperadas alcanzan 5; en tablas pequeñas se usa Fisher bilateral. Las tablas degeneradas se identifican como no estimables. No se fuerza un género principal artificial ni se reúnen las membresías solapadas en una tabla global que duplique películas.

Se corrigen conjuntamente las **20** pruebas estimables mediante Holm, con α familiar = 0.05; **13** rechazan tras el ajuste. Holm admite la dependencia entre pruebas que introduce el solapamiento de géneros. Las p ajustadas controlan una familia de contrastes y no son probabilidades de que una hipótesis sea verdadera. V de Cramér aporta una magnitud descriptiva de asociación.

| Género | Prueba | p | p Holm | Rechazo tras Holm | V de Cramér |
| --- | --- | --- | --- | --- | --- |
| Action | pearson_chi_square | 5.05e-10 | 6.57e-09 | Sí | 0.0777 |
| Adventure | pearson_chi_square | 0.0118 | 0.0825 | No | 0.0315 |
| Animation | pearson_chi_square | 4.08e-05 | 0.0004 | Sí | 0.0513 |
| Comedy | pearson_chi_square | 9.03e-31 | 1.54e-29 | Sí | 0.1442 |
| Crime | pearson_chi_square | 0.0130 | 0.0825 | No | 0.0311 |
| Documentary | pearson_chi_square | 2.9e-34 | 5.5e-33 | Sí | 0.1526 |
| Drama | pearson_chi_square | 6.65e-71 | 1.33e-69 | Sí | 0.2226 |
| Family | pearson_chi_square | 5.14e-05 | 0.0005 | Sí | 0.0506 |
| Fantasy | pearson_chi_square | 0.0667 | 0.3336 | No | 0.0229 |
| Foreign | fisher_exact | 1.0000 | 1.0000 | No | 0.0029 |
| History | pearson_chi_square | 1.85e-16 | 2.78e-15 | Sí | 0.1029 |
| Horror | pearson_chi_square | 1.72e-33 | 3.1e-32 | Sí | 0.1508 |
| Music | pearson_chi_square | 0.0015 | 0.0120 | Sí | 0.0397 |
| Mystery | pearson_chi_square | 0.4867 | 1.0000 | No | 0.0087 |
| Romance | pearson_chi_square | 0.8908 | 1.0000 | No | 0.0017 |
| Science Fiction | pearson_chi_square | 8.48e-07 | 1.02e-05 | Sí | 0.0616 |
| TV Movie | pearson_chi_square | 0.3927 | 1.0000 | No | 0.0107 |
| Thriller | pearson_chi_square | 3.13e-17 | 5.01e-16 | Sí | 0.1055 |
| War | pearson_chi_square | 3.9e-15 | 5.45e-14 | Sí | 0.0982 |
| Western | pearson_chi_square | 1.02e-05 | 0.0001 | Sí | 0.0552 |

### Probabilidades condicionales y actualización Beta

Para cada género se reporta la frecuencia observada de nota alta y un modelo Beta-Binomial con prior uniforme Beta(1,1). Con k notas altas entre n películas del género, la distribución posterior es Beta(k+1,n−k+1), su media es (k+1)/(n+2) y el intervalo creíble central incluye el 95 % de esa distribución bajo el modelo.

| Género | n | Alta | Frecuencia | Media posterior | Intervalo creíble 95 % |
| --- | --- | --- | --- | --- | --- |
| Action | 1442 | 302 | 0.2094 | 0.2098 | [0.1892; 0.2312] |
| Adventure | 969 | 233 | 0.2405 | 0.2410 | [0.2146; 0.2684] |
| Animation | 461 | 164 | 0.3557 | 0.3564 | [0.3134; 0.4005] |
| Comedy | 2276 | 426 | 0.1872 | 0.1874 | [0.1717; 0.2037] |
| Crime | 910 | 280 | 0.3077 | 0.3081 | [0.2786; 0.3385] |
| Documentary | 132 | 98 | 0.7424 | 0.7388 | [0.6615; 0.8094] |
| Drama | 2947 | 1123 | 0.3811 | 0.3811 | [0.3637; 0.3987] |
| Family | 653 | 135 | 0.2067 | 0.2076 | [0.1775; 0.2395] |
| Fantasy | 611 | 148 | 0.2422 | 0.2431 | [0.2100; 0.2778] |
| Foreign | 3 | 1 | 0.3333 | 0.4000 | [0.0676; 0.8059] |
| History | 244 | 123 | 0.5041 | 0.5041 | [0.4417; 0.5663] |
| Horror | 940 | 105 | 0.1117 | 0.1125 | [0.0932; 0.1335] |
| Music | 208 | 77 | 0.3702 | 0.3714 | [0.3075; 0.4377] |
| Mystery | 518 | 135 | 0.2606 | 0.2615 | [0.2247; 0.3001] |
| Romance | 1053 | 290 | 0.2754 | 0.2758 | [0.2493; 0.3032] |
| Science Fiction | 701 | 137 | 0.1954 | 0.1963 | [0.1678; 0.2264] |
| TV Movie | 50 | 11 | 0.2200 | 0.2308 | [0.1279; 0.3532] |
| Thriller | 1787 | 354 | 0.1981 | 0.1984 | [0.1803; 0.2172] |
| War | 181 | 96 | 0.5304 | 0.5301 | [0.4577; 0.6018] |
| Western | 103 | 48 | 0.4660 | 0.4667 | [0.3725; 0.5620] |

Los géneros se solapan; estas estimaciones marginales no deben sumarse ni promediarse para construir una predicción multivariable. Sus intervalos se refieren a tasas de grupo bajo el prior y el supuesto Bernoulli, sin cobertura simultánea para todos los géneros y sin representar un intervalo de predicción individual. La predicción multivariable procede del Naive Bayes calibrado.

![Probabilidades condicionales](figures/03_genre_conditionals.png)

## Integración y trazabilidad

`backend/probabilistic_model.py` expone `predict_probability(payload, root)` y `get_model_summary(root)`, además de la interfaz de línea de comandos. La entrada requiere géneros y los campos de duración y popularidad, que admiten valores ausentes; presupuesto es opcional. Las validaciones rechazan valores inválidos y géneros desconocidos, y señalan valores numéricos fuera del soporte de entrenamiento. El módulo está preparado para integrarse desde Python; esta entrega no añade un endpoint HTTP a FastAPI.

El archivo `models/probabilistic/model.json` contiene el modelo exportado. El manifiesto registra huellas de entradas, configuración, código y salidas; la verificación permite detectar archivos obsoletos o alterados. `metrics.json`, `statistics.json` y `test_predictions.csv` conservan resultados verificables. Las figuras y las tablas de este directorio se generan con esas mismas estructuras, sin resultados escritos a mano.

Tablas exportadas: [métricas](tables/model_metrics.csv), [particiones](tables/partitions.csv), [cortes numéricos](tables/numeric_bins.csv), [calibración](tables/reliability.csv), [probabilidades condicionales](tables/genre_conditionals.csv), [contrastes por género](tables/genre_tests.csv) y [conteos mensuales](tables/monthly_counts.csv).

## Límites de interpretación

- Muestra histórica y seleccionada por número de votos; no se generaliza automáticamente al catálogo completo.
- Popularidad es contemporánea al snapshot; el modelo no estima éxito antes del estreno.
- Naive Bayes supone independencia condicional aproximada; los géneros pueden solaparse.
- Una partición aleatoria de películas no prueba desempeño en años futuros ni separa franquicias.
- El conjunto completo se exploró durante el EDA; la evaluación reservada aquí es interna, no una validación externa.
- La calibración describe frecuencias agregadas; no garantiza la probabilidad de cada película individual.

Una partición interna aleatoria no demuestra transferencia a años futuros. Las inferencias estadísticas tampoco corrigen por sesgo de selección ni establecen causalidad. Los resultados apoyan la evaluación de este módulo bajo su cohorte y configuración declaradas.

## Referencias metodológicas

- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.goodness_of_fit.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.ttest_ind.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.chi2_contingency.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.fisher_exact.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.binom.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.poisson.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats.beta.html
- https://docs.scipy.org/doc/scipy-1.17.0/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html
- https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html
- [scikit-learn: CategoricalNB](https://scikit-learn.org/1.8/modules/generated/sklearn.naive_bayes.CategoricalNB.html)
- [scikit-learn: calibración de probabilidades](https://scikit-learn.org/1.8/modules/calibration.html)
- [scikit-learn: CalibratedClassifierCV](https://scikit-learn.org/1.8/modules/generated/sklearn.calibration.CalibratedClassifierCV.html)
- [scikit-learn: métricas de evaluación](https://scikit-learn.org/1.8/modules/model_evaluation.html)
