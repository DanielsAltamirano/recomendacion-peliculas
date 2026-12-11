# Informe de validación de datos

**Resultado: fuente verificada para el ETL. Esta auditoría no ejecuta la limpieza.**

Auditoría: `2026-12-11T11:57:47.714449+00:00`. Fuente: The Movies Dataset, Kaggle, versión 7.

## Fuente elegida y motivo

Se eligió [The Movies Dataset de Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset), fijando `datasetVersionNumber=7`. Se descargaron los metadatos, las calificaciones pequeñas y sus enlaces de esa misma edición. El archivo completo de 26 millones de calificaciones no es necesario para este arranque.

La cabecera real incluye las 12 variables mínimas del plan: `id`, `title`, `overview`, `genres`, `vote_average`, `vote_count`, `popularity`, `release_date`, `budget`, `revenue`, `runtime` y `poster_path`. Los metadatos sirven al recomendador, EDA y modelos previstos; las calificaciones individuales permiten diseñar posteriormente una evaluación Top-K por usuario. Son datos históricos, no un catálogo actualizado a 2026.

El plan agrupaba TMDB 5000 y TMDB Movies Dataset como alternativas. Este análisis concreta una sola fuente y confirma las columnas sobre los archivos descargados. La selección de una versión y sus SHA-256 evita depender de cambios posteriores del proveedor.

Se inspeccionan los originales completos sin descartar registros ni modificar sus bytes. Los números de registro son posiciones CSV con cabecera (no líneas físicas, porque hay textos multilínea).

## 1. Archivos inspeccionados

| Archivo | Registros totales | Columnas | Registros irregulares | Bytes |
|---|---:|---:|---:|---:|
| `movies_metadata.csv` | 45,466 | 24 | 6 | 34,445,126 |
| `ratings_small.csv` | 100,004 | 4 | 0 | 2,438,266 |
| `links_small.csv` | 9,125 | 3 | 0 | 183,372 |

**Alcance de los conteos:** los controles por columna, identidad, fechas y unión usan los **45,460 registros de metadatos con 24 campos**. Los **6 registros de ancho irregular** se conservan íntegros en raw y sus campos se registran aparte en el JSON. No se rellenaron ni repararon.

### Registros de ancho irregular

| Registro CSV, cabecera = 1 | Campos observados |
|---|---:|
| 19731 | 10 |
| 19732 | 15 |
| 29504 | 10 |
| 29505 | 15 |
| 35588 | 10 |
| 35589 | 15 |

Los seis registros corresponden a tres películas partidas en pares consecutivos: Midnight Man (TMDB 82663), Mardock Scramble: The Third Exhaust (122662) y Avalanche Sharks (249260). Se identifican para revisión posterior; todavía no se unen ni se descartan del original.

## 2. Identidad y calidad del catálogo

| Comprobación | Resultado |
|---|---:|
| IDs TMDB válidos y distintos | 45,430 |
| Filas con ID inválido | 0 |
| IDs que aparecen más de una vez | 29 |
| Filas adicionales por ID repetido | 30 |
| Filas completamente repetidas | 17 |
| Sinopsis vacías | 959 |
| Carátulas sin ruta | 383 |
| Rutas de carátulas con formato anómalo | 0 |
| Fechas vacías | 84 |
| Fechas inválidas no vacías | 0 |
| Listas de géneros vacías | 2,442 |
| Géneros no interpretables con análisis seguro | 0 |

Una ruta de imagen presente no prueba que el recurso siga accesible. No se descargaron carátulas.

### Variables numéricas

| Variable | Vacíos | No numéricos/no finitos | Fuera de rango | Ceros |
|---|---:|---:|---:|---:|
| `budget` | 0 | 0 | 0 | 36,570 |
| `revenue` | 0 | 0 | 0 | 38,052 |
| `runtime` | 257 | 0 | 0 | 1,558 |
| `popularity` | 0 | 0 | 0 | 66 |
| `vote_average` | 0 | 0 | 0 | 2,998 |
| `vote_count` | 0 | 0 | 0 | 2,899 |

Presupuesto, ingresos y duración con valor cero requieren una política explícita en ETL; no se interpretan automáticamente como importes o duraciones reales. Las celdas vacías y los ceros se cuentan por separado.

### Fechas

El rango de fechas interpretables es **1874-12-09 a 2020-12-16**. Hay **40** registros con fecha posterior al 31 de julio de 2017, el corte descrito por el publicador. La ficha describe una captura histórica; el archivo también puede contener estrenos programados o anomalías. Debe revisarse antes de una validación temporal.

## 3. Calificaciones y enlaces

Se observaron **671 usuarios anónimos** y **9,066 películas con calificaciones**. Hay **0** parejas usuario–película adicionales repetidas.

Intervalo de calificaciones: `1995-01-09T11:46:49+00:00` a `2016-10-16T17:57:24+00:00`. Valores fuera de 0.5–5: **0**. Fuera de incrementos de media estrella: **0**.

`movieId` pertenece a MovieLens; `tmdbId` e `id` pertenecen a TMDB. `rating` individual (0.5–5) y `vote_average` agregado (0–10) representan cosas distintas.

## 4. Compatibilidad potencial de la unión

Se pueden vincular por identificador **99,810 de 100,004 calificaciones (99.81%)**, correspondientes a **9,025 IDs TMDB distintos**. Quedan **194** calificaciones sin correspondencia.

| Motivo | Calificaciones |
|---|---:|
| `matched_by_id` | 99,810 |
| `missing_or_invalid_tmdbId` | 71 |
| `tmdbId_not_in_metadata` | 123 |

Una unión directa antes de resolver los IDs repetidos agregaría **40 filas artificiales** a las calificaciones enlazadas. La ETL debe resolver esos duplicados y validar la cardinalidad de la unión.

## 5. Decisiones para el modelado posterior

1. Mantener los originales inalterados y generar nuevos archivos en `data/processed/`.
2. Revisar y poner en cuarentena los registros desplazados o con identificadores inválidos; registrar razones.
3. Resolver duplicados por ID con una regla determinista y trazable, nunca solo por título.
4. Normalizar géneros con JSON o `ast.literal_eval`, fechas y tipos; nunca ejecutar `eval`.
5. Tratar faltantes por variable, conservando películas útiles para recomendación aunque falten datos financieros o carátula.
6. Registrar pérdidas al integrar ratings y separar usuarios/tiempo antes de calcular estadísticas que pudieran filtrar información de evaluación.
7. Definir después del EDA el criterio de alta calificación y votos mínimos; todavía no están fijados.

## 6. Evidencia y reproducción

```powershell
py -3 scripts/adquirir_datos.py --verify-only
py -3 scripts/validar_datos.py
```

El JSON de este informe contiene todos los conteos, ejemplos, cabeceras y hashes. La integridad antes y después de la auditoría fue comprobada. Los archivos también deben coincidir con los SHA-256 de `data/sources.lock.json`. No se entrenó un modelo ni se generó `movies_clean.csv` en este análisis.

## 7. Referencias y archivos de respaldo

- Fuente original: [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).
- Formatos e identificadores: [README de GroupLens](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html). Se consulta para convenciones, no para atribuir a este paquete las dimensiones de la edición actual.
- Uso educativo: [anuncio oficial de GroupLens](https://grouplens.org/blog/new-movielens-datasets-released/).
- Construcción de imágenes: [documentación de TMDB](https://developer.themoviedb.org/docs/image-basics).
- Evidencia local incluida en el repositorio: `data/provenance/manifest.json`, `reports/data_validation.json`, `docs/diccionario_datos_origen.csv`, `data/processed/schema.json` y `docs/data_sources.md`.

Todos los conteos de este informe se calcularon sobre los CSV del paquete. No son estimaciones tomadas de la descripción del proveedor. Las condiciones originales y la atribución se conservan para el uso académico del conjunto.
