# Pelis-CienciaDatos — Informe de ETL: ETL

**Estado: ETL ejecutado, resultados validados y originales preservados.**

Ejecución UTC: `2026-12-11T07:54:36.633406+00:00`. Contrato `2.0.0`. Fuente: The Movies Dataset, versión 7.

## Resultados

| Paso | Registros |
|---|---:|
| Registros CSV originales de metadatos | 45,466 |
| Películas recuperadas de pares partidos | 3 |
| Filas lógicas después de reconstruir | 45,463 |
| Duplicados retirados de la salida | 30 |
| Películas limpias con ID único | **45,433** |
| Calificaciones limpias enlazadas | **99,810** |
| Calificaciones no incorporadas, con motivo | 194 |
| Correspondencias limpias | 9,082 |
| Correspondencias no incorporadas, con motivo | 43 |
| Usuarios conservados | 671 |
| Películas con calificaciones individuales | 9,025 |

Los seis registros irregulares se reconstruyeron en tres películas. La reducción adicional de tres registros no es una eliminación de películas: proviene de unir sus dos fragmentos. Después se retiraron 30 filas duplicadas. No se descartaron películas por presupuesto, ingresos, carátula o sinopsis ausentes.

## Reglas aplicadas

- Se verifican los SHA-256 originales antes y después de ejecutar el ETL.
- Se reparan únicamente los tres pares conocidos, comprobando contenido, ID y posición. No se inventan valores.
- La deduplicación conserva una fila completa por mayor completitud descriptiva; los empates usan el primer registro de origen. No se selecciona por mayor popularidad, rating ni cantidad de votos.
- Ceros en presupuesto, ingresos y duración se representan como desconocidos. Los valores positivos extremos se conservan.
- Un conteo de cero votos se conserva como cero; el promedio sin respaldo de votos se representa como nulo.
- Un promedio cero con votos se conserva, con indicador de calidad. Popularidad cero también se conserva.
- Géneros: lectura con JSON o ast.literal_eval, nombres únicos, orden estable y JSON válido. Se preserva la taxonomía histórica, incluido Foreign.
- Se preservan los códigos de idioma y fechas del snapshot; no se actualizan con datos externos. Fechas posteriores a la versión se señalan.
- Nulos escalares: campo vacío en CSV y null en API. Las listas son arrays JSON. No se generan NaN o Infinity en respuestas JSON.

## Ausencias después del ETL

| Campo | Películas con valor nulo |
|---|---:|
| `overview` | 959 |
| `release_date` | 84 |
| `runtime` | 1,815 |
| `vote_average` | 2,896 |
| `budget` | 36,553 |
| `revenue` | 38,035 |
| `poster_path` | 383 |
| `original_language` | 11 |

Los nulos de esta tabla son una representación explícita de información desconocida. La salida está limpia respecto al contrato y mantiene esa incertidumbre, sin imputaciones estadísticas globales.

## Calificaciones no enlazadas

| Motivo | Registros |
|---|---:|
| `missing_tmdbId` | 71 |
| `tmdbId_not_in_catalog` | 123 |

Se conserva **99.81%** de las calificaciones originales. Este porcentaje expresa cobertura de integración, no precisión del recomendador. La unión se valida como muchos-a-uno y no multiplica interacciones.

## Entregables

| Archivo | Contenido |
|---|---|
| `data/processed/movies_clean.csv` | Catálogo de 26 columnas, con IDs TMDB, géneros, métricas y procedencia |
| `data/processed/ratings_clean.csv` | Calificaciones individuales y correspondencia TMDB, 6 columnas |
| `data/processed/links_clean.csv` | Mapeo MovieLens–TMDB, 4 columnas |
| `data/processed/data_dictionary.csv` | Diccionario de 36 campos de las tres tablas |
| `data/processed/schema.json` | Contrato implementado, tipos, claves y reglas |
| `reports/etl/` | Auditoría, reparaciones, duplicados, rechazos y hashes de salida |

## Reproducir

```powershell
py -3 -m pip install -r requirements.txt
py -3 -m backend.etl_eda
py -3 -m unittest discover -s tests -v
```

También se admite `py -3 backend/etl_eda.py`. Se recomienda un entorno virtual dedicado. La guía incluida describe cómo ejecutarlo sin activar scripts de PowerShell.

## Alcance y modelado posterior

El catálogo queda preparado para el EDA y la integración. El umbral de alta calificación, mínimos de votos, particiones, imputaciones aprendidas, escalado y entrenamiento se definirán posteriormente. Los indicadores de calidad son diagnósticos y no se incorporan automáticamente como variables de un modelo.

Las métricas del reporte son conteos calculados sobre los archivos del paquete. El original es una captura histórica; las variables de popularidad y votos no representan información disponible antes del estreno.

## Fuentes

- [The Movies Dataset, Rounak Banik](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).
- [Pandas 2.2: validación de uniones](https://pandas.pydata.org/pandas-docs/version/2.2/reference/api/pandas.merge.html).
- [Pandas 2.2: enteros con valores ausentes](https://pandas.pydata.org/pandas-docs/version/2.2/user_guide/integer_na.html).
- [Python 3.12: lectura de literales](https://docs.python.org/3.12/library/ast.html#ast.literal_eval).
- El paquete conserva el manifiesto original y las condiciones y atribución de sus fuentes.
