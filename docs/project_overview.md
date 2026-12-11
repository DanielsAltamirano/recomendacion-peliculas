# Qué hace el proyecto, explicado de forma sencilla

## La idea general

Estamos construyendo un sistema de recomendación de películas. El trabajo disponible actualmente prepara los datos que necesita ese sistema, permite entenderlos mediante análisis y calcula una probabilidad de calificación alta para un perfil de película.

Es una base funcional de datos y análisis que se usa desde Python o desde la terminal. La aplicación web y la selección personalizada de películas todavía deben integrarse.

## Qué sucede con los datos

### 1. Se obtienen tres archivos históricos

`movies_metadata.csv` contiene información de películas: título, géneros, duración, popularidad, presupuesto, nota media y otros campos. `ratings_small.csv` contiene valoraciones de usuarios identificados por un número. `links_small.csv` conecta los identificadores de películas usados por MovieLens y TMDB.

El script de adquisición usa una versión concreta de The Movies Dataset y comprueba sus huellas SHA-256. Una huella sirve para detectar si los bytes de un archivo cambiaron. Los originales se conservan sin editar en `data/raw/`.

### 2. Se limpia y relaciona la información

El ETL corrige casos estructurales conocidos, normaliza tipos, identifica duplicados y registra los descartes. Distingue entre un cero real y un dato desconocido; por ejemplo, un presupuesto cero se trata como ausente. Los valores ausentes se conservan cuando corresponde.

También relaciona las valoraciones con el catálogo mediante los identificadores. El resultado incluye 45,433 películas limpias y 99,810 valoraciones enlazadas de 671 usuarios. En esa muestra enlazada hay valoraciones para 9,025 películas; el resto del catálogo sigue disponible.

### 3. Se estudia el catálogo

El análisis exploratorio responde preguntas como: qué géneros aparecen, cómo se distribuyen las notas, cuántas valoraciones tiene cada usuario y cómo se relacionan algunas variables. Produce tablas, nueve gráficas y un informe.

Estas observaciones sirven para conocer la información disponible y sus límites antes de construir otros modelos.

### 4. Se consulta un modelo probabilístico

El modelo recibe géneros, duración, popularidad y, opcionalmente, presupuesto. Devuelve una probabilidad de que la nota media TMDB sea al menos 7/10.

Para aprender se utilizaron 9,140 películas con un mínimo de 50 votos y fecha de estreno válida hasta el corte histórico de 2017-11-10. De ellas, 6,398 se usan para entrenamiento, 1,371 para calibración y 1,371 para evaluación reservada.

Un ejemplo con género Science Fiction, 120 minutos, popularidad 10 y presupuesto desconocido produce aproximadamente 30.30 % con el artefacto incluido. El porcentaje describe esa definición de calificación alta; no significa que a una persona concreta le vaya a gustar la película en esa proporción.

### 5. Se conservan evidencias que el equipo puede revisar

El proyecto guarda el modelo, sus predicciones de prueba, las métricas, las estadísticas, las tablas y las figuras. Los manifiestos relacionan esos archivos con sus datos y configuración. `comprobar` permite detectar archivos faltantes o resultados que ya no coinciden con sus entradas.

## Qué puede hacer un compañero hoy

| Necesidad | Qué usar |
|---|---|
| Mostrar tarjetas o una tabla de películas | Cargar `movies_clean.csv` mediante `load_clean_movies` y convertir registros con `to_api_records`. |
| Crear un recomendador por contenido | Usar títulos, géneros, sinopsis y los demás campos disponibles del catálogo. |
| Crear un recomendador con valoraciones | Usar `ratings_clean.csv` y sus claves enlazadas con el catálogo. |
| Mostrar estadísticas y gráficas | Consultar `reports/eda/` y `reports/probabilistic/`. |
| Mostrar una probabilidad de calificación alta | Cargar `ProbabilisticPredictor` y llamar a `predict`. |
| Revisar que recibió una copia utilizable | Ejecutar `scripts/proyecto.py comprobar` y `demo`. |

## Qué falta para la aplicación completa

Falta conectar estas funciones a una API y a la interfaz, implementar el ranking de recomendaciones y evaluar esos algoritmos con sus propias reglas. El modelo probabilístico ya tiene evaluación, pero esa evaluación no demuestra la calidad de un recomendador personalizado.

La versión original y la versión calibrada de Naive Bayes pertenecen al mismo clasificador; el equipo todavía debe resolver la comparación de algoritmos exigida para el sistema de recomendación completo.

## De dónde salen las imágenes de las gráficas

Las quince gráficas de los informes se calculan con los scripts del proyecto. El código usa Matplotlib para dibujar los valores obtenidos de los datos y guardar archivos PNG. No se elaboran a mano ni mediante un generador de imágenes.

| Gráficas | Generador | Carpeta de salida |
|---|---|---|
| Nueve figuras del análisis exploratorio | `backend/eda.py`, función `make_figures` | `reports/eda/figuras/` |
| Seis figuras del modelo y las estadísticas | `backend/probabilistic_reporting.py`, llamado por `backend/probabilistic_model.py` | `reports/probabilistic/figures/` |

Los informes y notebooks incluyen o muestran esas imágenes para que puedan revisarse sin recalcular todo. Si cambian los datos o el código de una figura, se vuelve a ejecutar el generador para obtener una imagen consistente con los nuevos resultados. El aspecto exacto puede variar ligeramente entre plataformas aunque los valores sean los mismos.

## Cómo empezar

La [guía de instalación](team_quickstart.md) contiene los comandos completos. El recorrido más corto es crear el entorno Python 3.12, instalar `requirements.txt`, ejecutar `comprobar` y después `demo`. La reproducción completa es una tarea separada que descarga o verifica los originales y regenera las salidas.

Las cifras y resultados citados se pueden consultar en `reports/etl/etl_audit.json`, `reports/eda/` y `reports/probabilistic/metrics.json`. Las definiciones del modelo están en [su metodología](probabilistic_model.md).
