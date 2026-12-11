<<<<<<< HEAD
# Cine Plus · Sistema de Recomendación de Películas

Plataforma web integral de Ciencia de Datos y Machine Learning que combina:
1. **Motor de Recomendación Personalizado (Top 5 / Top 10):** Baseline de popularidad, filtrado por contenido y K-Nearest Neighbors (similitud coseno).
2. **Entregable 1 — Modelo Probabilístico (Python):** Estadística descriptiva, distribución normal, prueba de hipótesis e inferencia probabilística (Red Bayesiana / Naive Bayes).
3. **Entregable 2 — Modelo Predictivo ML Visual (Python):** Predicción de calificación/éxito, comparativa Baseline vs. Personalizado (`Precision@K`, `Recall@K`, `Hit Rate@K`, `RMSE`, `MAE`) y Matriz de Confusión interactiva.

## Equipo y Ramas en GitHub
- `main`: Versión final estable para entrega.
- `develop`: Rama de integración del equipo.
- `daniels` (**Daniels**): Arquitectura, API FastAPI y Dashboard Web (HTML/CSS/JS adaptativo Dark/Light).
- `cris` (**Cristian**): ETL, EDA y Modelo Probabilístico (`src/models/probabilistic.py`).
- `juanma` (**Juan Manuel**): Motor de Recomendación ML, Modelo Predictivo y Evaluación (`src/models/ml_recommender.py`).

## Inicio Rápido
```bash
# 1. Crear y activar entorno virtual
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. (Opcional) Configurar API Key de TMDB para pósters reales
copy .env.example .env

# 4. Iniciar la aplicación completa (API + Dashboard)
uvicorn backend.main:app --reload
```
Abre tu navegador en **http://127.0.0.1:8000** (documentación interactiva de la API en **http://127.0.0.1:8000/docs**).
=======
# recomendacion-peliculas

Proyecto Final de Ciencia de Datos. Base de datos y análisis para un sistema de recomendación de películas.

## Qué funciona actualmente

El proyecto descarga una edición histórica de datos de películas y valoraciones, comprueba su integridad, limpia los registros y relaciona las valoraciones con el catálogo. Después genera estadísticas, tablas y gráficas, y permite consultar un modelo probabilístico de calificación alta.

La entrega incluye **45,433 películas limpias**, **99,810 valoraciones enlazadas**, informes y un modelo entrenado. Se puede comprobar y consultar desde la terminal sin descargar otra vez los originales. El modelo estima una nota media TMDB de al menos 7/10 en una cohorte histórica con un mínimo de 50 votos; no representa una preferencia personal.

La interfaz web, los endpoints HTTP y el ranking personalizado quedan como trabajo de integración y recomendación. El código disponible aquí expone funciones Python para construir esos componentes.

## Inicio rápido en Windows

Requisitos: Git y **Python 3.12 de 64 bits**. Después de clonar esta rama, desde la raíz del repositorio:

```powershell
py -3.12 -m venv .venv
& ".\.venv\Scripts\python.exe" -m pip install --only-binary=:all: -r requirements.txt
& ".\.venv\Scripts\python.exe" scripts/proyecto.py comprobar
& ".\.venv\Scripts\python.exe" scripts/proyecto.py demo
```

Cada integrante crea su propio entorno `.venv`. No hace falta activar el entorno para ejecutar su intérprete directamente.

Para Linux y macOS, con Python 3.12 instalado:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python scripts/proyecto.py comprobar
.venv/bin/python scripts/proyecto.py demo
```

`comprobar` verifica dependencias y archivos del ETL, EDA y modelo. `demo` muestra una consulta real al modelo incluido. Ambos comandos leen los resultados existentes y no descargan ni reentrenan.

## Comandos habituales

En Windows, anteponer `& ".\.venv\Scripts\python.exe"` a cada comando de la segunda columna. En otros sistemas, usar `.venv/bin/python`.

| Tarea | Comando Python |
|---|---|
| Comprobar la instalación y las evidencias | `scripts/proyecto.py comprobar` |
| Consultar el ejemplo de película | `scripts/proyecto.py demo` |
| Consultar otra entrada JSON | `scripts/proyecto.py demo --entrada examples/probabilistic_request.json --json` |
| Ejecutar pruebas con los archivos disponibles | `scripts/proyecto.py pruebas` |
| Descargar o verificar originales | `scripts/adquirir_datos.py` |
| Ejecutar todas las pruebas con los originales verificados | `scripts/proyecto.py pruebas --completas` |
| Reproducir adquisición, limpieza, análisis y modelo | `scripts/proyecto.py reproducir` |
| Reproducir sin acceder a la red | `scripts/proyecto.py reproducir --sin-descarga` |
| Ver un ejemplo de integración desde Python | `examples/team_integration.py` |

Las pruebas estándar muestran explícitamente las omisiones: en un clon sin originales se omite la prueba que inspecciona el CSV completo. Las demás usan datos procesados y una pequeña fixture documentada. `--completas` exige los tres originales y no admite omisiones.

La reproducción regenera los informes y el modelo; puede producir cambios que revisar con Git. Conserva anotaciones propias en documentos separados de las salidas generadas.

## Estructura por responsabilidad

| Carpeta | Contenido |
|---|---|
| `backend/` | Limpieza, integración, análisis y modelo probabilístico. |
| `scripts/` | Adquisición, auditoría, comandos del proyecto y revisión de la entrega Git. |
| `config/` | Configuración del modelo e inventario de archivos compartidos. |
| `data/raw/` | CSV originales locales, excluidos de Git y recuperables mediante el script. |
| `data/processed/` | Catálogo, valoraciones, correspondencias y esquema listos para usar. |
| `models/probabilistic/` | Modelo entrenado, particiones y manifiesto. |
| `reports/` | Evidencias de validación, ETL, EDA y modelo. |
| `notebooks/` | Recorridos interactivos de las evidencias. |
| `tests/` | Pruebas automáticas y fixture de un registro real. |
| `examples/` | Entradas de ejemplo e integración ejecutable. |
| `docs/` | Uso, metodología, contratos y procedencia de los datos. |

## Gráficas

Las imágenes son **salidas de código Matplotlib ejecutado sobre los datos**. `backend/eda.py` genera nueve figuras en `reports/eda/figuras/`; `backend/probabilistic_reporting.py`, invocado por el entrenamiento del modelo, genera seis en `reports/probabilistic/figures/`. Los notebooks muestran esas evidencias. Para cambiar una gráfica, se modifica su generador y se regenera el informe correspondiente.

## Documentación del equipo

- [Guía de instalación y ejecución](docs/team_quickstart.md).
- [Explicación sencilla del funcionamiento](docs/project_overview.md).
- [Contratos y ejemplos de integración](docs/team_integration.md).
- [Flujo de datos y reproducción](docs/data_workflow.md).
- [Metodología del modelo probabilístico](docs/probabilistic_model.md).
- [Fuentes, reconocimientos y condiciones de uso](docs/data_sources.md).

## Comprobación automática

El workflow `data-quality.yml` verifica el contenido de la entrega, los resultados guardados, la demostración y las pruebas estándar en Linux y Windows con Python 3.12. No descarga los CSV originales en cada ejecución. La verificación con originales se ejecuta con `pruebas --completas`.

Para comprobar una rama antes de compartirla:

```powershell
& ".\.venv\Scripts\python.exe" scripts/verificar_entrega.py --staged
```

El verificador examina el contenido preparado para el commit. La [guía del equipo](docs/team_quickstart.md) explica los modos local, staged y committed, y cómo trabajar desde otra carpeta o rama.
>>>>>>> origin/cris
