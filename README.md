# Cine Plus · Sistema de Recomendación de Películas

Plataforma web integral de Ciencia de Datos y Machine Learning que combina:
1. **Motor de Recomendación Personalizado (Top 5 / Top 10):** Baseline de popularidad, filtrado por contenido y K-Nearest Neighbors (similitud coseno).
2. **Modelo Probabilístico en Python:** Estadística descriptiva, distribución normal, pruebas de hipótesis (*t* de Welch y χ² de Pearson con corrección Holm) e inferencia Bayesiana calibrada (`backend/probabilistic_model.py`).
3. **Modelo Predictivo ML Visual (Python):** Predicción de calificación/éxito, comparativa Baseline vs. Personalizado (`Precision@K`, `Recall@K`, `Hit Rate@K`, `RMSE`, `MAE`) y Matriz de Confusión interactiva.

## Equipo y Ramas en GitHub
- `main`: Versión final estable para entrega.
- `develop`: Rama de integración del equipo.
- `daniels` (**Daniels**): Arquitectura, API FastAPI y Dashboard Web **Cine Plus** (HTML/CSS/JS adaptativo Dark/Light).
- `cris` (**Cristian**): ETL, EDA (45,433 películas TMDB + 99,810 valoraciones MovieLens) y Modelo Probabilístico (`backend/probabilistic_model.py`, `backend/etl_eda.py`).
- `juanma` (**Juan Manuel**): Motor de Recomendación ML, Modelo Predictivo y Evaluación (`src/models/ml_recommender.py`).

## Inicio Rápido
```powershell
# 1. Crear y activar entorno virtual (Python 3.12)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. (Opcional) Configurar API Key de TMDB para pósters reales
copy .env.example .env

# 4. Iniciar la aplicación completa (API + Dashboard)
uvicorn backend.main:app --reload
```
Abre tu navegador en **http://127.0.0.1:8000** (documentación interactiva de la API en **http://127.0.0.1:8000/docs**).

## Verificación de Datos y Modelo Probabilístico
- Verificación de integridad de datos y artefactos: `.\.venv\Scripts\python.exe backend/probabilistic_model.py --verify`
- Ejemplo de consumo directo desde Python: `.\.venv\Scripts\python.exe examples/team_integration.py`
- Documentación técnica de contratos y metodología: [docs/team_integration.md](docs/team_integration.md) y [docs/probabilistic_model.md](docs/probabilistic_model.md).
