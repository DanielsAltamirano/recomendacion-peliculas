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
