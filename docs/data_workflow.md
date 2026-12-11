# Preparación y análisis de datos

Para el uso cotidiano del equipo, consultar la [guía de instalación y ejecución](team_quickstart.md). Después de instalar las dependencias, `scripts/proyecto.py comprobar` valida los artefactos y `scripts/proyecto.py demo` consulta el modelo existente. Ambos funcionan desde cualquier directorio y no requieren originales ni red.

El comando `scripts/proyecto.py reproducir` ejecuta la adquisición, auditoría, ETL, EDA y entrenamiento en orden. `--sin-descarga` exige los originales verificados ya presentes. Las instrucciones detalladas siguientes permiten ejecutar cada etapa por separado.

Entorno recomendado: Python 3.12 de 64 bits. Desde la raíz del repositorio:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\python.exe scripts/adquirir_datos.py
.\.venv\Scripts\python.exe scripts/validar_datos.py
.\.venv\Scripts\python.exe -m backend.etl_eda
.\.venv\Scripts\python.exe -m backend.eda
.\.venv\Scripts\python.exe -m backend.eda --verify
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Los originales permanecen en `data/raw/`. Los datos procesados y su esquema están en `data/processed/`. La auditoría de fuentes está en `reports/data_validation.md`, las evidencias de limpieza en `reports/etl/` y el análisis en `reports/eda/`.

Para trabajar con Jupyter, instalar también `requirements-dev.txt` y abrir `notebooks/exploratory_analysis.ipynb`. Consultar [fuentes y condiciones de uso](data_sources.md), [metodología ETL](data_methodology.md), [contrato de integración](data_integration.md) y [metodología EDA](eda_methodology.md).

## Modelo probabilístico de calificaciones

El modelo y sus resultados se guardan en `models/probabilistic/` y `reports/probabilistic/`. Para comprobarlos o consultar un perfil de película:

```powershell
.\.venv\Scripts\python.exe -m backend.probabilistic_model --verify
.\.venv\Scripts\python.exe -m backend.probabilistic_model --predict-file examples/probabilistic_request.json
```

Para reproducir el entrenamiento con la configuración declarada:

```powershell
.\.venv\Scripts\python.exe -m backend.probabilistic_model --train
```

La [documentación del modelo probabilístico](probabilistic_model.md) define el objetivo, las particiones, las pruebas estadísticas, las métricas y la interfaz de integración. El notebook `notebooks/probabilistic_analysis.ipynb` permite recorrer las evidencias. El entrenamiento conserva los datos del ETL y regenera únicamente las salidas del modelo.
