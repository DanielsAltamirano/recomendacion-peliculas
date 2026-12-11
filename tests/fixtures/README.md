# Registro de prueba del catálogo

`movie_record.json` contiene el primer registro de datos de `movies_metadata.csv` de
**The Movies Dataset, versión 7**. Corresponde a **Toy Story**, identificador TMDB **862**.
Es el registro CSV número 2 si se cuenta la cabecera como registro 1.

Se copiaron los 24 campos originales como cadenas de texto, sin limpieza ni cambio de valores.
La representación del archivo cambia de una fila CSV a un objeto JSON en UTF-8 con saltos LF.
Las pruebas crean copias de este objeto para construir casos pequeños y explícitos; esos casos
no se incorporan al catálogo ni al entrenamiento.

## Procedencia comprobada

- Dataset: https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset
- Archivo de origen: `movies_metadata.csv`, versión 7, fijado en `data/sources.lock.json`.
- SHA-256 del CSV original: `37ec322786b136a24604564e55160be75f8937546f11cb1a990076971fa895fd`.
- SHA-256 de esta representación JSON: `a6e13f4d77c0ed31ca3f3b3ad27dd5f023742f44e3b9e0cc1bb9f9908688cad3`.

La extracción comprobó la huella del CSV contra el lock y la igualdad de los valores JSON
con la fila obtenida por `csv.DictReader`. La prueba integral compara nuevamente esta fixture
con el primer registro cuando están disponibles los originales.

## Ejecución de pruebas

Los casos unitarios del ETL usan esta muestra pequeña versionada y funcionan sin descargar los
CSV originales. La prueba integral que comprueba la reparación de tres películas del archivo
completo se muestra como **omitida** si `data/raw/movies_metadata.csv` no existe.

Para ejecutar también esa comprobación, recuperar las fuentes con `scripts/adquirir_datos.py`
y ejecutar el modo de pruebas completas documentado en la guía del proyecto. La ausencia del
archivo original no se presenta como una prueba integral aprobada.

La muestra mantiene la procedencia y las condiciones de uso documentadas en
[las fuentes del proyecto](../../docs/data_sources.md).
