# Fuentes, versión y condiciones de uso

**Pelis-CienciaDatos · Consulta: 10 de diciembre de 2026 (Ciudad de México).**

## Selección y procedencia

Se seleccionó **The Movies Dataset, versión 7**, publicado por **Rounak Banik** en [Kaggle](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset). Sus metadatos proceden de TMDB y sus calificaciones y vínculos de MovieLens/GroupLens. El paquete utiliza únicamente `movies_metadata.csv`, `ratings_small.csv` y `links_small.csv`, descargados con `datasetVersionNumber=7`; no mezcla la edición actual de MovieLens con este subconjunto histórico.

El [API público de Kaggle](https://www.kaggle.com/api/v1/datasets/view/rounakbanik/the-movies-dataset) confirmó el identificador 3405, la versión vigente 7, actualización `2017-11-10T02:40:38.583Z` y licencia declarada **CC0: Public Domain**. La ficha describe películas estrenadas hasta julio de 2017; cualquier discrepancia con fechas de los CSV debe registrarse en la validación. El API de ficha no está fijado a una versión; las descargas sí. Los hashes, tamaños y esquemas del archivo adquirido se conservan en el manifiesto de datos.

## Documentación MovieLens conservada

Se incluye [el README histórico íntegro](sources/MovieLens_README_2016_copia_historica.txt), descargado sin modificar sus bytes desde una [revisión fija de un repositorio de terceros](https://git.gapi.me/fri/pr/src/commit/0f562fbdea51329b7b2c6cb7c6d43a7215987ae8/podatki/ml-latest-small/README.txt). Es una **copia histórica de tercero**, no una descarga actual del servidor de GroupLens. Declara generación el 17 de octubre de 2016, 100,004 calificaciones, 671 usuarios y 9,125 películas en su catálogo.

**No se ha verificado igualdad de cohortes mediante comparación byte a byte de sus CSV con Kaggle.** Prevalecen los conteos, tamaños, fechas y hashes obtenidos de los archivos reales de este paquete. El README aporta procedencia y términos históricos; no sustituye esa validación.

[GroupLens](https://grouplens.org/datasets/movielens/latest/) advierte que las ediciones `latest` cambian y no archiva sus versiones anteriores. Su [anuncio oficial de 2015](https://grouplens.org/blog/new-movielens-datasets-released/) identifica `latest-small` como recurso educativo y permite redistribución no comercial bajo sus condiciones.

## Condiciones que se preservan

El README exige reconocer el uso de MovieLens, no implicar aval de la Universidad de Minnesota o GroupLens, redistribuir datos y transformaciones bajo las mismas condiciones y obtener permiso previo para uso comercial o generador de ingresos. También excluye garantías de exactitud, adecuación y funcionamiento. **El texto íntegro adjunto prevalece sobre este resumen.** Este paquete se prepara para trabajo académico no comercial.

Cita de reconocimiento: **F. Maxwell Harper y Joseph A. Konstan (2015). _The MovieLens Datasets: History and Context_. ACM TiiS, 5(4), artículo 19. [DOI: 10.1145/2827872](https://doi.org/10.1145/2827872).** Atribuir también a Rounak Banik y TMDB.

La declaración CC0 de Kaggle **no equivale a que todas las carátulas sean libres de derechos**. `poster_path` contiene una referencia, no una licencia de imagen; este paquete no descarga carátulas. Su uso sigue las condiciones del proveedor. La [documentación oficial de TMDB](https://developer.themoviedb.org/docs/image-basics) explica cómo construir sus URL, sin garantizar vigencia de rutas históricas. El proyecto no está avalado ni certificado por TMDB.

## Trazabilidad y alcance

[provenance_documentacion.json](sources/provenance_documentacion.json) registra URL, fecha de consulta, bytes y SHA-256 de los documentos consultados, junto con metadatos del API. Los usuarios están representados por identificadores; no se intentará identificarlos. La adquisición y validación inicial no demuestran calidad predictiva ni rendimiento del recomendador.
