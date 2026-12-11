# Instalación y uso para el equipo

## 1. Obtener la rama compartida

Se necesita Git y Python 3.12 de 64 bits. La rama debe contener ya la entrega publicada por el equipo.

En PowerShell, desde la carpeta donde se desea guardar el repositorio:

```powershell
git clone --branch cris --single-branch https://github.com/DanielsAltamirano/recomendacion-peliculas.git
$proyecto = (Resolve-Path ".\recomendacion-peliculas").Path
```

El URL corresponde al origen del repositorio proporcionado. Si el equipo cambió de remoto, debe utilizar el URL vigente. Cada integrante necesita acceso al repositorio.

Si ya existe una copia local, conserva sus cambios y actualiza la rama mediante el flujo del equipo. Por ejemplo, estando ya en `cris`:

```powershell
git -C "$proyecto" fetch origin
git -C "$proyecto" pull --ff-only origin cris
```

`--ff-only` detiene la actualización si las ramas requieren una integración explícita; en ese caso se resuelve la divergencia con el equipo. No se debe forzar el historial para obtener esta entrega.

## 2. Crear un entorno local

```powershell
py -3.12 -m venv "$proyecto\.venv"
& "$proyecto\.venv\Scripts\python.exe" --version
& "$proyecto\.venv\Scripts\python.exe" -m pip install --only-binary=:all: -r "$proyecto\requirements.txt"
```

El resultado de `--version` debe indicar Python 3.12. Cada computadora crea su propio entorno; `.venv` no se comparte mediante Git. Usar la ruta del intérprete evita depender de la activación del entorno o del directorio actual.

Las variables de PowerShell duran la sesión. Al abrir otra terminal, define de nuevo `$proyecto` con la ruta de tu copia local.

En Linux o macOS, desde el repositorio:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python scripts/proyecto.py comprobar
.venv/bin/python scripts/proyecto.py demo
```

## 3. Comprobar la copia y ejecutar una demostración

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" comprobar
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" demo
```

Estos comandos usan los datos procesados, informes y modelo versionados. No requieren los originales, una clave de TMDB, un servidor HTTP ni conexión a Internet después de instalar las dependencias.

La comprobación revisa las versiones del entorno y las huellas de las salidas ETL, EDA y modelo. La demostración usa `examples/probabilistic_request.json`; con el modelo incluido, el perfil Sci-Fi de 120 minutos y popularidad 10 produce aproximadamente 30.30 % de probabilidad de nota alta.

Para recibir JSON o cambiar la entrada:

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" demo --json
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" demo --entrada "$proyecto\examples\probabilistic_request.json" --json
```

El archivo de entrada admite `genre` o `genres`, los campos `runtime` y `popularity`, y `budget` opcional. Un número desconocido se expresa como `null`. El [contrato de integración](team_integration.md) explica las validaciones y la respuesta.

## 4. Ejecutar pruebas

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" pruebas
```

La suite estándar usa una fixture documentada para los casos pequeños de ETL. Cuando el CSV original completo no existe, se omite explícitamente una prueba de reparación sobre ese archivo. El resumen muestra las pruebas ejecutadas, fallos, errores y omisiones.

Para comprobar también el archivo histórico completo:

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\adquirir_datos.py"
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" pruebas --completas
```

El primer comando descarga o verifica los tres originales y actualiza su comprobante de adquisición. El segundo exige sus hashes correctos y considera cualquier omisión como un resultado incompleto.

## 5. Reproducir los resultados

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" reproducir
```

El proceso ejecuta adquisición, auditoría de originales, ETL, EDA y entrenamiento del modelo, en ese orden. Se detiene al primer error. Usa los archivos originales verificados que ya existan; si falta alguno, intenta descargarlo de la fuente fijada.

Para utilizar únicamente originales ya presentes:

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\proyecto.py" reproducir --sin-descarga
```

La reproducción regenera archivos en `data/processed/`, `reports/` y `models/probabilistic/`, además de la procedencia de adquisición. Las fechas de ejecución cambian y algunas imágenes pueden variar entre plataformas. Revisa los cambios antes de incorporarlos a Git.

Si la fuente remota deja de estar disponible, conserva los originales previamente verificados y usa `--sin-descarga`. No sustituyas los datos por otra edición con el mismo nombre: las huellas se utilizan precisamente para detectar esa diferencia.

## 6. Regenerar solamente las gráficas de un informe

Las nueve figuras EDA se regeneran junto con sus tablas e informe:

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\backend\eda.py" --root "$proyecto"
```

Las seis figuras probabilísticas se generan durante el entrenamiento y evaluación reproducible:

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\backend\probabilistic_model.py" --root "$proyecto" --train
```

Estas operaciones escriben nuevas salidas. Para solo consultar las imágenes existentes, abre `reports/eda/figuras/` o `reports/probabilistic/figures/`. Los notebooks también muestran las figuras guardadas.

## 7. Abrir notebooks

Este paso es opcional:

```powershell
& "$proyecto\.venv\Scripts\python.exe" -m pip install --only-binary=:all: -r "$proyecto\requirements-dev.txt"
& "$proyecto\.venv\Scripts\python.exe" -m notebook --notebook-dir="$proyecto\notebooks"
```

Selecciona el intérprete del entorno del proyecto. Los notebooks son otra forma de recorrer las evidencias; la terminal permite comprobar y consultar el módulo sin instalar Jupyter.

## 8. Revisar qué se va a compartir con Git

El inventario `config/team_delivery.json` enumera el código y documentación del subsistema, y el verificador incorpora las rutas de sus manifiestos. Así comprueba que un clon recibirá también los datos procesados, el modelo y los informes.

```powershell
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\verificar_entrega.py"
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\verificar_entrega.py" --staged
& "$proyecto\.venv\Scripts\python.exe" "$proyecto\scripts\verificar_entrega.py" --committed
```

El modo local revisa los archivos de trabajo y su presencia en Git; `--staged` examina los bytes del índice que entrarían al siguiente commit; `--committed` comprueba el contenido del commit actual. El valor predeterminado espera la rama `cris`. Para revisar una rama de integración o un checkout de CI, usa `--any-branch`.

El verificador lee Git y los archivos; no prepara cambios, no crea commits y no hace push. Detecta originales, entornos, credenciales `.env` y paquetes personales que hubieran quedado versionados. Una regla de `.gitignore` no elimina por sí sola archivos que ya estén en Git.

Los archivos ajenos a este subsistema pueden formar parte del trabajo del equipo. Revisa siempre `git diff --cached --stat` antes de registrar un cambio, porque el índice también puede contener trabajo preparado previamente.

## Problemas frecuentes

| Mensaje o síntoma | Qué revisar |
|---|---|
| La ruta empieza directamente por `\requirements.txt` | `$proyecto` está vacío; define la ruta en esa sesión. |
| pip intenta compilar pandas o SciPy | Comprueba que el intérprete sea Python 3.12 de 64 bits y usa `--only-binary=:all:`. |
| Falta un archivo procesado o una huella no coincide | Comprueba que recibiste la rama completa. Si hubo cambios deliberados, reproduce los resultados con sus datos fijados. |
| `pruebas --completas` informa que faltan originales | Ejecuta adquisición o copia los tres originales previamente verificados. |
| El modelo informa que cambió su configuración o código | Revisa el cambio y vuelve a entrenar para generar un modelo y evidencias coherentes. |
| No se abre una web al ejecutar demo | La demo actual imprime resultados en terminal; el frontend y la API forman parte de la integración pendiente. |

Referencias oficiales: [Git clone](https://git-scm.com/docs/git-clone), [Git push](https://git-scm.com/docs/git-push) y [entornos virtuales de Python 3.12](https://docs.python.org/3.12/library/venv.html).
