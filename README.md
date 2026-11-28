# Detección de arritmias en señales ECG

Trabajo de la asignatura **Señales y Sistemas** (curso 2026–2027), propuesta 5: análisis de señales ECG de las bases MIT-BIH Arrhythmia y MIT-BIH Normal Sinus Rhythm (PhysioNet) para identificar características útiles en la detección de arritmias.

## Estructura

```
├── docs/          Enunciado y artículos de referencia
├── datos/         Registros de PhysioNet (mitdb y nsrdb), descargados con wfdb
├── src/ecg.py     Funciones comunes: carga, agrupación en clases AAMI, gráficas
├── notebooks/     Un notebook por etapa del análisis
└── informe/       Figuras y tablas generadas por los notebooks, e informe final
```

## Notebooks

| Notebook | Contenido |
|---|---|
| `01_carga_datos.ipynb` | Descarga, carga de registros, clases AAMI y tablas resumen |
| `02_preprocesamiento.ipynb` | Espectro, artefactos y diseño de filtros *(pendiente)* |
| `03_segmentacion_latidos.ipynb` | Segmentación en latidos y análisis por clase *(pendiente)* |
| `04_caracteristicas.ipynb` | Características y comparación entre clases *(pendiente)* |

Se ejecutan en orden desde la carpeta `notebooks/`. Las figuras y tablas se guardan automáticamente en `informe/`.

## Instalación

```bash
pip install -r requirements.txt
```

Si la carpeta `datos/` no existe, el notebook 1 la descarga de PhysioNet (`mitdb` completa y 4 registros de `nsrdb`).

## Datos

- **MIT-BIH Arrhythmia Database** — https://physionet.org/content/mitdb/1.0.0/ — 48 registros de ~30 min a 360 Hz. Se excluyen los registros con marcapasos (102, 104, 107, 217).
- **MIT-BIH Normal Sinus Rhythm Database** — https://physionet.org/content/nsrdb/1.0.0/ — 18 registros de ~24 h a 128 Hz. Se usan 16265, 16272, 16273 y 16420.
