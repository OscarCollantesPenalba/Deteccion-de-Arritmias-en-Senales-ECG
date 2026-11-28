"""Funciones comunes para cargar y visualizar los ECG de MIT-BIH.

Uso desde cualquier notebook de la carpeta src/notebooks/:

    import sys
    sys.path.append('..')
    from ecg import *
"""
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb
from scipy import signal

# --------------------------------------------------------------------------
# Rutas del proyecto (calculadas a partir de la ubicación de este fichero,
# así funcionan igual desde cualquier carpeta)
# --------------------------------------------------------------------------
RAIZ = Path(__file__).resolve().parent.parent
RUTA_MITDB = RAIZ / 'datos' / 'mitdb'
RUTA_NSRDB = RAIZ / 'datos' / 'nsrdb'
RUTA_FIGURAS = RAIZ / 'informe' / 'figuras'
RUTA_TABLAS = RAIZ / 'informe' / 'tablas'

# Registros con marcapasos: se excluyen según el enunciado
MARCAPASOS = ['102', '104', '107', '217']

# Agrupación de símbolos de latido en clases AAMI (EC57)
CLASES_AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q',
}


# --------------------------------------------------------------------------
# Carga de datos
# --------------------------------------------------------------------------
def descargar_datos(registros_nsr=('16265', '16272', '16273', '16420')):
    """Descarga mitdb completa y algunos registros de nsrdb si sus carpetas están vacías."""
    if not any(RUTA_MITDB.glob('*.hea')):
        wfdb.dl_database('mitdb', dl_dir=str(RUTA_MITDB))
    if not any(RUTA_NSRDB.glob('*.hea')):
        registros_nsr = list(registros_nsr) if registros_nsr else 'all'
        wfdb.dl_database('nsrdb', dl_dir=str(RUTA_NSRDB), records=registros_nsr)
        if registros_nsr == 'all':
            registros_nsr = wfdb.get_record_list('nsrdb')
        (RUTA_NSRDB / 'RECORDS').write_text('\n'.join(registros_nsr))


def lista_registros(ruta, excluir=()):
    """Devuelve los nombres de registro de una carpeta (fichero RECORDS o ficheros .hea)."""
    ruta = Path(ruta)
    fichero = ruta / 'RECORDS'
    if fichero.exists():
        nombres = [l.strip() for l in fichero.read_text().splitlines() if l.strip()]
    else:
        nombres = sorted(f.stem for f in ruta.glob('*.hea'))
    # Solo los que estén realmente descargados
    nombres = [n for n in nombres if (ruta / f'{n}.hea').exists()]
    return [n for n in nombres if n not in excluir]


def cargar_registro(nombre, ruta, sampfrom=0, sampto=None, canales=None):
    """Carga señal y anotaciones de un registro (o de un fragmento con sampfrom/sampto)."""
    camino = str(Path(ruta) / nombre)
    rec = wfdb.rdrecord(camino, sampfrom=sampfrom, sampto=sampto, channels=canales)
    ann = wfdb.rdann(camino, 'atr', sampfrom=sampfrom, sampto=sampto)
    return {
        'nombre': nombre,
        'senal': rec.p_signal,                   # matriz (n_muestras, n_canales) en mV
        'fs': rec.fs,
        'canales': rec.sig_name,
        'unidades': rec.units,
        'muestras_ann': ann.sample - sampfrom,   # índices relativos al fragmento
        'simbolos': np.array(ann.symbol),
    }


def indice_canal(registro, canal='MLII'):
    """Devuelve la posición de un canal por su nombre (o el propio índice si es un entero).

    Si el nombre no existe (p. ej. 'MLII' en nsrdb) devuelve 0.
    Importante: en el registro 114 el orden de canales está invertido (V5, MLII).
    """
    if isinstance(canal, str):
        return registro['canales'].index(canal) if canal in registro['canales'] else 0
    return canal


def latidos(registro):
    """Filtra las anotaciones que son latidos y añade su clase AAMI."""
    es_latido = np.isin(registro['simbolos'], list(CLASES_AAMI))
    muestras = registro['muestras_ann'][es_latido]
    simbolos = registro['simbolos'][es_latido]
    clases = np.array([CLASES_AAMI[s] for s in simbolos])
    return muestras, simbolos, clases


def resumen_base(registros, ruta, base):
    """Tabla con fs, duración, canales y latidos por clase AAMI de cada registro."""
    filas = []
    for nombre in registros:
        camino = str(Path(ruta) / nombre)
        cab = wfdb.rdheader(camino)
        ann = wfdb.rdann(camino, 'atr')
        clases = Counter(CLASES_AAMI[s] for s in ann.symbol if s in CLASES_AAMI)
        filas.append({
            'base': base,
            'registro': nombre,
            'fs': cab.fs,
            'duracion_min': round(cab.sig_len / cab.fs / 60, 1),
            'canales': ', '.join(cab.sig_name),
            **{k: clases.get(k, 0) for k in 'NSVFQ'},
        })
    df = pd.DataFrame(filas)
    df['total'] = df[list('NSVFQ')].sum(axis=1)
    return df


# --------------------------------------------------------------------------
# Preprocesamiento (notebook 02)
# --------------------------------------------------------------------------
def disenar_filtros(fs, f_alta=0.5, f_baja=40.0, orden_alta=2, orden_baja=4):
    """Filtros Butterworth en secciones de segundo orden (SOS).

    - Paso alto (f_alta): elimina la deriva de línea base y la componente continua.
    - Paso bajo (f_baja): elimina ruido muscular y la interferencia de red (60 Hz).
    Al aplicarse con filtrado bidireccional (sosfiltfilt) el orden efectivo se duplica
    y la fase es nula, así que no se desplazan ni deforman las ondas del ECG.
    """
    sos_alta = signal.butter(orden_alta, f_alta, btype='highpass', fs=fs, output='sos')
    sos_baja = signal.butter(orden_baja, f_baja, btype='lowpass', fs=fs, output='sos')
    return sos_alta, sos_baja


def preprocesar(x, fs, f_alta=0.5, f_baja=40.0, notch=None):
    """Filtra un ECG: paso alto + paso bajo (fase cero) y, opcionalmente, notch."""
    sos_alta, sos_baja = disenar_filtros(fs, f_alta, f_baja)
    y = signal.sosfiltfilt(sos_alta, x)
    if notch is not None and notch < fs / 2:
        b, a = signal.iirnotch(notch, Q=30, fs=fs)
        y = signal.filtfilt(b, a, y)
    return signal.sosfiltfilt(sos_baja, y)


# --------------------------------------------------------------------------
# Segmentación en latidos (notebook 03)
# --------------------------------------------------------------------------
def ajustar_picos(x, muestras, fs, ventana=0.05):
    """Mueve cada anotación al máximo de |x| en ±ventana segundos (pico R).

    La posición anotada no siempre coincide con el pico R (en nsrdb cae unas
    muestras antes), y para promediar latidos hace falta alinearlos bien.
    """
    w = int(round(ventana * fs))
    picos = np.empty_like(muestras)
    for i, m in enumerate(muestras):
        a, b = max(m - w, 0), min(m + w + 1, len(x))
        picos[i] = a + np.argmax(np.abs(x[a:b]))
    return picos


def extraer_latidos(registros, ruta, t_antes=0.25, t_despues=0.45, canal='MLII',
                    clases=('N', 'S', 'V', 'F'), sampto=None, f_alta=0.5, f_baja=40.0):
    """Preprocesa los registros y recorta una ventana alrededor de cada latido.

    Devuelve:
      - df: una fila por latido con registro, posición del pico R, símbolo, clase y
        los intervalos RR: anterior, siguiente y dos ritmos locales de referencia
        (rr_local: mediana de los RR de los latidos normales cercanos, usando las
        anotaciones; rr_local_ciego: mediana de todos los RR cercanos, sin etiquetas).
      - segmentos: matriz (n_latidos, n_muestras) con cada latido filtrado.
      - fs: frecuencia de muestreo (igual en todos los registros de una base).
    Los RR se calculan con todos los latidos anotados (también los de clases
    descartadas), así un latido no se considera prematuro por error.
    """
    filas, segmentos, fs_base = [], [], None
    for nombre in registros:
        r = cargar_registro(nombre, ruta, sampto=sampto)
        fs = r['fs']
        fs_base = fs_base or fs
        x = preprocesar(r['senal'][:, indice_canal(r, canal)], fs, f_alta, f_baja)
        m, s, cl = latidos(r)
        picos = ajustar_picos(x, m, fs)

        rr = np.diff(picos) / fs
        rr_prev = np.r_[np.nan, rr]
        rr_next = np.r_[rr, np.nan]
        # Ritmo de referencia: mediana de los RR de latidos N cercanos (±20 latidos).
        # Si no hay latidos N alrededor, se usa la mediana de todos los RR cercanos.
        rr_n = pd.Series(np.where(cl == 'N', rr_prev, np.nan))
        rr_local = rr_n.rolling(41, center=True, min_periods=3).median()
        rr_todos = pd.Series(rr_prev).rolling(41, center=True, min_periods=3).median()
        rr_local = rr_local.fillna(rr_todos).to_numpy()
        # Versión "ciega" (sin usar las etiquetas): mediana de todos los RR cercanos.
        # Es la que podría usar un detector real, que no sabe qué latidos son normales.
        rr_local_ciego = rr_todos.to_numpy()

        n_antes, n_despues = int(round(t_antes * fs)), int(round(t_despues * fs))
        validos = (np.isin(cl, clases) & (picos - n_antes >= 0) & (picos + n_despues <= len(x))
                   & ~np.isnan(rr_prev) & ~np.isnan(rr_next))
        for i in np.flatnonzero(validos):
            segmentos.append(x[picos[i] - n_antes: picos[i] + n_despues])
        filas.append(pd.DataFrame({
            'registro': nombre, 'pico': picos[validos], 'simbolo': s[validos],
            'clase': cl[validos], 'rr_prev': rr_prev[validos], 'rr_next': rr_next[validos],
            'rr_local': rr_local[validos], 'rr_local_ciego': rr_local_ciego[validos],
        }))
    df = pd.concat(filas, ignore_index=True)
    return df, np.array(segmentos, dtype=np.float32), fs_base


# --------------------------------------------------------------------------
# Visualización
# --------------------------------------------------------------------------
def guardar_figura(nombre):
    """Guarda la figura actual en informe/figuras/<nombre>.png."""
    RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.savefig(RUTA_FIGURAS / f'{nombre}.png', dpi=150, bbox_inches='tight')


# Colores fijos por clase para que todas las figuras sean coherentes
COLORES_CLASE = {'N': '#2a7ab9', 'S': '#e08a1e', 'V': '#c0392b', 'F': '#7d5ba6'}


def dibujar_fragmento(registro, t_ini=0, duracion=10, canal='MLII', guardar=False):
    """Dibuja un fragmento de señal con el símbolo de cada latido encima."""
    fs = registro['fs']
    canal = indice_canal(registro, canal)

    i0, i1 = int(t_ini * fs), int((t_ini + duracion) * fs)
    t = np.arange(i0, i1) / fs
    x = registro['senal'][i0:i1, canal]

    m, s, _ = latidos(registro)
    dentro = (m >= i0) & (m < i1)

    plt.figure(figsize=(14, 3.5))
    plt.plot(t, x, lw=0.8)

    # Todas las etiquetas a la misma altura, por encima de la señal
    rango = x.max() - x.min()
    y_etiqueta = x.max() + 0.1 * rango
    for mi, si in zip(m[dentro], s[dentro]):
        plt.text(mi / fs, y_etiqueta, si, ha='center', fontsize=9,
                 color='red' if si != 'N' else 'green')
    plt.ylim(x.min() - 0.05 * rango, x.max() + 0.25 * rango)

    plt.xlabel('Tiempo (s)')
    plt.ylabel(f"{registro['canales'][canal]} ({registro['unidades'][canal]})")
    plt.title(f"Registro {registro['nombre']} — {duracion} s desde t = {t_ini} s")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if guardar:
        guardar_figura(f"fragmento_{registro['nombre']}_t{t_ini}")
    plt.show()
