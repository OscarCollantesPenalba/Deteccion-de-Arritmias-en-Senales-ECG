"""Funciones comunes para cargar y visualizar los ECG de MIT-BIH.

Uso desde cualquier notebook de la carpeta notebooks/:

    import sys
    sys.path.append('..')
    from src.ecg import *
"""
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import wfdb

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
# Visualización
# --------------------------------------------------------------------------
def guardar_figura(nombre):
    """Guarda la figura actual en informe/figuras/<nombre>.png."""
    RUTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    plt.savefig(RUTA_FIGURAS / f'{nombre}.png', dpi=150, bbox_inches='tight')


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
