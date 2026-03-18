#!/usr/bin/env python3
"""
Visualización de la simulación de difusión de calor.
Uso: python3 visualizar_calor.py placa_final.csv [titulo]
"""

import sys
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
except ImportError:
    print("Error: se requiere matplotlib.")
    print("Instale con: pip install matplotlib")
    sys.exit(1)

def main():
    if len(sys.argv) < 2:
        print(f"Uso: {sys.argv[0]} archivo.csv [titulo]")
        sys.exit(1)

    archivo = sys.argv[1]
    titulo = sys.argv[2] if len(sys.argv) > 2 else "Distribución de temperatura"

    # Leer CSV
    datos = np.loadtxt(archivo, delimiter=",")
    N = datos.shape[0]

    # Crear figura
    fig, ax = plt.subplots(1, 1, figsize=(8, 7))
    im = ax.imshow(datos, cmap="hot", origin="upper",
                   interpolation="bilinear",
                   vmin=0, vmax=100)

    ax.set_title(f"{titulo}\n(Grilla {N}×{N})", fontsize=14)
    ax.set_xlabel("Columna (j)")
    ax.set_ylabel("Fila (i)")

    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Temperatura (°C)")

    plt.tight_layout()
    nombre_salida = archivo.replace(".csv", ".png")
    plt.savefig(nombre_salida, dpi=150, bbox_inches="tight")
    print(f"Imagen guardada en: {nombre_salida}")
    plt.show()

if __name__ == "__main__":
    main()
