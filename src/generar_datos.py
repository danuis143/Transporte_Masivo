"""Genera observaciones SIMULADAS de movilidad sobre una red didáctica.

NO son registros de TransMilenio ni mediciones de Bogotá. Cada fila representa
un viaje hipotético entre estaciones de una red simplificada del trabajo previo.
"""
from __future__ import annotations
import heapq
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RED = RAIZ / "data" / "red_referencia_academica.csv"
DATOS = RAIZ / "data" / "viajes_simulados.csv"
SEMILLA = 42


def cargar_red(ruta: Path = RED):
    tramos = pd.read_csv(ruta, encoding="utf-8")
    vecinos = {}
    for fila in tramos.itertuples(index=False):
        vecinos.setdefault(fila.origen, []).append((fila.destino, int(fila.minutos_base_tramo)))
        vecinos.setdefault(fila.destino, []).append((fila.origen, int(fila.minutos_base_tramo)))
    return vecinos


def duracion_menor(origen: str, destino: str, vecinos: dict) -> int:
    """Costo base orientativo con Dijkstra; no representa el horario real."""
    cola, mejor = [(0, origen)], {origen: 0}
    while cola:
        costo, estacion = heapq.heappop(cola)
        if costo > mejor[estacion]:
            continue
        if estacion == destino:
            return costo
        for siguiente, minutos in vecinos[estacion]:
            nuevo = costo + minutos
            if nuevo < mejor.get(siguiente, float("inf")):
                mejor[siguiente] = nuevo
                heapq.heappush(cola, (nuevo, siguiente))
    raise ValueError(f"No hay ruta entre {origen} y {destino}")


def generar_viajes(cantidad: int = 1500, semilla: int = SEMILLA) -> pd.DataFrame:
    """Genera un conjunto ficticio reproducible, sin información personal."""
    if cantidad < 100:
        raise ValueError("Se requieren al menos 100 viajes para el ejemplo académico")
    rng = np.random.default_rng(semilla)
    vecinos = cargar_red()
    estaciones = sorted(vecinos)
    registros = []
    congestiones = ["baja", "media", "alta"]
    for i in range(cantidad):
        origen, destino = rng.choice(estaciones, size=2, replace=False)
        hora = int(rng.integers(5, 23))
        dia_semana = int(rng.integers(0, 7))  # lunes = 0
        pico = (6 <= hora <= 9 or 16 <= hora <= 19) and dia_semana < 5
        lluvia = int(rng.random() < (0.38 if dia_semana >= 5 else 0.30))
        congestion = str(rng.choice(congestiones, p=[0.18, 0.41, 0.41] if pico else [0.42, 0.40, 0.18]))
        pasajeros = int(np.clip(rng.normal(104 if pico else 65, 30), 15, 180))
        # Transbordos hipotéticos basados en el número de saltos aproximado.
        base = duracion_menor(str(origen), str(destino), vecinos)
        transbordos = int(min(3, max(0, round(base / 22) - 1)))
        # Proceso de generación transparente; contiene ruido, no datos reales.
        efecto_congestion = {"baja": 0.0, "media": 4.5, "alta": 10.0}[congestion]
        demora = (1.2 + efecto_congestion + 4.4 * lluvia +
                  2.6 * pico + 0.060 * max(0, pasajeros - 75) +
                  1.1 * transbordos + 0.018 * base +
                  rng.normal(0, 4.8))
        demora = float(round(max(0, demora), 2))
        registros.append({
            "id_viaje": i + 1, "origen": str(origen), "destino": str(destino),
            "dia_semana": dia_semana, "hora": hora, "lluvia": lluvia,
            "congestion": congestion, "pasajeros_estimados": pasajeros,
            "transbordos": transbordos, "duracion_base_min": base,
            "demora_min_simulada": demora, "demora_alta": int(demora >= 10.0)
        })
    return pd.DataFrame(registros)


def guardar_viajes(ruta: Path = DATOS, cantidad: int = 1500, semilla: int = SEMILLA) -> Path:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    generar_viajes(cantidad, semilla).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


if __name__ == "__main__":
    salida = guardar_viajes()
    print(f"CSV simulado generado: {salida}")
