"""Ejemplo de predicción simulada desde la terminal.

Ejemplo: python predecir.py --origen "Portal 80" --destino "Las Aguas" \
    --hora 18 --dia 2 --lluvia 1 --congestion alta --pasajeros 130 --transbordos 2 --duracion 56
"""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from src.modelo import MODELO, CARACTERISTICAS


def analizar_argumentos():
    p = argparse.ArgumentParser(description="Predicción académica (NO operativa) de demora alta")
    p.add_argument("--origen", default="Portal 80")
    p.add_argument("--destino", default="Las Aguas")
    p.add_argument("--hora", type=int, default=18)
    p.add_argument("--dia", type=int, default=2, help="0=lunes ... 6=domingo")
    p.add_argument("--lluvia", type=int, choices=[0, 1], default=1)
    p.add_argument("--congestion", choices=["baja", "media", "alta"], default="alta")
    p.add_argument("--pasajeros", type=int, default=130)
    p.add_argument("--transbordos", type=int, default=2)
    p.add_argument("--duracion", type=int, default=56)
    return p.parse_args()


def main():
    args = analizar_argumentos()
    if not (0 <= args.dia <= 6 and 0 <= args.hora <= 23 and args.pasajeros >= 0 and args.duracion >= 0):
        raise SystemExit("Los valores de día, hora, pasajeros y duración no son válidos")
    if not Path(MODELO).exists():
        raise SystemExit("Primero ejecuta: python entrenar.py")
    modelo = joblib.load(MODELO)  # Cargar solamente un archivo joblib de confianza, generado por este proyecto.
    ejemplo = pd.DataFrame([{
        "origen": args.origen, "destino": args.destino, "dia_semana": args.dia,
        "hora": args.hora, "lluvia": args.lluvia, "congestion": args.congestion,
        "pasajeros_estimados": args.pasajeros, "transbordos": args.transbordos,
        "duracion_base_min": args.duracion,
    }], columns=CARACTERISTICAS)
    clase = int(modelo.predict(ejemplo)[0])
    prob = float(modelo.predict_proba(ejemplo)[0, 1])
    print(f"Predicción SIMULADA: {'Demora alta (>=10 min)' if clase else 'Sin demora alta (<10 min)'}")
    print(f"Probabilidad estimada por el árbol: {prob:.1%} (NO calibrada, NO aplicable a viajes reales)")


if __name__ == "__main__":
    main()
