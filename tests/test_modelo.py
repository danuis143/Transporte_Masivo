"""Pruebas automáticas del ejercicio académico."""
import unittest
from pathlib import Path
import numpy as np
from src.generar_datos import generar_viajes, cargar_red, duracion_menor
from src.modelo import (CARACTERISTICAS, crear_pipeline, separar_datos, validar_datos)


class PruebasModelo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = generar_viajes(cantidad=400, semilla=42)

    def test_01_red_academica_tiene_15_estaciones_y_17_tramos(self):
        vecinos = cargar_red()
        self.assertEqual(len(vecinos), 15)
        self.assertEqual(sum(map(len, vecinos.values())) // 2, 17)

    def test_02_red_tiene_camino_para_portal_80_a_las_aguas(self):
        d = duracion_menor("Portal 80", "Las Aguas", cargar_red())
        self.assertGreater(d, 0)

    def test_03_reproducibilidad_semilla(self):
        a = generar_viajes(150, semilla=42)
        b = generar_viajes(150, semilla=42)
        self.assertTrue(a.equals(b))

    def test_04_semilla_diferente_produce_datos_diferentes(self):
        self.assertFalse(generar_viajes(150, 42).equals(generar_viajes(150, 43)))

    def test_05_sin_valores_nulos(self):
        self.assertFalse(self.df.isna().any().any())

    def test_06_validaciones_aprobadas(self):
        validar_datos(self.df)

    def test_07_sin_fuga_de_informacion(self):
        self.assertNotIn("demora_min_simulada", CARACTERISTICAS)
        self.assertNotIn("id_viaje", CARACTERISTICAS)
        self.assertNotIn("demora_alta", CARACTERISTICAS)

    def test_08_dos_clases_presentes(self):
        self.assertEqual(set(self.df.demora_alta.unique()), {0, 1})

    def test_09_regla_clase_corresponde_a_demora(self):
        esperado = (self.df.demora_min_simulada >= 10).astype(int)
        self.assertTrue(esperado.equals(self.df.demora_alta))

    def test_10_train_test_sin_filas_compartidas(self):
        X_ent, X_prueba, _, _ = separar_datos(self.df)
        self.assertTrue(set(X_ent.index).isdisjoint(X_prueba.index))
        self.assertEqual(len(X_ent) + len(X_prueba), len(self.df))

    def test_11_modelo_entrena_y_predice(self):
        X_ent, X_prueba, y_ent, _ = separar_datos(self.df)
        m = crear_pipeline().fit(X_ent, y_ent)
        pred = m.predict(X_prueba)
        self.assertEqual(len(pred), len(X_prueba))
        self.assertTrue(set(np.unique(pred)).issubset({0, 1}))

    def test_12_procesa_categoria_desconocida(self):
        X_ent, X_prueba, y_ent, _ = separar_datos(self.df)
        m = crear_pipeline().fit(X_ent, y_ent)
        ejemplo = X_prueba.iloc[[0]].copy()
        ejemplo.loc[:, "origen"] = "ESTACION_DESCONOCIDA"
        self.assertIn(int(m.predict(ejemplo)[0]), [0, 1])


if __name__ == "__main__":
    unittest.main()
