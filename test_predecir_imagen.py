import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

import predecir_imagen as demo


class PruebasImagen(unittest.TestCase):
    def test_reconocimiento_convierte_rgb_y_respeta_orden_de_clases(self):
        red = Mock(return_value=torch.zeros(1, 576))
        transformar = Mock(return_value=torch.zeros(3, 224, 224))
        clasificador = Mock(classes_=np.array(["paper", "cardboard"]))
        clasificador.predict_proba.return_value = np.array([[0.1, 0.9]])
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "imagen.png"
            Image.new("L", (8, 8)).save(ruta)
            clase, puntuacion = demo.reconocer_imagen(ruta, red, transformar, clasificador)
        self.assertEqual(transformar.call_args.args[0].mode, "RGB")
        self.assertEqual(tuple(red.call_args.args[0].shape), (1, 3, 224, 224))
        self.assertEqual(clase, "cardboard")
        self.assertAlmostEqual(puntuacion, 0.9)

    def test_material_ambiguo_no_se_envia_al_modelo_de_contenedores(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "foto.jpg"
            ruta.touch()
            with (patch("sys.argv", ["predecir_imagen.py", str(ruta)]),
                  patch.object(demo.config, "MODELO_IMAGENES", ruta),
                  patch.object(demo.joblib, "load"),
                  patch.object(demo, "cargar_extractor", return_value=(Mock(), Mock())),
                  patch.object(demo, "reconocer_imagen") as reconocer,
                  patch.object(demo, "cargar_predictor") as cargar,
                  contextlib.redirect_stdout(io.StringIO()) as salida):
                for clase in ("glass", "plastic", "metal", "trash"):
                    with self.subTest(clase=clase):
                        reconocer.return_value = (clase, 0.9)
                        demo.main()
                cargar.assert_not_called()
                self.assertIn("No se propone contenedor", salida.getvalue())

    def test_carton_se_conecta_al_predictor_de_texto(self):
        predictor = Mock(return_value=(["Gris", "Azul"], np.array([0.1, 0.9])))
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "foto.jpg"
            ruta.touch()
            with (patch("sys.argv", ["predecir_imagen.py", str(ruta)]),
                  patch.object(demo.config, "MODELO_IMAGENES", ruta),
                  patch.object(demo.joblib, "load"),
                  patch.object(demo, "cargar_extractor", return_value=(Mock(), Mock())),
                  patch.object(demo, "reconocer_imagen", return_value=("cardboard", 0.9)),
                  patch.object(demo, "cargar_predictor", return_value=predictor) as cargar,
                  contextlib.redirect_stdout(io.StringIO()) as salida):
                demo.main()
        cargar.assert_called_once_with("svm")
        predictor.assert_called_once_with("carton")
        self.assertIn("Contenedor propuesto: Azul", salida.getvalue())

    def test_imagen_invalida_no_se_oculta(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "invalida.jpg"
            ruta.write_bytes(b"no es una imagen")
            with self.assertRaises(UnidentifiedImageError):
                demo.reconocer_imagen(ruta, Mock(), Mock(), Mock())


if __name__ == "__main__":
    unittest.main()
