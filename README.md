# 🔬 Settling Interface Detection

Aplicación web para detección automática de interfaces de sedimentación en videos utilizando Deep Learning.

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](https://huggingface.co/spaces/dzjuca/settling-gradio)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## 📋 Descripción

Esta aplicación procesa videos de ensayos de sedimentación y detecta automáticamente la interfaz sólido-líquido utilizando un modelo de segmentación semántica (U-Net con encoder ResNet34). Genera:

- 📹 Video procesado con overlay de la interfaz detectada
- 📊 Archivo CSV con datos de altura vs tiempo
- 📈 Gráfica de la curva de sedimentación

## 🚀 Demo en Vivo

Prueba la aplicación aquí: [Settling Interface Detection](https://huggingface.co/spaces/dzjuca/settling-gradio)

## ✨ Características

- ⚡ Procesamiento acelerado con GPU (NVIDIA ZeroGPU)
- 📊 Análisis frame por frame con barra de progreso en tiempo real
- 🎯 Detección precisa de interfaces mediante Deep Learning
- 📥 Descarga de resultados en múltiples formatos
- 🔄 Interfaz intuitiva para análisis de múltiples ensayos

## 🛠️ Tecnologías

- **Framework UI:** Gradio
- **Deep Learning:** PyTorch, Segmentation Models PyTorch
- **Procesamiento:** OpenCV, NumPy, Pandas
- **Visualización:** Matplotlib
- **Deployment:** Hugging Face Spaces

## 📦 Instalación Local

### Prerrequisitos

- Python 3.10 o superior
- CUDA (opcional, para aceleración GPU)

### Pasos

1. Clona el repositorio:
```bash
git clone https://github.com/dzjuca/settling-ai-gradio.git
cd settling-ai-gradio
```

2. Crea un entorno virtual:
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. Instala las dependencias:
```bash
pip install -r requirements.txt
```

4. Descarga el modelo entrenado:
```bash
# Descarga desde Hugging Face Hub
huggingface-cli download dzjuca/settling-model best_model.pth --local-dir .
```

5. Ejecuta la aplicación:
```bash
python app.py
```

La aplicación estará disponible en

`https://bvltamrkhkw4v3xjbeazgs.streamlit.app`
`https://huggingface.co/spaces/dzjuca/settling-gradio`

## 📖 Uso

1. **Ingresa el nombre del ensayo** (ej: "Ensayo_01")
2. **Selecciona el intervalo de tiempo** entre frames (5s, 10s, 20s, 30s, 60s)
3. **Sube tu video** de sedimentación (formatos: MP4, AVI, MOV)
4. **Click en "Procesar con GPU"** y espera los resultados
5. **Descarga** el video procesado, CSV y gráfica
6. **Click en "Analizar Nuevo Ensayo"** para resetear

## 📁 Estructura del Proyecto
```
settling-ai-gradio/
│
├── app.py                 # Aplicación principal Gradio
├── utils.py               # Funciones de procesamiento
├── best_model.pth         # Modelo U-Net entrenado
├── requirements.txt       # Dependencias
├── README.md             # Este archivo
└── .gitignore            # Archivos ignorados
```

## 🧠 Modelo

- **Arquitectura:** U-Net con encoder ResNet34
- **Framework:** PyTorch + Segmentation Models PyTorch
- **Entrenamiento:** Transfer learning con pesos de ImageNet
- **Entrada:** Imágenes RGB (frames del video)
- **Salida:** Máscara binaria de la interfaz

## 📊 Resultados

La aplicación genera:

1. **Video procesado:**
   - Línea verde: interfaz detectada punto por punto
   - Línea azul: promedio horizontal de la interfaz
   - Texto: altura en píxeles desde el fondo

2. **Archivo CSV:** Datos tabulares con:
   - Número de frame
   - Tiempo (segundos y minutos)
   - Altura de la interfaz (píxeles)

3. **Gráfica:** Curva de sedimentación (altura vs tiempo)

## 🔧 Configuración Avanzada

Para modificar parámetros, edita las constantes en `app.py`:
```python
MODEL_PATH = "best_model.pth"      # Ruta del modelo
FPS_OUTPUT = 30                     # FPS del video de salida
```

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Por favor:

1. Fork el proyecto
2. Crea una rama para tu feature (`git checkout -b feature/AmazingFeature`)
3. Commit tus cambios (`git commit -m 'Add some AmazingFeature'`)
4. Push a la rama (`git push origin feature/AmazingFeature`)
5. Abre un Pull Request

## 📝 Licencia

Este proyecto está bajo la Licencia MIT. Ver el archivo `LICENSE` para más detalles.

## 👨‍🎓 Autor

**Daniel Juca**
- Universidad Yachay Tech - Maestría en Data Science
- GitHub: [@dzjuca](https://github.com/dzjuca)
- Hugging Face: [@dzjuca](https://huggingface.co/dzjuca)

## 🙏 Agradecimientos

- Universidad Yachay Tech - Programa de Maestría en Data Science
- Hugging Face por proporcionar la infraestructura de Spaces
- Comunidad de PyTorch y Segmentation Models PyTorch

## 📧 Contacto

Para preguntas o sugerencias, abre un issue en este repositorio.

---

⭐ Si este proyecto te fue útil, considera darle una estrella en GitHub!
```

---

## Archivos adicionales sugeridos:

### `LICENSE` (MIT):
```
MIT License

Copyright (c) 2025 Daniel Juca
