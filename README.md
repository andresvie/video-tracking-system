# Trabajo 4: Sistema de Detección y Seguimiento de Objetos en Video

**Visión por Computador 3009228**  
Semestre 2025-02 - Facultad de Minas  
Universidad Nacional de Colombia – Departamento de Ciencias de la Computación y de la Decisión

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema completo de detección y seguimiento de objetos en video utilizando modelos YOLO (You Only Look Once). El sistema permite detectar, clasificar y rastrear múltiples objetos en secuencias de video, generando análisis estadísticos y visualizaciones detalladas.

El trabajo se divide en etapas principales:

1. **Etapa 1: Detección de Objetos** - Detección y clasificación de objetos usando YOLO
2. **Etapa 2: Seguimiento de Objetos** - Rastreo temporal de objetos entre frames (próximamente)
3. **Etapa 3: Aplicación Práctica** - Generación de métricas y visualizaciones (próximamente)

## 📁 Estructura del Proyecto

```
video-tracking-system/
├── README.md                          # Este archivo
├── requirements.txt                   # Dependencias del proyecto
├── pytest.ini                        # Configuración de pytest
├── index.html                        # Página web para GitHub Pages
│
├── data/                             # Datos del proyecto
│   ├── person-bicycle-car-detection.mp4  # Video de prueba
│   └── test_image.jpg                # Imagen de prueba
│
├── src/                              # Código fuente principal
│   ├── __init__.py
│   └── detector.py                   # Detector YOLO y analizador de resultados
│
├── notebooks/                        # Notebooks de Jupyter para ejecución
│   ├── etapa1_deteccion_objetos.ipynb  # Etapa 1: Detección de objetos
│   └── yolov8n.pt                    # Modelo YOLO pre-entrenado
│
├── results/                          # Resultados generados
│   └── etapa1/                       # Resultados de la Etapa 1
│       ├── person-bicycle-car-detection_detected.mp4  # Video con detecciones
│       ├── person-bicycle-car-detection_detected_web.mp4  # Video web
│       ├── test_image_detected.jpg   # Imagen con detecciones
│       ├── resultados_deteccion.json # Resultados en JSON
│       ├── reporte_etapa1.md         # Reporte detallado
│       ├── estadisticas_deteccion.png # Gráficas de estadísticas
│       ├── frames_representativos.png # Frames representativos
│       └── comparison_image.png      # Comparación de resultados
│
└── tests/                            # Pruebas unitarias
    └── __init__.py
```

## 🚀 Instalación

### Requisitos Previos

- **Python 3.9**
- **pip** (gestor de paquetes de Python)
- **Git** (opcional, para clonar el repositorio)
- **CUDA** (opcional, para aceleración GPU)

### Pasos de Instalación

1. **Clonar o descargar el repositorio**:
```bash
git clone <url-del-repositorio>
cd video-tracking-system
```

2. **Crear un entorno virtual** (altamente recomendado):
```bash
# En macOS/Linux:
python3 -m venv venv
source venv/bin/activate

# En Windows:
python3 -m venv venv
venv\Scripts\activate
```

3. **Instalar las dependencias**:
```bash
pip install -r requirements.txt
```

Las dependencias principales incluyen:
- `ultralytics` (modelos YOLO v8)
- `torch` y `torchvision` (PyTorch para deep learning)
- `opencv-python` (procesamiento de video e imágenes)
- `numpy` (cálculo numérico)
- `matplotlib` y `seaborn` (visualización)
- `jupyter` y `ipywidgets` (para ejecutar notebooks)
- `tqdm` (barras de progreso)
- `Pillow` (procesamiento de imágenes)

**Nota**: La instalación puede tardar 5-10 minutos y requerir aproximadamente 2 GB de espacio en disco.

## 📖 Cómo Ejecutar el Proyecto

El proyecto se ejecuta principalmente a través de **Jupyter Notebooks**. Cada notebook corresponde a una etapa del trabajo.

### Etapa 1: Detección de Objetos

Esta etapa implementa la detección y clasificación de objetos en video usando modelos YOLO.

**Ejecución:**
```bash
# Opción 1: Jupyter Notebook (interfaz clásica)
jupyter notebook notebooks/etapa1_deteccion_objetos.ipynb

# Opción 2: JupyterLab (interfaz moderna, recomendada)
jupyter lab notebooks/etapa1_deteccion_objetos.ipynb
```

**Qué hace este notebook:**
- Carga y configura el modelo YOLO (YOLOv8)
- Procesa imágenes individuales para detección de objetos
- Procesa videos completos frame por frame
- Genera videos anotados con bounding boxes y etiquetas
- Calcula estadísticas de detección (conteos por clase, distribución temporal)
- Crea visualizaciones y reportes detallados
- Guarda resultados en formato JSON y Markdown

**Resultados generados:**
- `results/etapa1/`: Videos procesados, imágenes anotadas, estadísticas y reportes
- `results/etapa1/person-bicycle-car-detection_detected.mp4`: Video con detecciones
- `results/etapa1/resultados_deteccion.json`: Datos estructurados de detecciones
- `results/etapa1/reporte_etapa1.md`: Reporte detallado en Markdown
- `results/etapa1/estadisticas_deteccion.png`: Gráficas de análisis

### Uso Rápido con Python

También puedes usar el módulo directamente desde Python:

```python
from src.detector import YOLODetector, quick_detect

# Opción 1: Función rápida
stats = quick_detect('data/person-bicycle-car-detection.mp4', 
                     output_dir='results/etapa1')

# Opción 2: Uso detallado
detector = YOLODetector(model_name='yolov8n.pt', confidence=0.25)
results = detector.detect_video('data/person-bicycle-car-detection.mp4',
                                output_path='results/etapa1/output.mp4')
```

## 🧪 Pruebas Unitarias

El proyecto incluye pruebas unitarias para validar la funcionalidad de los módulos.

**Ejecutar todas las pruebas:**
```bash
pytest tests/
```

**Ejecutar pruebas con cobertura:**
```bash
pytest tests/ --cov=src --cov-report=html
```

Las pruebas cubren:
- ✅ Detección de objetos en imágenes
- ✅ Procesamiento de video
- ✅ Generación de estadísticas
- ✅ Visualización de resultados

## 🔧 Módulos del Proyecto

### `src/detector.py`

#### Clase `YOLODetector`
Detector de objetos usando modelos YOLO (YOLOv8).

**Métodos principales:**
- `__init__(model_name, confidence, device)`: Inicializa el detector
- `detect_frame(frame, conf)`: Detecta objetos en un frame individual
- `detect_video(video_path, output_path, save_frames, frame_interval)`: Procesa un video completo
- `detect_image(image_path, output_path)`: Detecta objetos en una imagen
- `save_results(results, output_path)`: Guarda resultados en formato JSON

**Características:**
- Soporta modelos YOLOv8 (nano, small, medium, large, xlarge)
- Configuración de umbral de confianza
- Soporte para CPU y GPU (CUDA)
- Anotación automática con bounding boxes y etiquetas
- Estadísticas en tiempo real

#### Clase `DetectionAnalyzer`
Analizador y visualizador de resultados de detección.

**Métodos principales:**
- `plot_detection_stats(stats, save_path)`: Genera gráficas de estadísticas
- `create_detection_report(stats, output_path)`: Crea reporte en Markdown

**Visualizaciones generadas:**
- Distribución de detecciones por frame
- Conteo de detecciones por clase de objeto
- Timeline de detecciones a lo largo del video
- Métricas resumen (FPS, totales, promedios)

#### Función `quick_detect()`
Función de conveniencia para procesamiento rápido de video con generación automática de reportes.

## 📊 Métricas y Resultados

### Métricas de Detección

- **Total de Detecciones**: Número total de objetos detectados en todo el video
- **Detecciones por Frame**: Promedio, máximo y mínimo de objetos por frame
- **Distribución por Clase**: Conteo y porcentaje de cada tipo de objeto detectado
- **Velocidad de Procesamiento**: FPS (frames por segundo) de procesamiento
- **Tiempo Total**: Tiempo requerido para procesar el video completo

### Clases Detectables

El modelo YOLOv8 puede detectar 80 clases de objetos COCO, incluyendo:
- Personas (person)
- Vehículos (car, bus, truck, motorcycle, bicycle)
- Animales (cat, dog, bird, horse, etc.)
- Objetos comunes (cell phone, laptop, book, etc.)
- Deportes (sports ball, tennis racket, skateboard, etc.)
- Y muchas más...

### Ejemplo de Resultados

Basado en el procesamiento del video de prueba (`person-bicycle-car-detection.mp4`):

- **Total de Frames**: 647
- **Tiempo de Procesamiento**: ~25 segundos
- **Velocidad**: ~25 FPS
- **Clases Detectadas**: person (52.62%), car (20.48%), bicycle (15.24%), y otras

Los resultados completos están disponibles en `results/etapa1/reporte_etapa1.md`.

## 🎯 Flujo de Trabajo Recomendado

1. **Instalar dependencias** (ver sección Instalación)
2. **Ejecutar Etapa 1** para detectar objetos en video
3. **Revisar resultados** en `results/etapa1/`:
   - Ver video procesado con detecciones
   - Revisar reporte en Markdown
   - Analizar gráficas de estadísticas
4. **Ajustar parámetros** si es necesario:
   - Cambiar modelo YOLO (yolov8n.pt, yolov8s.pt, etc.)
   - Ajustar umbral de confianza
   - Probar con diferentes videos
5. **Ejecutar pruebas** para validar funcionalidad

## ⚙️ Configuración Avanzada

### Modelos YOLO Disponibles

- `yolov8n.pt` - Nano (más rápido, menos preciso)
- `yolov8s.pt` - Small (balance velocidad/precisión)
- `yolov8m.pt` - Medium (mayor precisión)
- `yolov8l.pt` - Large (alta precisión)
- `yolov8x.pt` - XLarge (máxima precisión, más lento)

### Parámetros Importantes

- **confidence**: Umbral de confianza (0-1). Valores más bajos detectan más objetos pero con más falsos positivos.
- **device**: Dispositivo de procesamiento ('cpu' o 'cuda' para GPU)
- **frame_interval**: Intervalo para guardar frames detallados durante el procesamiento

### Aceleración GPU

Para usar GPU (si está disponible):

```python
detector = YOLODetector(model_name='yolov8n.pt', device='cuda')
```

Esto puede acelerar significativamente el procesamiento (hasta 10x más rápido).

## 📚 Referencias

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You only look once: Unified, real-time object detection*. Proceedings of the IEEE conference on computer vision and pattern recognition.

2. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLO8*. [GitHub Repository](https://github.com/ultralytics/ultralytics)

3. Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014). *Microsoft coco: Common objects in context*. European conference on computer vision.

4. Bochkovskiy, A., Wang, C. Y., & Liao, H. Y. M. (2020). *YOLOv4: Optimal speed and accuracy of object detection*. arXiv preprint arXiv:2004.10934.

5. Redmon, J., & Farhadi, A. (2018). *YOLOv3: An incremental improvement*. arXiv preprint arXiv:1804.02767.

## 🔗 Enlaces Útiles

- [Documentación de Ultralytics YOLO](https://docs.ultralytics.com/)
- [Documentación de OpenCV](https://docs.opencv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [COCO Dataset](https://cocodataset.org/)

## 👥 Contribuciones

Este trabajo fue desarrollado como parte del curso de Visión por Computador:

- **Desarrollador Principal**: Carlos Andrés Viera Mosquera (cviera@unal.edu.co)

## 📝 Licencia

Este proyecto es parte de un trabajo académico de la Universidad Nacional de Colombia.

## 🐛 Solución de Problemas

### Error: "ultralytics no está instalado"
```bash
pip install ultralytics
```

### Error: "No se puede abrir el video"
- Verifica que la ruta del video sea correcta
- Asegúrate de que el formato de video sea compatible (MP4, AVI, etc.)
- Verifica permisos de lectura del archivo

### Procesamiento muy lento
- Considera usar un modelo más pequeño (yolov8n.pt)
- Aumenta el umbral de confianza para reducir detecciones
- Usa GPU si está disponible (device='cuda')
- Reduce la resolución del video de entrada

### Problemas con dependencias
```bash
# Reinstalar todas las dependencias
pip install --upgrade -r requirements.txt
```

---

**Nota**: Para más detalles sobre los resultados y análisis, consulta los notebooks y los archivos en `results/etapa1/`.

