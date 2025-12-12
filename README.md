# Trabajo 4: Sistema de Detección y Seguimiento de Objetos en Video

**Visión por Computador 3009228**  
Semestre 2025-02 - Facultad de Minas  
Universidad Nacional de Colombia – Departamento de Ciencias de la Computación y de la Decisión

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema completo de detección, seguimiento y conteo de objetos en video utilizando modelos YOLO (You Only Look Once) y técnicas de flujo óptico. El sistema permite detectar, clasificar, rastrear y contar múltiples objetos en secuencias de video, generando análisis estadísticos y visualizaciones detalladas.

El trabajo se divide en tres etapas principales:

1. **Etapa 1: Detección de Objetos** - Detección y clasificación de objetos usando YOLO
2. **Etapa 2: Seguimiento de Objetos** - Rastreo temporal de objetos entre frames usando flujo óptico (Lucas-Kanade y Farneback)
3. **Etapa 3: Conteo de Vehículos** - Conteo automático mediante líneas virtuales con clasificación por tipo de vehículo

## 📁 Estructura del Proyecto

```
video-tracking-system/
├── README.md                          # Este archivo
├── requirements.txt                   # Dependencias del proyecto
├── pytest.ini                        # Configuración de pytest
├── index.html                        # Página web para GitHub Pages
│
├── data/                             # Datos del proyecto
│   ├── person-bicycle-car-detection.mp4  # Video de prueba (Etapa 1)
│   ├── store-aisle-detection.mp4     # Video de prueba (Etapa 2)
│   ├── traffic.mp4                   # Video de prueba (Etapa 3)
│   └── test_image.jpg                # Imagen de prueba
│
├── src/                              # Código fuente principal
│   ├── __init__.py
│   ├── detector.py                   # Detector YOLO y analizador de resultados
│   ├── tracker.py                    # Seguimiento con flujo óptico
│   ├── vehicle_counter.py            # Sistema de conteo de vehículos
│   └── pipeline.py                   # Pipeline integrado
│
├── notebooks/                        # Notebooks de Jupyter para ejecución
│   ├── etapa1_deteccion_objetos.ipynb  # Etapa 1: Detección de objetos
│   ├── etapa2_seguimiento.ipynb      # Etapa 2: Seguimiento de objetos
│   ├── etapa3_conteo_vehiculos.ipynb # Etapa 3: Conteo de vehículos
│   └── yolov8n.pt                    # Modelo YOLO pre-entrenado
│
├── results/                          # Resultados generados
│   ├── etapa1/                       # Resultados de la Etapa 1
│   │   ├── person-bicycle-car-detection_detected.mp4
│   │   ├── person-bicycle-car-detection_detected_web.mp4
│   │   ├── test_image_detected.jpg
│   │   ├── resultados_deteccion.json
│   │   ├── reporte_etapa1.md
│   │   ├── estadisticas_deteccion.png
│   │   ├── frames_representativos.png
│   │   └── comparison_image.png
│   ├── etapa2/                       # Resultados de la Etapa 2
│   │   ├── store-aisle-detection_tracked.mp4
│   │   ├── store-aisle-detection_tracked_web.mp4
│   │   ├── store-aisle-detection_statistics.png
│   │   ├── store-aisle-detection_trajectories.png
│   │   ├── store-aisle-detection_stats.json
│   │   ├── store-aisle-detection_report.md
│   │   └── farneback/                # Resultados con método Farneback
│   │       ├── store-aisle-detection_farneback_tracked.mp4
│   │       ├── store-aisle-detection_farneback_statistics.png
│   │       ├── store-aisle-detection_farneback_trajectories.png
│   │       ├── store-aisle-detection_farneback_stats.json
│   │       └── store-aisle-detection_farneback_report.md
│   └── counting/                     # Resultados de la Etapa 3
│       ├── traffic_counted.mp4
│       ├── traffic_counted_web.mp4
│       ├── traffic_counting_plots.png
│       ├── traffic_counting_report.md
│       ├── traffic_counting_stats.json
│       ├── traffic_summary.csv
│       └── traffic_timeline.csv
│
└── tests/                            # Pruebas unitarias
    ├── __init__.py
    └── test_detector.py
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

### Etapa 2: Seguimiento de Objetos

Esta etapa implementa el seguimiento temporal de objetos detectados usando técnicas de flujo óptico.

**Ejecución:**
```bash
jupyter lab notebooks/etapa2_seguimiento.ipynb
```

**Qué hace este notebook:**
- Detecta objetos en cada frame usando YOLO
- Rastrea objetos entre frames usando flujo óptico (Lucas-Kanade y Farneback)
- Asigna identificadores únicos a cada objeto rastreado
- Genera trayectorias y visualizaciones de seguimiento
- Calcula métricas de seguimiento (duración de tracks, cambios de ID, etc.)
- Compara métodos de flujo óptico

**Resultados generados:**
- `results/etapa2/`: Videos con seguimiento, trayectorias y estadísticas
- `results/etapa2/store-aisle-detection_tracked.mp4`: Video con seguimiento
- `results/etapa2/store-aisle-detection_trajectories.png`: Visualización de trayectorias
- `results/etapa2/store-aisle-detection_statistics.png`: Gráficas de estadísticas
- `results/etapa2/farneback/`: Resultados con método Farneback

### Etapa 3: Conteo de Vehículos

Esta etapa implementa el conteo automático de vehículos mediante líneas virtuales.

**Ejecución:**
```bash
jupyter lab notebooks/etapa3_conteo_vehiculos.ipynb
```

**Qué hace este notebook:**
- Detecta vehículos usando YOLO
- Rastrea vehículos con flujo óptico
- Detecta cruces de líneas virtuales de conteo
- Clasifica vehículos por tipo (carro, camión, bus)
- Determina dirección de movimiento
- Genera análisis temporal del flujo de tráfico
- Crea reportes y visualizaciones de conteo

**Resultados generados:**
- `results/counting/`: Videos con conteo, estadísticas y reportes
- `results/counting/traffic_counted.mp4`: Video con conteo en tiempo real
- `results/counting/traffic_counting_plots.png`: Gráficas de análisis
- `results/counting/traffic_counting_report.md`: Reporte detallado
- `results/counting/traffic_summary.csv`: Resumen de conteos
- `results/counting/traffic_timeline.csv`: Timeline de eventos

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

### `src/tracker.py`

#### Clase `OpticalFlowTracker`
Seguimiento de objetos usando flujo óptico (Lucas-Kanade y Farneback).

**Métodos principales:**
- `__init__(method, detector)`: Inicializa el tracker con método de flujo óptico
- `track_video(video_path, output_path)`: Procesa video completo con seguimiento
- `update_tracks(detections, frame)`: Actualiza tracks con nuevas detecciones
- `draw_tracks(frame, tracks)`: Dibuja tracks y trayectorias en frame

**Características:**
- Soporte para métodos Lucas-Kanade y Farneback
- Asignación de IDs únicos a objetos rastreados
- Mantenimiento de trayectorias históricas
- Manejo de oclusiones y pérdidas de track
- Generación de estadísticas de seguimiento

### `src/vehicle_counter.py`

#### Clase `VehicleCounter`
Sistema de conteo de vehículos mediante líneas virtuales.

**Métodos principales:**
- `__init__(detector, tracker, counting_lines)`: Inicializa el contador
- `count_video(video_path, output_path)`: Procesa video y cuenta vehículos
- `check_line_crossing(track, line)`: Detecta cruces de líneas
- `get_counting_stats()`: Obtiene estadísticas de conteo
- `generate_report(output_path)`: Genera reporte de conteo

**Características:**
- Detección de cruces de líneas virtuales
- Clasificación por tipo de vehículo (carro, camión, bus)
- Determinación de dirección de movimiento
- Análisis temporal del flujo de tráfico
- Generación de reportes CSV y Markdown

### `src/pipeline.py`

#### Pipeline Integrado
Pipeline completo que integra detección, seguimiento y conteo.

**Características:**
- Integración de todas las etapas del sistema
- Procesamiento optimizado de video
- Generación de resultados consolidados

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
   - Revisar resultados en `results/etapa1/`
   - Ver video procesado con detecciones
   - Analizar gráficas de estadísticas
3. **Ejecutar Etapa 2** para seguimiento de objetos
   - Revisar resultados en `results/etapa2/`
   - Comparar métodos Lucas-Kanade y Farneback
   - Analizar trayectorias y métricas de seguimiento
4. **Ejecutar Etapa 3** para conteo de vehículos
   - Revisar resultados en `results/counting/`
   - Analizar conteos por tipo de vehículo
   - Revisar reportes y visualizaciones
5. **Ajustar parámetros** si es necesario:
   - Cambiar modelo YOLO (yolov8n.pt, yolov8s.pt, etc.)
   - Ajustar umbral de confianza
   - Configurar líneas de conteo
   - Probar con diferentes videos
6. **Ejecutar pruebas** para validar funcionalidad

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

1. Redmon, J., Divvala, S., Girshick, R., & Farhadi, A. (2016). *You Only Look Once: Unified, Real-Time Object Detection*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

2. Redmon, J., & Farhadi, A. (2017). *YOLO9000: Better, Faster, Stronger*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

3. Redmon, J., & Farhadi, A. (2018). *YOLOv3: An Incremental Improvement*. arXiv preprint arXiv:1804.02767.

4. Bochkovskiy, A., Wang, C. Y., & Liao, H. Y. M. (2020). *YOLOv4: Optimal Speed and Accuracy of Object Detection*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition.

5. Ultralytics. (2023). *YOLOv8 Documentation*. [https://docs.ultralytics.com](https://docs.ultralytics.com)

6. Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLO*. [GitHub Repository](https://github.com/ultralytics/ultralytics)

7. Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Chapter 5: Feature Detection and Matching.

8. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press. Chapter 9: Convolutional Networks.

9. Lucas, B. D., & Kanade, T. (1981). *An Iterative Image Registration Technique with an Application to Stereo Vision*. Proceedings of the 7th International Joint Conference on Artificial Intelligence.

10. Farnebäck, G. (2003). *Two-Frame Motion Estimation Based on Polynomial Expansion*. Scandinavian Conference on Image Analysis.

11. Bradski, G., & Kaehler, A. (2008). *Learning OpenCV: Computer Vision with the OpenCV Library*. O'Reilly Media. Chapter 10: Tracking and Motion.

12. Szeliski, R. (2022). *Computer Vision: Algorithms and Applications* (2nd ed.). Springer. Chapter 8: Dense Motion Estimation.

13. Bouguet, J. Y. (2000). *Pyramidal Implementation of the Lucas Kanade Feature Tracker*. Intel Corporation, Microprocessor Research Labs.

14. Kalman, R. E. (1960). *A New Approach to Linear Filtering and Prediction Problems*. Journal of Basic Engineering, 82(1), 35-45.

15. Lin, T. Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., ... & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context*. European Conference on Computer Vision.

## 🔗 Enlaces Útiles

- [Documentación de Ultralytics YOLO](https://docs.ultralytics.com/)
- [Documentación de OpenCV](https://docs.opencv.org/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [COCO Dataset](https://cocodataset.org/)

## 👥 Contribuciones

Este trabajo fue desarrollado de manera colaborativa como parte del curso de Visión por Computador. Todos los participantes trabajaron activamente en las diferentes etapas del proyecto, contribuyendo con sus conocimientos, habilidades y esfuerzo para lograr los objetivos establecidos. La distribución de la contribución se realizó de manera equitativa entre los cuatro integrantes del equipo.

### Análisis de Contribución Individual

| Participante | Correo Electrónico | Contribución |
|-------------|-------------------|--------------|
| Carlos Andrés Viera Mosquera | cviera@unal.edu.co | 25% |
| Yenifer Tatiana Guavita Ospino | yguavita@unal.edu.co | 25% |
| Yojan Tamayo Montoya | ytamayom@unal.edu.co | 25% |
| Lina María Montoya Zuluaga | limontoyaz@unal.edu.co | 25% |

### Trabajo Colaborativo

Todos los miembros del equipo participaron activamente en todas las etapas del proyecto: detección de objetos, seguimiento con flujo óptico, y conteo de vehículos. La colaboración incluyó diseño de la arquitectura, implementación de código, pruebas, análisis de resultados, y documentación. El trabajo fue distribuido de manera equitativa, reflejando el esfuerzo conjunto de todo el equipo.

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

**Nota**: Para más detalles sobre los resultados y análisis, consulta los notebooks y los archivos en `results/`. También puedes ver el reporte técnico completo en `index.html` que incluye análisis detallados de las tres etapas del proyecto.

