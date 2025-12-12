"""
Sistema de Detección de Objetos usando YOLO
Trabajo 4 - Visión por Computador
Universidad Nacional de Colombia

Este módulo implementa la Etapa 1: Detección de Objetos
"""

import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class YOLODetector:
    """
    Clase para detección de objetos usando modelos YOLO.
    Soporta YOLOv5 y YOLOv8 a través de ultralytics.
    """
    
    def __init__(self, model_name: str = 'yolov8n.pt', confidence: float = 0.25, device: str = 'cpu'):
        """
        Inicializa el detector YOLO.
        
        Args:
            model_name: Nombre del modelo YOLO ('yolov8n.pt', 'yolov8s.pt', etc.)
            confidence: Umbral de confianza para las detecciones (0-1)
            device: Dispositivo para inferencia ('cpu', 'cuda', '0', etc.)
        """
        try:
            from ultralytics import YOLO
            self.YOLO = YOLO
        except ImportError:
            raise ImportError(
                "ultralytics no está instalado. Instala con: pip install ultralytics"
            )
        
        self.model_name = model_name
        self.confidence = confidence
        self.device = device
        self.model = None
        self.class_names = None
        self.detection_history = []
        
        self._load_model()
    
    def _load_model(self):
        """Carga el modelo YOLO."""
        print(f"Cargando modelo {self.model_name}...")
        self.model = self.YOLO(self.model_name)
        self.model.to(self.device)
        self.class_names = self.model.names
        print(f"Modelo cargado exitosamente. Clases disponibles: {len(self.class_names)}")
    
    def detect_frame(self, frame: np.ndarray, conf: Optional[float] = None) -> Dict:
        """
        Detecta objetos en un fotograma.
        
        Args:
            frame: Imagen en formato numpy array (BGR)
            conf: Umbral de confianza (opcional, usa self.confidence si no se especifica)
        
        Returns:
            Diccionario con resultados de detección
        """
        if conf is None:
            conf = self.confidence
        
        # Realizar detección
        results = self.model(frame, conf=conf, verbose=False)
        
        # Extraer información de las detecciones
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                detection = {
                    'bbox': box.xyxy[0].cpu().numpy().tolist(),  # [x1, y1, x2, y2]
                    'confidence': float(box.conf[0]),
                    'class_id': int(box.cls[0]),
                    'class_name': self.class_names[int(box.cls[0])]
                }
                detections.append(detection)
        
        return {
            'detections': detections,
            'num_detections': len(detections),
            'frame_shape': frame.shape
        }
    
    def detect_video(self, video_path: str, output_path: Optional[str] = None, 
                     save_frames: bool = False, frame_interval: int = 30) -> Dict:
        """
        Procesa un video completo y detecta objetos.
        
        Args:
            video_path: Ruta al video de entrada
            output_path: Ruta para guardar video con detecciones (opcional)
            save_frames: Si guardar fotogramas procesados
            frame_interval: Intervalo de fotogramas para análisis detallado
        
        Returns:
            Diccionario con estadísticas y resultados del procesamiento
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir el video: {video_path}")
        
        # Propiedades del video
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Procesando video: {width}x{height} @ {fps} FPS, {total_frames} frames")
        
        # Writer para video de salida
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Estadísticas
        frame_count = 0
        detection_stats = {
            'total_frames': total_frames,
            'processed_frames': 0,
            'total_detections': 0,
            'detections_per_frame': [],
            'class_counts': {},
            'processing_time': 0
        }
        
        start_time = datetime.now()
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detectar objetos
                results = self.detect_frame(frame)
                detections = results['detections']
                
                # Actualizar estadísticas
                detection_stats['processed_frames'] += 1
                detection_stats['total_detections'] += len(detections)
                detection_stats['detections_per_frame'].append(len(detections))
                
                for det in detections:
                    class_name = det['class_name']
                    detection_stats['class_counts'][class_name] = \
                        detection_stats['class_counts'].get(class_name, 0) + 1
                
                # Dibujar detecciones
                annotated_frame = self._draw_detections(frame, detections)
                
                # Guardar frame anotado
                if writer:
                    writer.write(annotated_frame)
                
                # Guardar fotogramas individuales si se solicita
                if save_frames and frame_count % frame_interval == 0:
                    self.detection_history.append({
                        'frame_number': frame_count,
                        'detections': detections,
                        'timestamp': frame_count / fps
                    })
                
                # Progreso
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progreso: {progress:.1f}% ({frame_count}/{total_frames})", end='\r')
        
        finally:
            cap.release()
            if writer:
                writer.release()
        
        detection_stats['processing_time'] = (datetime.now() - start_time).total_seconds()
        
        print(f"\nProcesamiento completado en {detection_stats['processing_time']:.2f}s")
        print(f"Detecciones totales: {detection_stats['total_detections']}")
        
        return detection_stats
    
    def _draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        """
        Dibuja las detecciones sobre el fotograma.
        
        Args:
            frame: Imagen original
            detections: Lista de detecciones
        
        Returns:
            Imagen con detecciones dibujadas
        """
        annotated = frame.copy()
        
        # Colores por clase (usando hash para consistencia)
        colors = {}
        
        for det in detections:
            x1, y1, x2, y2 = [int(coord) for coord in det['bbox']]
            class_name = det['class_name']
            confidence = det['confidence']
            
            # Color consistente por clase
            if class_name not in colors:
                np.random.seed(hash(class_name) % 2**32)
                colors[class_name] = tuple(map(int, np.random.randint(0, 255, 3)))
            
            color = colors[class_name]
            
            # Dibujar bbox
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Etiqueta
            label = f"{class_name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Fondo para el texto
            cv2.rectangle(annotated, 
                         (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), 
                         color, -1)
            
            # Texto
            cv2.putText(annotated, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return annotated
    
    def detect_image(self, image_path: str, output_path: Optional[str] = None) -> Dict:
        """
        Detecta objetos en una imagen.
        
        Args:
            image_path: Ruta a la imagen
            output_path: Ruta para guardar imagen con detecciones
        
        Returns:
            Diccionario con resultados
        """
        # Leer imagen
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"No se pudo leer la imagen: {image_path}")
        
        # Detectar
        results = self.detect_frame(image)
        
        # Guardar imagen anotada si se solicita
        if output_path:
            annotated = self._draw_detections(image, results['detections'])
            cv2.imwrite(output_path, annotated)
        
        return results
    
    def save_results(self, results: Dict, output_path: str):
        """
        Guarda los resultados en formato JSON.
        
        Args:
            results: Diccionario con resultados
            output_path: Ruta del archivo JSON de salida
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Convertir a formato serializable
        serializable_results = {
            'model': self.model_name,
            'confidence_threshold': self.confidence,
            'timestamp': datetime.now().isoformat(),
            **results
        }
        
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Resultados guardados en: {output_path}")


class DetectionAnalyzer:
    """Clase para análisis y visualización de resultados de detección."""
    
    @staticmethod
    def plot_detection_stats(stats: Dict, save_path: Optional[str] = None):
        """
        Genera gráficas de estadísticas de detección.
        
        Args:
            stats: Diccionario con estadísticas
            save_path: Ruta para guardar las gráficas
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Estadísticas de Detección YOLO', fontsize=16, fontweight='bold')
        
        # 1. Distribución de detecciones por frame
        ax1 = axes[0, 0]
        ax1.hist(stats['detections_per_frame'], bins=30, color='skyblue', edgecolor='black')
        ax1.set_xlabel('Número de Detecciones')
        ax1.set_ylabel('Frecuencia (Frames)')
        ax1.set_title('Distribución de Detecciones por Frame')
        ax1.grid(True, alpha=0.3)
        
        # 2. Detecciones por clase
        ax2 = axes[0, 1]
        class_counts = stats['class_counts']
        if class_counts:
            classes = list(class_counts.keys())
            counts = list(class_counts.values())
            colors_palette = sns.color_palette('husl', len(classes))
            
            ax2.barh(classes, counts, color=colors_palette)
            ax2.set_xlabel('Número de Detecciones')
            ax2.set_title('Detecciones por Clase de Objeto')
            ax2.grid(True, alpha=0.3, axis='x')
        
        # 3. Timeline de detecciones
        ax3 = axes[1, 0]
        frames = list(range(len(stats['detections_per_frame'])))
        ax3.plot(frames, stats['detections_per_frame'], color='green', alpha=0.7)
        ax3.fill_between(frames, stats['detections_per_frame'], alpha=0.3, color='green')
        ax3.set_xlabel('Frame')
        ax3.set_ylabel('Número de Detecciones')
        ax3.set_title('Timeline de Detecciones')
        ax3.grid(True, alpha=0.3)
        
        # 4. Métricas resumen
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        summary_text = f"""
        RESUMEN DE PROCESAMIENTO
        
        Total de Frames: {stats['total_frames']}
        Frames Procesados: {stats['processed_frames']}
        
        Total de Detecciones: {stats['total_detections']}
        Promedio por Frame: {np.mean(stats['detections_per_frame']):.2f}
        Máximo en un Frame: {max(stats['detections_per_frame'])}
        Mínimo en un Frame: {min(stats['detections_per_frame'])}
        
        Tiempo de Procesamiento: {stats['processing_time']:.2f}s
        FPS de Procesamiento: {stats['processed_frames'] / stats['processing_time']:.2f}
        
        Clases Detectadas: {len(stats['class_counts'])}
        """
        
        ax4.text(0.1, 0.5, summary_text, fontsize=12, family='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráficas guardadas en: {save_path}")
        
        return fig
    
    @staticmethod
    def create_detection_report(stats: Dict, output_path: str):
        """
        Crea un reporte detallado en formato Markdown.
        
        Args:
            stats: Diccionario con estadísticas
            output_path: Ruta del archivo de reporte
        """
        report = f"""# Reporte de Detección - Etapa 1

## Información General

- **Fecha y Hora**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Total de Frames**: {stats['total_frames']}
- **Frames Procesados**: {stats['processed_frames']}
- **Tiempo de Procesamiento**: {stats['processing_time']:.2f} segundos
- **Velocidad de Procesamiento**: {stats['processed_frames'] / stats['processing_time']:.2f} FPS

## Estadísticas de Detección

### Resumen
- **Total de Detecciones**: {stats['total_detections']}
- **Promedio por Frame**: {np.mean(stats['detections_per_frame']):.2f}
- **Desviación Estándar**: {np.std(stats['detections_per_frame']):.2f}
- **Máximo en un Frame**: {max(stats['detections_per_frame'])}
- **Mínimo en un Frame**: {min(stats['detections_per_frame'])}

### Distribución por Clase

| Clase | Cantidad | Porcentaje |
|-------|----------|------------|
"""
        
        total_det = stats['total_detections']
        for class_name, count in sorted(stats['class_counts'].items(), 
                                       key=lambda x: x[1], reverse=True):
            percentage = (count / total_det) * 100
            report += f"| {class_name} | {count} | {percentage:.2f}% |\n"
        
        report += """
## Conclusiones

La Etapa 1 de detección de objetos se completó exitosamente utilizando el modelo YOLO.
Las estadísticas muestran la capacidad del modelo para identificar y clasificar objetos
en el video de entrada.

---
*Generado automáticamente por el sistema de detección YOLO*
"""
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"Reporte guardado en: {output_path}")


# Función de utilidad para procesamiento rápido
def quick_detect(video_path: str, output_dir: str = 'results', 
                model: str = 'yolov8n.pt', confidence: float = 0.25):
    """
    Función de conveniencia para procesamiento rápido de video.
    
    Args:
        video_path: Ruta al video
        output_dir: Directorio para resultados
        model: Modelo YOLO a utilizar
        confidence: Umbral de confianza
    
    Returns:
        Diccionario con resultados
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Crear detector
    detector = YOLODetector(model_name=model, confidence=confidence)
    
    # Procesar video
    video_name = Path(video_path).stem
    output_video = output_dir / f"{video_name}_detected.mp4"
    
    stats = detector.detect_video(video_path, str(output_video), save_frames=True)
    
    # Guardar resultados
    detector.save_results(stats, output_dir / f"{video_name}_stats.json")
    
    # Generar visualizaciones
    analyzer = DetectionAnalyzer()
    analyzer.plot_detection_stats(stats, output_dir / f"{video_name}_plots.png")
    analyzer.create_detection_report(stats, output_dir / f"{video_name}_report.md")
    
    return stats


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de Detección YOLO - Trabajo 4")
    print("Para usar este módulo, impórtalo en tu notebook o script.")
    print("\nEjemplo:")
    print("  from detector import YOLODetector, quick_detect")
    print("  stats = quick_detect('mi_video.mp4')")
