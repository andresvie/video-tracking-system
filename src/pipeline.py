"""
Pipeline Integrado de Detección y Seguimiento
Trabajo 4 - Visión por Computador
Universidad Nacional de Colombia

Integra YOLO (Etapa 1) con Flujo Óptico (Etapa 2)
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Importar módulos de etapas anteriores
import sys
sys.path.append(str(Path(__file__).parent))

from detector import YOLODetector, DetectionAnalyzer
from tracker import OpticalFlowTracker, TrackingVisualizer, TrackedObject


class IntegratedPipeline:
    """
    Pipeline integrado que combina detección YOLO y seguimiento con flujo óptico.
    """
    
    def __init__(self, 
                 model_name: str = 'yolov8n.pt',
                 confidence: float = 0.25,
                 tracking_method: str = 'lucas-kanade',
                 device: str = 'cpu'):
        """
        Inicializa el pipeline completo.
        
        Args:
            model_name: Modelo YOLO a usar
            confidence: Umbral de confianza para detecciones
            tracking_method: 'lucas-kanade' o 'farneback'
            device: 'cpu' o 'cuda'
        """
        print("🚀 Inicializando Pipeline Integrado...")
        
        # Detector (Etapa 1)
        print("📦 Cargando detector YOLO...")
        self.detector = YOLODetector(
            model_name=model_name,
            confidence=confidence,
            device=device
        )
        
        # Tracker (Etapa 2)
        print(f"🎯 Inicializando tracker ({tracking_method})...")
        self.tracker = OpticalFlowTracker(
            method=tracking_method,
            max_age=30,
            min_hits=3,
            iou_threshold=0.3
        )
        
        self.tracking_method = tracking_method
        
        print("✅ Pipeline listo!")
    
    def process_video(self,
                     video_path: str,
                     output_dir: str,
                     video_name: Optional[str] = None,
                     visualize_flow: bool = False) -> Dict:
        """
        Procesa un video completo con detección y seguimiento.
        
        Args:
            video_path: Ruta al video de entrada
            output_dir: Directorio para guardar resultados
            video_name: Nombre personalizado para outputs
            visualize_flow: Mostrar visualización de flujo óptico
        
        Returns:
            Diccionario con estadísticas completas
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if video_name is None:
            video_name = video_path.stem
        
        print(f"\n{'='*70}")
        print(f"PROCESANDO: {video_path.name}")
        print(f"{'='*70}\n")
        
        # Abrir video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"No se pudo abrir: {video_path}")
        
        # Propiedades
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"📹 Propiedades del video:")
        print(f"   Resolución: {width}x{height}")
        print(f"   FPS: {fps}")
        print(f"   Total frames: {total_frames}")
        print(f"   Duración: {total_frames/fps:.2f}s\n")
        
        # Writers
        output_video_path = output_dir / f"{video_name}_tracked.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        # Estadísticas
        stats = {
            'video_info': {
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames,
                'duration': total_frames / fps
            },
            'detection_stats': {
                'total_detections': 0,
                'detections_per_frame': [],
                'class_counts': {}
            },
            'tracking_stats': {
                'unique_ids': set(),
                'tracks_per_frame': [],
                'track_durations': {},
                'method': self.tracking_method
            },
            'performance': {
                'start_time': datetime.now().isoformat(),
                'fps_processing': 0
            }
        }
        
        # All tracked objects (para análisis final)
        all_tracked_objects = {}
        
        frame_count = 0
        start_time = datetime.now()
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # ETAPA 1: Detectar objetos con YOLO
                detection_results = self.detector.detect_frame(frame)
                detections = detection_results['detections']
                
                # Actualizar estadísticas de detección
                stats['detection_stats']['total_detections'] += len(detections)
                stats['detection_stats']['detections_per_frame'].append(len(detections))
                
                for det in detections:
                    class_name = det['class_name']
                    stats['detection_stats']['class_counts'][class_name] = \
                        stats['detection_stats']['class_counts'].get(class_name, 0) + 1
                
                # ETAPA 2: Seguir objetos con flujo óptico
                tracked_objects = self.tracker.update(frame, detections)
                
                # Actualizar estadísticas de tracking
                stats['tracking_stats']['tracks_per_frame'].append(len(tracked_objects))
                
                for obj in tracked_objects:
                    stats['tracking_stats']['unique_ids'].add(obj.id)
                    
                    if obj.id not in stats['tracking_stats']['track_durations']:
                        stats['tracking_stats']['track_durations'][obj.id] = 0
                    stats['tracking_stats']['track_durations'][obj.id] += 1
                    
                    # Guardar objeto para análisis
                    if obj.id not in all_tracked_objects:
                        all_tracked_objects[obj.id] = obj
                    else:
                        # Actualizar trayectoria completa
                        all_tracked_objects[obj.id] = obj
                
                # Visualizar
                annotated = TrackingVisualizer.draw_tracks(
                    frame,
                    tracked_objects,
                    show_trajectory=True,
                    show_velocity=True
                )
                
                # Agregar información en pantalla
                info_text = [
                    f"Frame: {frame_count}/{total_frames}",
                    f"Detecciones: {len(detections)}",
                    f"Tracks activos: {len(tracked_objects)}",
                    f"IDs unicos: {len(stats['tracking_stats']['unique_ids'])}"
                ]
                
                y_offset = 30
                for text in info_text:
                    cv2.putText(annotated, text, (10, y_offset),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    y_offset += 30
                
                writer.write(annotated)
                
                # Progreso
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    elapsed = (datetime.now() - start_time).total_seconds()
                    fps_proc = frame_count / elapsed if elapsed > 0 else 0
                    
                    print(f"Progreso: {progress:.1f}% | "
                          f"Frame: {frame_count}/{total_frames} | "
                          f"FPS: {fps_proc:.1f} | "
                          f"Tracks: {len(tracked_objects)}", end='\r')
        
        finally:
            cap.release()
            writer.release()
        
        # Finalizar estadísticas
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        stats['performance']['end_time'] = end_time.isoformat()
        stats['performance']['processing_time'] = processing_time
        stats['performance']['fps_processing'] = frame_count / processing_time
        
        stats['tracking_stats']['unique_ids'] = len(stats['tracking_stats']['unique_ids'])
        
        # Estadísticas del tracker
        stats['tracking_stats']['tracker_internal'] = self.tracker.stats
        
        print(f"\n\n✅ Procesamiento completado!")
        print(f"   Tiempo: {processing_time:.2f}s")
        print(f"   FPS procesamiento: {stats['performance']['fps_processing']:.2f}")
        print(f"   Video guardado: {output_video_path}")
        
        # Guardar resultados
        self._save_results(stats, all_tracked_objects, output_dir, video_name)
        
        # Generar visualizaciones
        self._generate_visualizations(stats, all_tracked_objects, output_dir, video_name, (height, width))
        
        return stats
    
    def _save_results(self, stats: Dict, tracked_objects: Dict,
                     output_dir: Path, video_name: str):
        """Guarda resultados en JSON."""
        # Preparar datos serializables
        serializable_stats = stats.copy()
        serializable_stats['tracking_stats']['unique_ids'] = int(stats['tracking_stats']['unique_ids'])
        
        # Guardar estadísticas
        stats_path = output_dir / f"{video_name}_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(serializable_stats, f, indent=2)
        
        print(f"   Estadísticas: {stats_path}")
    
    def _generate_visualizations(self, stats: Dict, tracked_objects: Dict,
                                output_dir: Path, video_name: str, frame_shape: Tuple):
        """Genera visualizaciones y reportes."""
        
        # 1. Gráficas de estadísticas
        fig = self._plot_statistics(stats)
        stats_plot_path = output_dir / f"{video_name}_statistics.png"
        fig.savefig(stats_plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"   Gráficas: {stats_plot_path}")
        
        # 2. Trayectorias
        if tracked_objects:
            fig = TrackingVisualizer.plot_trajectories(
                list(tracked_objects.values()),
                frame_shape,
                save_path=output_dir / f"{video_name}_trajectories.png"
            )
            plt.close(fig)
            print(f"   Trayectorias: {output_dir / f'{video_name}_trajectories.png'}")
        
        # 3. Reporte en Markdown
        report_path = output_dir / f"{video_name}_report.md"
        self._create_report(stats, tracked_objects, report_path)
        print(f"   Reporte: {report_path}")
    
    def _plot_statistics(self, stats: Dict) -> plt.Figure:
        """Genera gráficas de estadísticas."""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Estadísticas del Pipeline Integrado', fontsize=16, fontweight='bold')
        
        # 1. Detecciones por frame
        ax1 = axes[0, 0]
        det_per_frame = stats['detection_stats']['detections_per_frame']
        ax1.plot(det_per_frame, color='blue', alpha=0.7, linewidth=1)
        ax1.fill_between(range(len(det_per_frame)), det_per_frame, alpha=0.3)
        ax1.set_xlabel('Frame')
        ax1.set_ylabel('Detecciones')
        ax1.set_title('Detecciones YOLO por Frame')
        ax1.grid(True, alpha=0.3)
        
        # 2. Tracks por frame
        ax2 = axes[0, 1]
        tracks_per_frame = stats['tracking_stats']['tracks_per_frame']
        ax2.plot(tracks_per_frame, color='green', alpha=0.7, linewidth=1)
        ax2.fill_between(range(len(tracks_per_frame)), tracks_per_frame, alpha=0.3, color='green')
        ax2.set_xlabel('Frame')
        ax2.set_ylabel('Tracks Activos')
        ax2.set_title('Seguimiento por Frame')
        ax2.grid(True, alpha=0.3)
        
        # 3. Distribución de clases
        ax3 = axes[0, 2]
        class_counts = stats['detection_stats']['class_counts']
        if class_counts:
            classes = list(class_counts.keys())
            counts = list(class_counts.values())
            colors = sns.color_palette('husl', len(classes))
            ax3.barh(classes, counts, color=colors)
            ax3.set_xlabel('Cantidad')
            ax3.set_title('Detecciones por Clase')
            ax3.grid(True, alpha=0.3, axis='x')
        
        # 4. Duración de tracks
        ax4 = axes[1, 0]
        durations = list(stats['tracking_stats']['track_durations'].values())
        if durations:
            ax4.hist(durations, bins=30, color='purple', alpha=0.7, edgecolor='black')
            ax4.set_xlabel('Duración (frames)')
            ax4.set_ylabel('Frecuencia')
            ax4.set_title('Distribución de Duración de Tracks')
            ax4.grid(True, alpha=0.3)
        
        # 5. Comparación detecciones vs tracks
        ax5 = axes[1, 1]
        ax5.plot(det_per_frame, label='Detecciones', alpha=0.7)
        ax5.plot(tracks_per_frame, label='Tracks', alpha=0.7)
        ax5.set_xlabel('Frame')
        ax5.set_ylabel('Cantidad')
        ax5.set_title('Detecciones vs Tracks')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Resumen
        ax6 = axes[1, 2]
        ax6.axis('off')
        
        summary = f"""
RESUMEN EJECUTIVO

Video:
  • Frames: {stats['video_info']['total_frames']}
  • Duración: {stats['video_info']['duration']:.1f}s
  • FPS: {stats['video_info']['fps']}

Detección (YOLO):
  • Total: {stats['detection_stats']['total_detections']}
  • Promedio/frame: {np.mean(det_per_frame):.1f}
  • Clases: {len(class_counts)}

Seguimiento (Flujo Óptico):
  • Método: {stats['tracking_stats']['method']}
  • IDs únicos: {stats['tracking_stats']['unique_ids']}
  • Duración media: {np.mean(durations) if durations else 0:.1f} frames
  • Tracks activos: {np.mean(tracks_per_frame):.1f}

Rendimiento:
  • Tiempo: {stats['performance']['processing_time']:.1f}s
  • FPS proc.: {stats['performance']['fps_processing']:.1f}
        """
        
        ax6.text(0.1, 0.5, summary, fontsize=10, family='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        return fig
    
    def _create_report(self, stats: Dict, tracked_objects: Dict, output_path: Path):
        """Crea reporte en Markdown."""
        
        durations = list(stats['tracking_stats']['track_durations'].values())
        det_per_frame = stats['detection_stats']['detections_per_frame']
        tracks_per_frame = stats['tracking_stats']['tracks_per_frame']
        
        report = f"""# Reporte Pipeline Integrado
## Detección y Seguimiento de Objetos

**Fecha:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
**Método de Tracking:** {stats['tracking_stats']['method']}

---

## 1. Información del Video

| Propiedad | Valor |
|-----------|-------|
| Resolución | {stats['video_info']['width']}x{stats['video_info']['height']} |
| FPS | {stats['video_info']['fps']} |
| Total Frames | {stats['video_info']['total_frames']} |
| Duración | {stats['video_info']['duration']:.2f}s |

## 2. Estadísticas de Detección (Etapa 1 - YOLO)

### Resumen
- **Total de detecciones:** {stats['detection_stats']['total_detections']}
- **Promedio por frame:** {np.mean(det_per_frame):.2f}
- **Desviación estándar:** {np.std(det_per_frame):.2f}
- **Máximo en un frame:** {max(det_per_frame) if det_per_frame else 0}
- **Mínimo en un frame:** {min(det_per_frame) if det_per_frame else 0}

### Distribución por Clase

| Clase | Cantidad | Porcentaje |
|-------|----------|------------|
"""
        
        class_counts = stats['detection_stats']['class_counts']
        total_det = stats['detection_stats']['total_detections']
        
        for class_name, count in sorted(class_counts.items(), key=lambda x: x[1], reverse=True):
            percentage = (count / total_det) * 100 if total_det > 0 else 0
            report += f"| {class_name} | {count} | {percentage:.2f}% |\n"
        
        report += f"""
## 3. Estadísticas de Seguimiento (Etapa 2 - Flujo Óptico)

### Resumen
- **Método utilizado:** {stats['tracking_stats']['method']}
- **Objetos únicos rastreados:** {stats['tracking_stats']['unique_ids']}
- **Tracks activos promedio:** {np.mean(tracks_per_frame):.2f}
- **Duración media de tracks:** {np.mean(durations) if durations else 0:.2f} frames
- **Duración máxima:** {max(durations) if durations else 0} frames
- **Duración mínima:** {min(durations) if durations else 0} frames

### Estadísticas Internas del Tracker
- **Total rastreados:** {stats['tracking_stats']['tracker_internal']['total_tracked']}
- **Tracks perdidos:** {stats['tracking_stats']['tracker_internal']['lost_tracks']}
- **Cambios de ID:** {stats['tracking_stats']['tracker_internal']['id_switches']}

## 4. Rendimiento del Sistema

| Métrica | Valor |
|---------|-------|
| Tiempo de procesamiento | {stats['performance']['processing_time']:.2f}s |
| FPS de procesamiento | {stats['performance']['fps_processing']:.2f} |
| Relación FPS (proc/video) | {stats['performance']['fps_processing']/stats['video_info']['fps']:.2f}x |

## 5. Análisis Comparativo

### Detecciones vs Seguimiento

- **Tasa de confirmación:** {(np.mean(tracks_per_frame) / np.mean(det_per_frame) * 100) if np.mean(det_per_frame) > 0 else 0:.1f}%
- **Detecciones totales:** {stats['detection_stats']['total_detections']}
- **Tracks confirmados:** {stats['tracking_stats']['unique_ids']}

## 6. Conclusiones

### Fortalezas
1. El sistema detectó exitosamente objetos en {stats['video_info']['total_frames']} frames
2. Se rastrearon {stats['tracking_stats']['unique_ids']} objetos únicos con IDs consistentes
3. El método {stats['tracking_stats']['method']} proporcionó seguimiento estable

### Observaciones
- Duración media de seguimiento: {np.mean(durations) if durations else 0:.1f} frames
- Tasa de procesamiento: {stats['performance']['fps_processing']:.1f} FPS

---

*Generado automáticamente por el Pipeline Integrado de Detección y Seguimiento*
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)


# Función de conveniencia
def process_video_complete(video_path: str,
                          output_dir: str = 'results/pipeline',
                          model: str = 'yolov8n.pt',
                          tracking_method: str = 'lucas-kanade',
                          confidence: float = 0.25) -> Dict:
    """
    Función de conveniencia para procesar un video completo.
    
    Args:
        video_path: Ruta al video
        output_dir: Directorio de salida
        model: Modelo YOLO
        tracking_method: 'lucas-kanade' o 'farneback'
        confidence: Umbral de confianza
    
    Returns:
        Estadísticas del procesamiento
    """
    pipeline = IntegratedPipeline(
        model_name=model,
        confidence=confidence,
        tracking_method=tracking_method
    )
    
    return pipeline.process_video(video_path, output_dir)


if __name__ == "__main__":
    print("Pipeline Integrado - Detección + Seguimiento")
    print("Uso: from pipeline import IntegratedPipeline, process_video_complete")
