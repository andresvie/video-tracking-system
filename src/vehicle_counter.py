"""
Aplicación de Conteo de Vehículos
Trabajo 4 - Visión por Computador - Etapa 3
Universidad Nacional de Colombia

Sistema que detecta, rastrea y cuenta vehículos que cruzan líneas virtuales.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, deque
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, field

# Importar módulos anteriores
import sys
sys.path.append(str(Path(__file__).parent))

from detector import YOLODetector
from tracker import OpticalFlowTracker, TrackedObject, TrackingVisualizer


@dataclass
class CountingLine:
    """Representa una línea de conteo virtual."""
    
    name: str
    start: Tuple[int, int]
    end: Tuple[int, int]
    color: Tuple[int, int, int] = (0, 255, 255)  # Amarillo
    thickness: int = 3
    counted_ids: Set[int] = field(default_factory=set)
    counts_by_class: Dict[str, int] = field(default_factory=dict)
    crossing_history: List[Dict] = field(default_factory=list)
    
    def __post_init__(self):
        """Calcula parámetros de la línea."""
        self.x1, self.y1 = self.start
        self.x2, self.y2 = self.end
        
        # Vector director de la línea
        self.dx = self.x2 - self.x1
        self.dy = self.y2 - self.y1
        
        # Vector normal (perpendicular)
        self.nx = -self.dy
        self.ny = self.dx
        
        # Normalizar
        length = np.sqrt(self.nx**2 + self.ny**2)
        if length > 0:
            self.nx /= length
            self.ny /= length
    
    def check_crossing(self, obj: TrackedObject) -> Optional[str]:
        """
        Verifica si un objeto cruzó la línea.
        
        Args:
            obj: Objeto rastreado
        
        Returns:
            'up' si cruza hacia arriba, 'down' hacia abajo, None si no cruza
        """
        if obj.id in self.counted_ids:
            return None
        
        if len(obj.trajectory) < 2:
            return None
        
        # Obtener últimos dos puntos
        p1 = obj.trajectory[-2]
        p2 = obj.trajectory[-1]
        
        # Verificar si el segmento cruza la línea
        if self._segments_intersect(p1, p2):
            # Determinar dirección usando producto punto con normal
            direction_vec = (p2[0] - p1[0], p2[1] - p1[1])
            dot_product = direction_vec[0] * self.nx + direction_vec[1] * self.ny
            
            direction = 'up' if dot_product > 0 else 'down'
            
            # Marcar como contado
            self.counted_ids.add(obj.id)
            
            # Actualizar contadores
            class_name = obj.class_name
            if class_name not in self.counts_by_class:
                self.counts_by_class[class_name] = 0
            self.counts_by_class[class_name] += 1
            
            # Registrar en historial
            self.crossing_history.append({
                'id': obj.id,
                'class': class_name,
                'direction': direction,
                'timestamp': datetime.now().isoformat(),
                'position': p2
            })
            
            return direction
        
        return None
    
    def _segments_intersect(self, p1: Tuple[float, float], 
                           p2: Tuple[float, float]) -> bool:
        """Verifica si el segmento p1-p2 intersecta la línea de conteo."""
        # Algoritmo de intersección de segmentos
        x1, y1 = self.start
        x2, y2 = self.end
        x3, y3 = p1
        x4, y4 = p2
        
        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        
        if abs(denom) < 1e-10:
            return False
        
        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom
        
        return 0 <= t <= 1 and 0 <= u <= 1
    
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Dibuja la línea de conteo en el frame."""
        # Línea principal
        cv2.line(frame, self.start, self.end, self.color, self.thickness)
        
        # Círculos en los extremos
        cv2.circle(frame, self.start, 8, self.color, -1)
        cv2.circle(frame, self.end, 8, self.color, -1)
        
        # Etiqueta
        mid_x = (self.x1 + self.x2) // 2
        mid_y = (self.y1 + self.y2) // 2
        
        total = sum(self.counts_by_class.values())
        label = f"{self.name}: {total}"
        
        # Fondo para el texto
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
        cv2.rectangle(frame,
                     (mid_x - 5, mid_y - label_size[1] - 10),
                     (mid_x + label_size[0] + 5, mid_y),
                     (0, 0, 0), -1)
        
        cv2.putText(frame, label, (mid_x, mid_y - 5),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.color, 2)
        
        return frame
    
    def get_total_count(self) -> int:
        """Retorna el conteo total."""
        return sum(self.counts_by_class.values())


class VehicleCounter:
    """
    Sistema de conteo de vehículos con múltiples líneas de conteo.
    """
    
    def __init__(self,
                 model_name: str = 'yolov8n.pt',
                 confidence: float = 0.3,
                 tracking_method: str = 'lucas-kanade',
                 device: str = 'cpu',
                 vehicle_classes: Optional[List[str]] = None):
        """
        Inicializa el contador de vehículos.
        
        Args:
            model_name: Modelo YOLO
            confidence: Umbral de confianza
            tracking_method: Método de flujo óptico
            device: Dispositivo (cpu/cuda)
            vehicle_classes: Lista de clases a contar (None = todas)
        """
        print("🚗 Inicializando Sistema de Conteo de Vehículos...")
        
        # Detector
        self.detector = YOLODetector(
            model_name=model_name,
            confidence=confidence,
            device=device
        )
        
        # Tracker
        self.tracker = OpticalFlowTracker(
            method=tracking_method,
            max_age=30,
            min_hits=3,
            iou_threshold=0.3
        )
        
        # Clases de vehículos (COCO dataset)
        self.vehicle_classes = vehicle_classes or [
            'car', 'motorcycle', 'bus', 'truck', 
            'bicycle', 'train', 'boat'
        ]
        
        # Líneas de conteo
        self.counting_lines: List[CountingLine] = []
        
        print("✅ Sistema listo!")
    
    def add_counting_line(self, name: str, start: Tuple[int, int], 
                         end: Tuple[int, int], color: Tuple[int, int, int] = (0, 255, 255)):
        """Agrega una línea de conteo."""
        line = CountingLine(name=name, start=start, end=end, color=color)
        self.counting_lines.append(line)
        print(f"✅ Línea '{name}' agregada: {start} -> {end}")
    
    def _is_vehicle(self, obj: TrackedObject) -> bool:
        """Verifica si el objeto es un vehículo."""
        return obj.class_name in self.vehicle_classes
    
    def process_video(self,
                     video_path: str,
                     output_dir: str,
                     video_name: Optional[str] = None) -> Dict:
        """
        Procesa un video y cuenta vehículos.
        
        Args:
            video_path: Ruta al video
            output_dir: Directorio de salida
            video_name: Nombre personalizado
        
        Returns:
            Diccionario con estadísticas
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if video_name is None:
            video_name = video_path.stem
        
        print(f"\n{'='*70}")
        print(f"CONTEO DE VEHÍCULOS: {video_path.name}")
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
        
        print(f"📹 Video: {width}x{height} @ {fps} FPS, {total_frames} frames\n")
        
        # Writer
        output_video_path = output_dir / f"{video_name}_counted.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        # Estadísticas
        stats = {
            'video_info': {
                'path': str(video_path),
                'fps': fps,
                'width': width,
                'height': height,
                'total_frames': total_frames,
                'duration': total_frames / fps
            },
            'counting_lines': {},
            'vehicle_counts': {},
            'timeline': {
                'frames': [],
                'total_counts': []
            },
            'performance': {
                'start_time': datetime.now().isoformat()
            }
        }
        
        # Inicializar estadísticas de líneas
        for line in self.counting_lines:
            stats['counting_lines'][line.name] = {
                'position': {'start': line.start, 'end': line.end},
                'total': 0,
                'by_class': {},
                'by_direction': {'up': 0, 'down': 0}
            }
        
        frame_count = 0
        start_time = datetime.now()
        
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Detectar objetos
                detection_results = self.detector.detect_frame(frame)
                detections = detection_results['detections']
                
                # Filtrar solo vehículos
                vehicle_detections = [
                    det for det in detections 
                    if det['class_name'] in self.vehicle_classes
                ]
                
                # Rastrear vehículos
                tracked_vehicles = self.tracker.update(frame, vehicle_detections)
                
                # Verificar cruces en cada línea
                for line in self.counting_lines:
                    for vehicle in tracked_vehicles:
                        direction = line.check_crossing(vehicle)
                        if direction:
                            print(f"🚗 {vehicle.class_name} (ID:{vehicle.id}) cruzó '{line.name}' ({direction})")
                            
                            # Actualizar estadísticas
                            stats['counting_lines'][line.name]['total'] += 1
                            stats['counting_lines'][line.name]['by_direction'][direction] += 1
                            
                            class_name = vehicle.class_name
                            if class_name not in stats['counting_lines'][line.name]['by_class']:
                                stats['counting_lines'][line.name]['by_class'][class_name] = 0
                            stats['counting_lines'][line.name]['by_class'][class_name] += 1
                
                # Visualizar
                annotated = TrackingVisualizer.draw_tracks(
                    frame, tracked_vehicles,
                    show_trajectory=True,
                    show_velocity=False
                )
                
                # Dibujar líneas de conteo
                for line in self.counting_lines:
                    annotated = line.draw(annotated)
                
                # Información en pantalla
                self._draw_info_panel(annotated, frame_count, total_frames, 
                                     tracked_vehicles, self.counting_lines)
                
                writer.write(annotated)
                
                # Timeline
                total_count = sum(line.get_total_count() for line in self.counting_lines)
                stats['timeline']['frames'].append(frame_count)
                stats['timeline']['total_counts'].append(total_count)
                
                # Progreso
                if frame_count % 30 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"Progreso: {progress:.1f}% | Frame: {frame_count}/{total_frames} | "
                          f"Total contado: {total_count}", end='\r')
        
        finally:
            cap.release()
            writer.release()
        
        # Finalizar estadísticas
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        stats['performance']['end_time'] = end_time.isoformat()
        stats['performance']['processing_time'] = processing_time
        stats['performance']['fps_processing'] = frame_count / processing_time
        
        # Totales por clase
        for line in self.counting_lines:
            for class_name, count in line.counts_by_class.items():
                if class_name not in stats['vehicle_counts']:
                    stats['vehicle_counts'][class_name] = 0
                stats['vehicle_counts'][class_name] += count
        
        print(f"\n\n✅ Conteo completado!")
        print(f"   Tiempo: {processing_time:.2f}s")
        print(f"   Video guardado: {output_video_path}")
        
        # Guardar resultados
        self._save_results(stats, output_dir, video_name)
        
        # Generar visualizaciones
        self._generate_visualizations(stats, output_dir, video_name)
        
        return stats
    
    def _draw_info_panel(self, frame: np.ndarray, frame_num: int, 
                        total_frames: int, vehicles: List[TrackedObject],
                        lines: List[CountingLine]):
        """Dibuja panel de información en el frame."""
        # Fondo semi-transparente
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (400, 150), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Información
        info_lines = [
            f"Frame: {frame_num}/{total_frames}",
            f"Vehiculos rastreados: {len(vehicles)}",
            ""
        ]
        
        for line in lines:
            total = line.get_total_count()
            info_lines.append(f"{line.name}: {total}")
        
        y_offset = 35
        for text in info_lines:
            cv2.putText(frame, text, (20, y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            y_offset += 30
    
    def _save_results(self, stats: Dict, output_dir: Path, video_name: str):
        """Guarda resultados en JSON."""
        # Convertir sets a listas para serialización
        serializable_stats = stats.copy()
        
        json_path = output_dir / f"{video_name}_counting_stats.json"
        with open(json_path, 'w') as f:
            json.dump(serializable_stats, f, indent=2)
        
        print(f"   Estadísticas: {json_path}")
    
    def _generate_visualizations(self, stats: Dict, output_dir: Path, video_name: str):
        """Genera visualizaciones."""
        # Gráficas
        fig = self._plot_statistics(stats)
        plot_path = output_dir / f"{video_name}_counting_plots.png"
        fig.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"   Gráficas: {plot_path}")
        
        # Reporte
        report_path = output_dir / f"{video_name}_counting_report.md"
        self._create_report(stats, report_path)
        print(f"   Reporte: {report_path}")
    
    def _plot_statistics(self, stats: Dict) -> plt.Figure:
        """Genera gráficas de conteo."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Estadísticas de Conteo de Vehículos', 
                    fontsize=16, fontweight='bold')
        
        # 1. Timeline de conteo
        ax1 = axes[0, 0]
        frames = stats['timeline']['frames']
        counts = stats['timeline']['total_counts']
        ax1.plot(frames, counts, color='blue', linewidth=2)
        ax1.fill_between(frames, counts, alpha=0.3)
        ax1.set_xlabel('Frame')
        ax1.set_ylabel('Vehículos Contados (acumulado)')
        ax1.set_title('Timeline de Conteo')
        ax1.grid(True, alpha=0.3)
        
        # 2. Conteo por línea
        ax2 = axes[0, 1]
        line_names = list(stats['counting_lines'].keys())
        line_counts = [stats['counting_lines'][name]['total'] 
                      for name in line_names]
        colors = sns.color_palette('husl', len(line_names))
        ax2.bar(line_names, line_counts, color=colors)
        ax2.set_ylabel('Vehículos')
        ax2.set_title('Conteo por Línea')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # 3. Distribución por tipo de vehículo
        ax3 = axes[1, 0]
        if stats['vehicle_counts']:
            vehicle_types = list(stats['vehicle_counts'].keys())
            vehicle_counts = list(stats['vehicle_counts'].values())
            colors = sns.color_palette('Set2', len(vehicle_types))
            ax3.pie(vehicle_counts, labels=vehicle_types, autopct='%1.1f%%',
                   colors=colors, startangle=90)
            ax3.set_title('Distribución por Tipo de Vehículo')
        
        # 4. Resumen
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        total_vehicles = sum(stats['vehicle_counts'].values())
        
        summary = f"""
RESUMEN DE CONTEO

Video:
  • Duración: {stats['video_info']['duration']:.1f}s
  • Frames: {stats['video_info']['total_frames']}
  • FPS: {stats['video_info']['fps']}

Conteo Total: {total_vehicles} vehículos

Por Línea:
"""
        for name, data in stats['counting_lines'].items():
            summary += f"  • {name}: {data['total']}\n"
        
        summary += f"\nPor Tipo:\n"
        for vtype, count in stats['vehicle_counts'].items():
            summary += f"  • {vtype}: {count}\n"
        
        summary += f"""
Rendimiento:
  • Tiempo: {stats['performance']['processing_time']:.1f}s
  • FPS proc.: {stats['performance']['fps_processing']:.1f}
        """
        
        ax4.text(0.1, 0.5, summary, fontsize=10, family='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        return fig
    
    def _create_report(self, stats: Dict, output_path: Path):
        """Crea reporte en Markdown."""
        report = f"""# Reporte de Conteo de Vehículos

**Fecha:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

---

## 1. Información del Video

| Propiedad | Valor |
|-----------|-------|
| Archivo | {Path(stats['video_info']['path']).name} |
| Resolución | {stats['video_info']['width']}x{stats['video_info']['height']} |
| FPS | {stats['video_info']['fps']} |
| Duración | {stats['video_info']['duration']:.2f}s |
| Total Frames | {stats['video_info']['total_frames']} |

## 2. Conteo Total

**Vehículos contados:** {sum(stats['vehicle_counts'].values())}

### Por Tipo de Vehículo

| Tipo | Cantidad | Porcentaje |
|------|----------|------------|
"""
        total = sum(stats['vehicle_counts'].values())
        for vtype, count in sorted(stats['vehicle_counts'].items(), 
                                   key=lambda x: x[1], reverse=True):
            pct = (count / total * 100) if total > 0 else 0
            report += f"| {vtype} | {count} | {pct:.1f}% |\n"
        
        report += """
## 3. Conteo por Línea

"""
        for name, data in stats['counting_lines'].items():
            report += f"""### {name}

**Total:** {data['total']} vehículos

**Por dirección:**
- Arriba: {data['by_direction']['up']}
- Abajo: {data['by_direction']['down']}

**Por tipo:**
"""
            for vtype, count in data['by_class'].items():
                report += f"- {vtype}: {count}\n"
            report += "\n"
        
        report += f"""
## 4. Rendimiento

| Métrica | Valor |
|---------|-------|
| Tiempo de procesamiento | {stats['performance']['processing_time']:.2f}s |
| FPS de procesamiento | {stats['performance']['fps_processing']:.2f} |
| Velocidad | {stats['performance']['fps_processing']/stats['video_info']['fps']:.2f}x |

## 5. Conclusiones

Se contaron exitosamente {sum(stats['vehicle_counts'].values())} vehículos cruzando las líneas de conteo configuradas.

El tipo de vehículo más común fue **{max(stats['vehicle_counts'].items(), key=lambda x: x[1])[0]}** con {max(stats['vehicle_counts'].values())} detecciones.

---

*Generado automáticamente por el Sistema de Conteo de Vehículos*
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)


# Función de conveniencia
def count_vehicles_simple(video_path: str,
                         lines: List[Tuple[str, Tuple[int, int], Tuple[int, int]]],
                         output_dir: str = 'results/counting',
                         model: str = 'yolov8n.pt') -> Dict:
    """
    Función simplificada para conteo de vehículos.
    
    Args:
        video_path: Ruta al video
        lines: Lista de líneas [(nombre, inicio, fin), ...]
        output_dir: Directorio de salida
        model: Modelo YOLO
    
    Returns:
        Estadísticas del conteo
    """
    counter = VehicleCounter(model_name=model)
    
    # Agregar líneas
    for name, start, end in lines:
        counter.add_counting_line(name, start, end)
    
    # Procesar
    return counter.process_video(video_path, output_dir)


if __name__ == "__main__":
    print("Módulo de Conteo de Vehículos - Etapa 3")
    print("Uso: from vehicle_counter import VehicleCounter, count_vehicles_simple")
