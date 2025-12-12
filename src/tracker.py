"""
Sistema de Seguimiento de Objetos con Flujo Óptico
Trabajo 4 - Visión por Computador - Etapa 2
Universidad Nacional de Colombia

Este módulo implementa el seguimiento de objetos usando:
- Flujo Óptico Lucas-Kanade
- Flujo Óptico Denso (Farneback)
- Filtro de Kalman para predicción
- Sistema de asignación de IDs
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import linear_sum_assignment
from filterpy.kalman import KalmanFilter


@dataclass
class TrackedObject:
    """Representa un objeto siendo seguido."""
    
    id: int
    class_name: str
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    center: Tuple[float, float]
    velocity: Tuple[float, float] = (0.0, 0.0)
    trajectory: deque = field(default_factory=lambda: deque(maxlen=30))
    age: int = 0
    hits: int = 0
    time_since_update: int = 0
    kalman_filter: Optional[KalmanFilter] = None
    
    def __post_init__(self):
        """Inicializa el filtro de Kalman."""
        self.trajectory.append(self.center)
        self._init_kalman()
    
    def _init_kalman(self):
        """Inicializa el filtro de Kalman para este objeto."""
        kf = KalmanFilter(dim_x=6, dim_z=2)
        
        # Estado: [x, y, vx, vy, ax, ay]
        kf.x = np.array([self.center[0], self.center[1], 0., 0., 0., 0.])
        
        # Matriz de transición
        dt = 1.0
        kf.F = np.array([
            [1, 0, dt, 0, 0.5*dt**2, 0],
            [0, 1, 0, dt, 0, 0.5*dt**2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ])
        
        # Matriz de medición (observamos posición)
        kf.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0]
        ])
        
        # Covarianzas
        kf.R *= 10  # Ruido de medición
        kf.P *= 1000  # Incertidumbre inicial
        kf.Q *= 0.01  # Ruido del proceso
        
        self.kalman_filter = kf
    
    def predict(self) -> Tuple[float, float]:
        """Predice la siguiente posición usando Kalman."""
        if self.kalman_filter:
            self.kalman_filter.predict()
            return (self.kalman_filter.x[0], self.kalman_filter.x[1])
        return self.center
    
    def update(self, new_center: Tuple[float, float], new_bbox: List[float]):
        """Actualiza el objeto con nueva medición."""
        # Actualizar Kalman
        if self.kalman_filter:
            self.kalman_filter.update(np.array(new_center))
        
        # Calcular velocidad
        old_center = self.center
        self.velocity = (new_center[0] - old_center[0], new_center[1] - old_center[1])
        
        # Actualizar estado
        self.center = new_center
        self.bbox = new_bbox
        self.trajectory.append(new_center)
        self.time_since_update = 0
        self.hits += 1
        self.age += 1


class OpticalFlowTracker:
    """
    Tracker basado en flujo óptico para seguimiento de objetos.
    Soporta Lucas-Kanade y Farneback.
    """
    
    def __init__(self, method: str = 'lucas-kanade', max_age: int = 30,
                 min_hits: int = 3, iou_threshold: float = 0.3):
        """
        Inicializa el tracker.
        
        Args:
            method: 'lucas-kanade' o 'farneback'
            max_age: Frames máximos sin detección antes de eliminar
            min_hits: Detecciones mínimas para confirmar objeto
            iou_threshold: Umbral IoU para asociación
        """
        self.method = method
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        
        self.next_id = 1
        self.tracked_objects: Dict[int, TrackedObject] = {}
        self.prev_gray = None
        
        # Parámetros Lucas-Kanade
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
        )
        
        # Parámetros Farneback
        self.farneback_params = dict(
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.2,
            flags=0
        )
        
        # Estadísticas
        self.stats = {
            'total_tracked': 0,
            'active_tracks': 0,
            'lost_tracks': 0,
            'id_switches': 0
        }
    
    def _bbox_to_center(self, bbox: List[float]) -> Tuple[float, float]:
        """Convierte bbox a centro."""
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) / 2, (y1 + y2) / 2)
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calcula IoU entre dos bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Intersección
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Unión
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _optical_flow_predict(self, frame: np.ndarray, 
                              tracked_obj: TrackedObject) -> Optional[Tuple[float, float]]:
        """
        Predice nueva posición usando flujo óptico.
        
        Args:
            frame: Frame actual (BGR)
            tracked_obj: Objeto a seguir
        
        Returns:
            Nueva posición predicha o None
        """
        if self.prev_gray is None:
            return None
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.method == 'lucas-kanade':
            return self._lucas_kanade_predict(gray, tracked_obj)
        elif self.method == 'farneback':
            return self._farneback_predict(gray, tracked_obj)
        
        return None
    
    def _lucas_kanade_predict(self, gray: np.ndarray, 
                              tracked_obj: TrackedObject) -> Optional[Tuple[float, float]]:
        """Predice usando Lucas-Kanade."""
        # Puntos a seguir (centro del objeto)
        old_points = np.array([[tracked_obj.center]], dtype=np.float32)
        
        # Calcular flujo óptico
        new_points, status, error = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, old_points, None, **self.lk_params
        )
        
        if status[0][0] == 1:
            return (float(new_points[0][0][0]), float(new_points[0][0][1]))
        
        return None
    
    def _farneback_predict(self, gray: np.ndarray,
                          tracked_obj: TrackedObject) -> Optional[Tuple[float, float]]:
        """Predice usando Farneback."""
        # Calcular flujo denso
        flow = cv2.calcOpticalFlowFarneback(
            self.prev_gray, gray, None, **self.farneback_params
        )
        
        # Obtener flujo en el centro del objeto
        cx, cy = int(tracked_obj.center[0]), int(tracked_obj.center[1])
        h, w = gray.shape
        
        if 0 <= cx < w and 0 <= cy < h:
            dx, dy = flow[cy, cx]
            return (tracked_obj.center[0] + dx, tracked_obj.center[1] + dy)
        
        return None
    
    def _associate_detections(self, detections: List[Dict]) -> Tuple[List, List, List]:
        """
        Asocia detecciones con objetos rastreados usando Hungarian algorithm.
        
        Returns:
            (matches, unmatched_detections, unmatched_tracks)
        """
        if len(self.tracked_objects) == 0:
            return [], list(range(len(detections))), []
        
        if len(detections) == 0:
            return [], [], list(self.tracked_objects.keys())
        
        # Matriz de costos (1 - IoU)
        track_ids = list(self.tracked_objects.keys())
        cost_matrix = np.zeros((len(track_ids), len(detections)))
        
        for i, track_id in enumerate(track_ids):
            tracked_bbox = self.tracked_objects[track_id].bbox
            for j, det in enumerate(detections):
                iou = self._calculate_iou(tracked_bbox, det['bbox'])
                cost_matrix[i, j] = 1 - iou
        
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # Filtrar matches con IoU bajo
        matches = []
        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] < (1 - self.iou_threshold):
                matches.append((track_ids[i], j))
        
        # Unmatched
        matched_det_indices = set([j for _, j in matches])
        matched_track_ids = set([i for i, _ in matches])
        
        unmatched_detections = [i for i in range(len(detections)) 
                               if i not in matched_det_indices]
        unmatched_tracks = [tid for tid in track_ids 
                          if tid not in matched_track_ids]
        
        return matches, unmatched_detections, unmatched_tracks
    
    def update(self, frame: np.ndarray, detections: List[Dict]) -> List[TrackedObject]:
        """
        Actualiza el tracker con nuevas detecciones.
        
        Args:
            frame: Frame actual (BGR)
            detections: Lista de detecciones del detector
        
        Returns:
            Lista de objetos rastreados activos
        """
        # Predecir con flujo óptico
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        if self.prev_gray is not None:
            for tracked_obj in self.tracked_objects.values():
                flow_pred = self._optical_flow_predict(frame, tracked_obj)
                if flow_pred:
                    # Combinar predicción Kalman y flujo óptico
                    kalman_pred = tracked_obj.predict()
                    # Promedio ponderado
                    combined = (
                        (kalman_pred[0] + flow_pred[0]) / 2,
                        (kalman_pred[1] + flow_pred[1]) / 2
                    )
                    tracked_obj.center = combined
        
        # Asociar detecciones
        matches, unmatched_dets, unmatched_tracks = self._associate_detections(detections)
        
        # Actualizar matched tracks
        for track_id, det_idx in matches:
            det = detections[det_idx]
            new_center = self._bbox_to_center(det['bbox'])
            self.tracked_objects[track_id].update(new_center, det['bbox'])
            self.tracked_objects[track_id].confidence = det['confidence']
        
        # Crear nuevos tracks para detecciones no matched
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            center = self._bbox_to_center(det['bbox'])
            
            new_obj = TrackedObject(
                id=self.next_id,
                class_name=det['class_name'],
                bbox=det['bbox'],
                confidence=det['confidence'],
                center=center
            )
            
            self.tracked_objects[self.next_id] = new_obj
            self.next_id += 1
            self.stats['total_tracked'] += 1
        
        # Incrementar edad de tracks no matched
        for track_id in unmatched_tracks:
            self.tracked_objects[track_id].time_since_update += 1
            self.tracked_objects[track_id].age += 1
        
        # Eliminar tracks viejos
        to_remove = []
        for track_id, tracked_obj in self.tracked_objects.items():
            if tracked_obj.time_since_update > self.max_age:
                to_remove.append(track_id)
                self.stats['lost_tracks'] += 1
        
        for track_id in to_remove:
            del self.tracked_objects[track_id]
        
        # Actualizar prev_gray
        self.prev_gray = gray.copy()
        
        # Actualizar estadísticas
        self.stats['active_tracks'] = len(self.tracked_objects)
        
        # Retornar solo tracks confirmados
        confirmed_tracks = [
            obj for obj in self.tracked_objects.values()
            if obj.hits >= self.min_hits
        ]
        
        return confirmed_tracks
    
    def reset(self):
        """Reinicia el tracker."""
        self.tracked_objects.clear()
        self.prev_gray = None
        self.next_id = 1
        self.stats = {
            'total_tracked': 0,
            'active_tracks': 0,
            'lost_tracks': 0,
            'id_switches': 0
        }


class TrackingVisualizer:
    """Visualizador para resultados de tracking."""
    
    @staticmethod
    def draw_tracks(frame: np.ndarray, tracked_objects: List[TrackedObject],
                   show_trajectory: bool = True, show_velocity: bool = True) -> np.ndarray:
        """
        Dibuja objetos rastreados en el frame.
        
        Args:
            frame: Frame a anotar
            tracked_objects: Lista de objetos rastreados
            show_trajectory: Mostrar trayectorias
            show_velocity: Mostrar vectores de velocidad
        
        Returns:
            Frame anotado
        """
        annotated = frame.copy()
        
        # Colores por ID
        np.random.seed(42)
        colors = {}
        
        for obj in tracked_objects:
            # Color único por ID
            if obj.id not in colors:
                colors[obj.id] = tuple(map(int, np.random.randint(0, 255, 3)))
            
            color = colors[obj.id]
            
            # Bounding box
            x1, y1, x2, y2 = [int(c) for c in obj.bbox]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Label con ID
            label = f"ID:{obj.id} {obj.class_name}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            
            cv2.rectangle(annotated,
                         (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1),
                         color, -1)
            
            cv2.putText(annotated, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Trayectoria
            if show_trajectory and len(obj.trajectory) > 1:
                points = np.array(obj.trajectory, dtype=np.int32)
                cv2.polylines(annotated, [points], False, color, 2)
            
            # Vector de velocidad
            if show_velocity:
                cx, cy = obj.center
                vx, vy = obj.velocity
                end_point = (int(cx + vx * 3), int(cy + vy * 3))
                cv2.arrowedLine(annotated, (int(cx), int(cy)), end_point,
                              (0, 255, 0), 2, tipLength=0.3)
        
        return annotated
    
    @staticmethod
    def plot_trajectories(tracked_objects: List[TrackedObject], 
                         frame_shape: Tuple[int, int],
                         save_path: Optional[str] = None):
        """Plotea todas las trayectorias."""
        fig, ax = plt.subplots(figsize=(12, 8))
        
        h, w = frame_shape[:2]
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_aspect('equal')
        
        for obj in tracked_objects:
            if len(obj.trajectory) > 1:
                traj = np.array(obj.trajectory)
                ax.plot(traj[:, 0], traj[:, 1], 
                       label=f'ID {obj.id}: {obj.class_name}',
                       linewidth=2, alpha=0.7)
                
                # Marcar inicio y fin
                ax.plot(traj[0, 0], traj[0, 1], 'go', markersize=10)
                ax.plot(traj[-1, 0], traj[-1, 1], 'ro', markersize=10)
        
        ax.legend()
        ax.set_title('Trayectorias de Objetos Rastreados')
        ax.set_xlabel('X (píxeles)')
        ax.set_ylabel('Y (píxeles)')
        ax.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# Función de utilidad para procesamiento completo
def track_video(video_path: str, detector, output_path: str,
               method: str = 'lucas-kanade', 
               save_tracks: bool = True) -> Dict:
    """
    Procesa video completo con detección y tracking.
    
    Args:
        video_path: Ruta al video
        detector: Instancia de YOLODetector
        output_path: Ruta de salida
        method: Método de flujo óptico
        save_tracks: Guardar información de tracks
    
    Returns:
        Diccionario con estadísticas
    """
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"No se pudo abrir: {video_path}")
    
    # Propiedades
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Tracker
    tracker = OpticalFlowTracker(method=method)
    
    # Estadísticas
    stats = {
        'total_frames': total_frames,
        'method': method,
        'unique_ids': set(),
        'tracks_per_frame': [],
        'track_durations': defaultdict(int)
    }
    
    frame_count = 0
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Detectar objetos
            detections_result = detector.detect_frame(frame)
            detections = detections_result['detections']
            
            # Actualizar tracker
            tracked_objects = tracker.update(frame, detections)
            
            # Visualizar
            annotated = TrackingVisualizer.draw_tracks(
                frame, tracked_objects,
                show_trajectory=True,
                show_velocity=True
            )
            
            writer.write(annotated)
            
            # Estadísticas
            stats['tracks_per_frame'].append(len(tracked_objects))
            for obj in tracked_objects:
                stats['unique_ids'].add(obj.id)
                stats['track_durations'][obj.id] += 1
            
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}/{total_frames} - Tracks: {len(tracked_objects)}", end='\r')
    
    finally:
        cap.release()
        writer.release()
    
    stats['tracker_stats'] = tracker.stats
    stats['unique_ids'] = len(stats['unique_ids'])
    
    print(f"\nTracking completado: {stats['unique_ids']} objetos únicos rastreados")
    
    return stats


if __name__ == "__main__":
    print("Módulo de Tracking - Etapa 2")
    print("Para usar: from tracker import OpticalFlowTracker, track_video")
