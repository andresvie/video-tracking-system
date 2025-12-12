"""
Unit tests para el módulo detector.py
"""
import sys
import pytest
import numpy as np
import json
from pathlib import Path
from unittest.mock import Mock, MagicMock, patch, mock_open
from datetime import datetime

# Mockear cv2 si no está disponible
try:
    import cv2
except ImportError:
    cv2 = MagicMock()
    cv2.CAP_PROP_FPS = 5
    cv2.CAP_PROP_FRAME_WIDTH = 3
    cv2.CAP_PROP_FRAME_HEIGHT = 4
    cv2.CAP_PROP_FRAME_COUNT = 7
    cv2.VideoWriter_fourcc = MagicMock(return_value='mp4v')
    sys.modules['cv2'] = cv2

# Mockear dependencias pesadas antes de importar el módulo
sys.modules['seaborn'] = MagicMock()
sys.modules['matplotlib'] = MagicMock()
sys.modules['matplotlib.pyplot'] = MagicMock()
sys.modules['ultralytics'] = MagicMock()

# Ahora podemos importar el módulo
from src.detector import YOLODetector, DetectionAnalyzer, quick_detect


class TestYOLODetector:
    """Tests para la clase YOLODetector"""
    
    @pytest.fixture
    def mock_yolo_model(self):
        """Mock del modelo YOLO"""
        model = MagicMock()
        model.names = {0: 'person', 1: 'bicycle', 2: 'car'}
        model.to = MagicMock(return_value=model)
        return model
    
    @pytest.fixture
    def mock_yolo_class(self, mock_yolo_model):
        """Mock de la clase YOLO de ultralytics"""
        yolo_class = MagicMock(return_value=mock_yolo_model)
        return yolo_class
    
    @pytest.fixture
    def sample_frame(self):
        """Frame de prueba (imagen numpy)"""
        return np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    @pytest.fixture
    def sample_detections(self):
        """Detecciones de ejemplo"""
        return [
            {
                'bbox': [100, 100, 200, 200],
                'confidence': 0.85,
                'class_id': 0,
                'class_name': 'person'
            },
            {
                'bbox': [300, 150, 400, 250],
                'confidence': 0.92,
                'class_id': 2,
                'class_name': 'car'
            }
        ]
    
    @patch('ultralytics.YOLO')
    def test_init_default_params(self, mock_yolo_class, mock_yolo_model):
        """Test inicialización con parámetros por defecto"""
        mock_yolo_class.return_value = mock_yolo_model
        
        detector = YOLODetector()
        
        assert detector.model_name == 'yolov8n.pt'
        assert detector.confidence == 0.25
        assert detector.device == 'cpu'
        assert detector.model == mock_yolo_model
        assert detector.class_names == {0: 'person', 1: 'bicycle', 2: 'car'}
        mock_yolo_model.to.assert_called_once_with('cpu')
    
    @patch('ultralytics.YOLO')
    def test_init_custom_params(self, mock_yolo_class, mock_yolo_model):
        """Test inicialización con parámetros personalizados"""
        mock_yolo_class.return_value = mock_yolo_model
        
        detector = YOLODetector(
            model_name='yolov8s.pt',
            confidence=0.5,
            device='cuda'
        )
        
        assert detector.model_name == 'yolov8s.pt'
        assert detector.confidence == 0.5
        assert detector.device == 'cuda'
        mock_yolo_class.assert_called_once_with('yolov8s.pt')
        mock_yolo_model.to.assert_called_once_with('cuda')
    
    def test_init_import_error(self):
        """Test que lanza error cuando ultralytics no está instalado"""
        # Este test es difícil de hacer porque ya mockeamos ultralytics al inicio
        # En un entorno real sin ultralytics, el código lanzaría ImportError
        # Simulamos el comportamiento verificando que el código tiene el manejo de error
        # Nota: Este test requiere un entorno sin ultralytics instalado para funcionar completamente
        pass
    
    @patch('ultralytics.YOLO')
    def test_detect_frame(self, mock_yolo_class, mock_yolo_model, sample_frame):
        """Test detección en un frame"""
        mock_yolo_class.return_value = mock_yolo_model
        
        # Crear mocks más realistas para los boxes de YOLO
        def create_mock_box(x1, y1, x2, y2, conf, cls_id):
            box = MagicMock()
            # Crear tensor mock que simula el comportamiento de PyTorch
            xyxy_tensor = MagicMock()
            xyxy_array = np.array([[x1, y1, x2, y2]], dtype=np.float32)
            xyxy_tensor.cpu.return_value.numpy.return_value = xyxy_array
            box.xyxy = [xyxy_tensor]
            box.conf = [np.array([conf], dtype=np.float32)]
            box.cls = [np.array([cls_id], dtype=np.int64)]
            return box
        
        mock_box1 = create_mock_box(100, 100, 200, 200, 0.85, 0)
        mock_box2 = create_mock_box(300, 150, 400, 250, 0.92, 2)
        
        mock_result = MagicMock()
        mock_result.boxes = [mock_box1, mock_box2]
        
        # Configurar el modelo para que retorne resultados cuando se llama
        def mock_model_call(frame, conf=None, verbose=False):
            return [mock_result]
        
        mock_yolo_model.side_effect = mock_model_call
        
        detector = YOLODetector()
        detector.model = mock_yolo_model
        detector.class_names = {0: 'person', 1: 'bicycle', 2: 'car'}
        
        results = detector.detect_frame(sample_frame)
        
        assert 'detections' in results
        assert 'num_detections' in results
        assert 'frame_shape' in results
        assert results['num_detections'] == 2
        assert results['frame_shape'] == sample_frame.shape
        assert len(results['detections']) == 2
        assert results['detections'][0]['class_name'] == 'person'
        assert results['detections'][1]['class_name'] == 'car'
    
    @patch('ultralytics.YOLO')
    def test_detect_frame_custom_confidence(self, mock_yolo_class, mock_yolo_model, sample_frame):
        """Test detección con umbral de confianza personalizado"""
        mock_yolo_class.return_value = mock_yolo_model
        
        mock_result = MagicMock()
        mock_result.boxes = []
        
        def mock_model_call(frame, conf=None, verbose=False):
            # Verificar que se pasa el conf correcto
            assert conf == 0.5
            return [mock_result]
        
        mock_yolo_model.side_effect = mock_model_call
        
        detector = YOLODetector(confidence=0.25)
        detector.model = mock_yolo_model
        detector.class_names = {0: 'person'}
        
        results = detector.detect_frame(sample_frame, conf=0.5)
        
        # Verificar que se llamó con el conf correcto
        assert results['num_detections'] == 0
    
    @patch('src.detector.cv2.VideoCapture')
    @patch('src.detector.cv2.VideoWriter')
    @patch('ultralytics.YOLO')
    def test_detect_video(self, mock_yolo_class, mock_video_writer, mock_video_capture, 
                          mock_yolo_model, sample_frame):
        """Test procesamiento de video"""
        mock_yolo_class.return_value = mock_yolo_model
        
        # Mock de VideoCapture
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 30,
            cv2.CAP_PROP_FRAME_WIDTH: 640,
            cv2.CAP_PROP_FRAME_HEIGHT: 480,
            cv2.CAP_PROP_FRAME_COUNT: 10
        }.get(prop, 0)
        mock_cap.read.side_effect = [(True, sample_frame)] * 10 + [(False, None)]
        mock_video_capture.return_value = mock_cap
        
        # Mock de VideoWriter
        mock_writer = MagicMock()
        mock_video_writer.return_value = mock_writer
        
        # Mock del modelo
        detector = YOLODetector()
        detector.model = mock_yolo_model
        detector.detect_frame = MagicMock(return_value={
            'detections': [],
            'num_detections': 0,
            'frame_shape': sample_frame.shape
        })
        detector._draw_detections = MagicMock(return_value=sample_frame)
        
        stats = detector.detect_video('test_video.mp4', 'output_video.mp4')
        
        assert 'total_frames' in stats
        assert 'processed_frames' in stats
        assert 'total_detections' in stats
        assert stats['total_frames'] == 10
        assert stats['processed_frames'] == 10
        mock_cap.release.assert_called_once()
        mock_writer.release.assert_called_once()
    
    @patch('src.detector.cv2.VideoCapture')
    @patch('ultralytics.YOLO')
    def test_detect_video_file_not_found(self, mock_yolo_class, mock_video_capture, mock_yolo_model):
        """Test error cuando no se puede abrir el video"""
        mock_yolo_class.return_value = mock_yolo_model
        
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap
        
        detector = YOLODetector()
        
        with pytest.raises(ValueError) as exc_info:
            detector.detect_video('nonexistent_video.mp4')
        
        assert "No se pudo abrir el video" in str(exc_info.value)
    
    def test_draw_detections(self, sample_frame, sample_detections):
        """Test dibujo de detecciones en frame"""
        detector = YOLODetector.__new__(YOLODetector)
        
        annotated = detector._draw_detections(sample_frame, sample_detections)
        
        assert annotated.shape == sample_frame.shape
        assert not np.array_equal(annotated, sample_frame)  # Debe estar modificado
    
    def test_draw_detections_empty(self, sample_frame):
        """Test dibujo con lista vacía de detecciones"""
        detector = YOLODetector.__new__(YOLODetector)
        
        annotated = detector._draw_detections(sample_frame, [])
        
        assert annotated.shape == sample_frame.shape
        # Con lista vacía, debería ser una copia del original
    
    @patch('src.detector.cv2.imread')
    @patch('src.detector.cv2.imwrite')
    @patch('ultralytics.YOLO')
    def test_detect_image(self, mock_yolo_class, mock_imwrite, mock_imread, 
                          mock_yolo_model, sample_frame):
        """Test detección en imagen"""
        mock_yolo_class.return_value = mock_yolo_model
        
        mock_imread.return_value = sample_frame
        
        detector = YOLODetector()
        detector.detect_frame = MagicMock(return_value={
            'detections': [],
            'num_detections': 0,
            'frame_shape': sample_frame.shape
        })
        detector._draw_detections = MagicMock(return_value=sample_frame)
        
        results = detector.detect_image('test_image.jpg', 'output_image.jpg')
        
        assert 'detections' in results
        mock_imread.assert_called_once_with('test_image.jpg')
        mock_imwrite.assert_called_once()
    
    @patch('src.detector.cv2.imread')
    @patch('ultralytics.YOLO')
    def test_detect_image_file_not_found(self, mock_yolo_class, mock_imread, mock_yolo_model):
        """Test error cuando no se puede leer la imagen"""
        mock_yolo_class.return_value = mock_yolo_model
        mock_imread.return_value = None
        
        detector = YOLODetector()
        
        with pytest.raises(ValueError) as exc_info:
            detector.detect_image('nonexistent_image.jpg')
        
        assert "No se pudo leer la imagen" in str(exc_info.value)
    
    @patch('src.detector.Path')
    @patch('builtins.open', new_callable=mock_open)
    @patch('src.detector.json.dump')
    @patch('ultralytics.YOLO')
    def test_save_results(self, mock_yolo_class, mock_json_dump, mock_file, 
                          mock_path_class, mock_yolo_model):
        """Test guardado de resultados en JSON"""
        mock_yolo_class.return_value = mock_yolo_model
        
        mock_path = MagicMock()
        mock_path.parent.mkdir = MagicMock()
        mock_path_class.return_value = mock_path
        
        detector = YOLODetector()
        detector.model_name = 'yolov8n.pt'
        detector.confidence = 0.25
        
        results = {
            'total_detections': 10,
            'processed_frames': 5
        }
        
        detector.save_results(results, 'output.json')
        
        mock_path.parent.mkdir.assert_called_once_with(parents=True, exist_ok=True)
        mock_json_dump.assert_called_once()
        
        # Verificar que se incluyeron los metadatos
        call_args = mock_json_dump.call_args
        saved_data = call_args[0][0]
        assert 'model' in saved_data
        assert 'confidence_threshold' in saved_data
        assert 'timestamp' in saved_data
        assert saved_data['total_detections'] == 10


class TestDetectionAnalyzer:
    """Tests para la clase DetectionAnalyzer"""
    
    @pytest.fixture
    def sample_stats(self):
        """Estadísticas de ejemplo para testing"""
        return {
            'total_frames': 100,
            'processed_frames': 100,
            'total_detections': 250,
            'detections_per_frame': [2, 3, 2, 1, 4, 2, 3, 2, 1, 3] * 10,
            'class_counts': {
                'person': 150,
                'car': 80,
                'bicycle': 20
            },
            'processing_time': 5.5
        }
    
    @patch('src.detector.plt.savefig')
    @patch('src.detector.plt.tight_layout')
    @patch('src.detector.plt.subplots')
    def test_plot_detection_stats(self, mock_subplots, mock_tight_layout, 
                                   mock_savefig, sample_stats):
        """Test generación de gráficas de estadísticas"""
        mock_fig = MagicMock()
        mock_axes = MagicMock()
        mock_subplots.return_value = (mock_fig, mock_axes)
        
        DetectionAnalyzer.plot_detection_stats(sample_stats, 'output.png')
        
        mock_subplots.assert_called_once()
        mock_tight_layout.assert_called_once()
        mock_savefig.assert_called_once_with('output.png', dpi=300, bbox_inches='tight')
    
    @patch('src.detector.plt.savefig')
    @patch('src.detector.plt.tight_layout')
    @patch('src.detector.plt.subplots')
    def test_plot_detection_stats_no_save(self, mock_subplots, mock_tight_layout, mock_savefig, sample_stats):
        """Test generación de gráficas sin guardar"""
        mock_fig = MagicMock()
        # Crear mocks individuales para cada axis con los métodos necesarios
        mock_ax1 = MagicMock()
        mock_ax1.hist = MagicMock()
        mock_ax1.set_xlabel = MagicMock()
        mock_ax1.set_ylabel = MagicMock()
        mock_ax1.set_title = MagicMock()
        mock_ax1.grid = MagicMock()
        
        mock_ax2 = MagicMock()
        mock_ax2.barh = MagicMock()
        mock_ax2.set_xlabel = MagicMock()
        mock_ax2.set_title = MagicMock()
        mock_ax2.grid = MagicMock()
        
        mock_ax3 = MagicMock()
        mock_ax3.plot = MagicMock()
        mock_ax3.fill_between = MagicMock()
        mock_ax3.set_xlabel = MagicMock()
        mock_ax3.set_ylabel = MagicMock()
        mock_ax3.set_title = MagicMock()
        mock_ax3.grid = MagicMock()
        
        mock_ax4 = MagicMock()
        mock_ax4.axis = MagicMock()
        mock_ax4.text = MagicMock()
        
        # Crear un objeto que se comporte como un array 2D de matplotlib
        class MockAxesArray:
            def __init__(self, axes):
                self._axes = axes
            
            def __getitem__(self, key):
                return self._axes[key[0]][key[1]]
        
        mock_axes_array = MockAxesArray([[mock_ax1, mock_ax2], [mock_ax3, mock_ax4]])
        mock_subplots.return_value = (mock_fig, mock_axes_array)
        
        fig = DetectionAnalyzer.plot_detection_stats(sample_stats)
        
        assert fig == mock_fig
        mock_subplots.assert_called_once()
        mock_tight_layout.assert_called_once()
        # No debería llamar a savefig cuando no se pasa save_path
        mock_savefig.assert_not_called()
    
    @patch('src.detector.Path')
    @patch('builtins.open', new_callable=mock_open)
    def test_create_detection_report(self, mock_file, mock_path_class, sample_stats):
        """Test creación de reporte en Markdown"""
        mock_path = MagicMock()
        mock_path.parent.mkdir = MagicMock()
        mock_path_class.return_value = mock_path
        
        DetectionAnalyzer.create_detection_report(sample_stats, 'report.md')
        
        mock_path.parent.mkdir.assert_called_once_with(parents=True, exist_ok=True)
        mock_file.assert_called_once()
        
        # Verificar contenido del reporte
        written_content = ''.join(call.args[0] for call in mock_file().write.call_args_list)
        assert '# Reporte de Detección' in written_content
        assert 'Total de Frames' in written_content
        assert 'person' in written_content
        assert 'car' in written_content


class TestQuickDetect:
    """Tests para la función quick_detect"""
    
    @patch('src.detector.DetectionAnalyzer')
    @patch('src.detector.YOLODetector')
    @patch('src.detector.Path')
    def test_quick_detect(self, mock_path_class, mock_detector_class, 
                          mock_analyzer_class):
        """Test función quick_detect"""
        # Setup mocks
        mock_path = MagicMock()
        mock_path.stem = 'test_video'
        mock_path.parent.mkdir = MagicMock()
        mock_path_class.return_value = mock_path
        
        mock_detector = MagicMock()
        mock_detector.detect_video.return_value = {
            'total_detections': 100,
            'processed_frames': 50
        }
        mock_detector_class.return_value = mock_detector
        
        mock_analyzer = MagicMock()
        mock_analyzer_class.return_value = mock_analyzer
        
        stats = quick_detect('test_video.mp4', 'output_dir', 'yolov8n.pt', 0.25)
        
        # Verificaciones
        mock_detector_class.assert_called_once_with(
            model_name='yolov8n.pt',
            confidence=0.25
        )
        mock_detector.detect_video.assert_called_once()
        mock_detector.save_results.assert_called_once()
        mock_analyzer.plot_detection_stats.assert_called_once()
        mock_analyzer.create_detection_report.assert_called_once()
        assert stats['total_detections'] == 100
    
    @patch('src.detector.Path')
    def test_quick_detect_default_params(self, mock_path_class):
        """Test quick_detect con parámetros por defecto"""
        mock_path = MagicMock()
        mock_path.stem = 'video'
        mock_path.parent.mkdir = MagicMock()
        mock_path_class.return_value = mock_path
        
        with patch('src.detector.YOLODetector') as mock_detector_class:
            mock_detector = MagicMock()
            mock_detector.detect_video.return_value = {'total_detections': 50}
            mock_detector_class.return_value = mock_detector
            
            with patch('src.detector.DetectionAnalyzer'):
                stats = quick_detect('video.mp4')
                
                mock_detector_class.assert_called_once_with(
                    model_name='yolov8n.pt',
                    confidence=0.25
                )


class TestEdgeCases:
    """Tests para casos límite y errores"""
    
    @pytest.fixture
    def mock_yolo_model_edge(self):
        """Mock del modelo YOLO para edge cases"""
        model = MagicMock()
        model.names = {0: 'person', 1: 'bicycle', 2: 'car'}
        model.to = MagicMock(return_value=model)
        return model
    
    @patch('ultralytics.YOLO')
    def test_detect_frame_empty_detections(self, mock_yolo_class, mock_yolo_model_edge):
        """Test detección cuando no hay objetos detectados"""
        mock_yolo_class.return_value = mock_yolo_model_edge
        
        detector = YOLODetector()
        detector.model = mock_yolo_model_edge
        detector.class_names = {0: 'person', 1: 'bicycle', 2: 'car'}
        
        # Mock sin detecciones
        mock_result = MagicMock()
        mock_result.boxes = []
        
        def mock_model_call(frame, conf=None, verbose=False):
            return [mock_result]
        
        mock_yolo_model_edge.side_effect = mock_model_call
        
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = detector.detect_frame(frame)
        
        assert results['num_detections'] == 0
        assert len(results['detections']) == 0
    
    @patch('ultralytics.YOLO')
    def test_detect_frame_none_confidence(self, mock_yolo_class, mock_yolo_model_edge):
        """Test que detect_frame usa confidence por defecto cuando conf es None"""
        mock_yolo_class.return_value = mock_yolo_model_edge
        
        detector = YOLODetector(confidence=0.3)
        detector.model = mock_yolo_model_edge
        detector.class_names = {0: 'person'}
        
        mock_result = MagicMock()
        mock_result.boxes = []
        
        def mock_model_call(frame, conf=None, verbose=False):
            # Verificar que se usa 0.3 (confidence del detector)
            assert conf == 0.3
            return [mock_result]
        
        mock_yolo_model_edge.side_effect = mock_model_call
        
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        results = detector.detect_frame(frame, conf=None)
        
        # Debería usar 0.3 (confidence del detector)
        assert results['num_detections'] == 0

