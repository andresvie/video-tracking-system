# Reporte Pipeline Integrado
## Detección y Seguimiento de Objetos

**Fecha:** 2025-12-11 21:22:22  
**Método de Tracking:** lucas-kanade

---

## 1. Información del Video

| Propiedad | Valor |
|-----------|-------|
| Resolución | 720x404 |
| FPS | 59 |
| Total Frames | 3921 |
| Duración | 66.46s |

## 2. Estadísticas de Detección (Etapa 1 - YOLO)

### Resumen
- **Total de detecciones:** 63375
- **Promedio por frame:** 16.16
- **Desviación estándar:** 4.27
- **Máximo en un frame:** 26
- **Mínimo en un frame:** 7

### Distribución por Clase

| Clase | Cantidad | Porcentaje |
|-------|----------|------------|
| bowl | 42533 | 67.11% |
| person | 13614 | 21.48% |
| cup | 4435 | 7.00% |
| refrigerator | 2556 | 4.03% |
| handbag | 138 | 0.22% |
| dining table | 66 | 0.10% |
| banana | 32 | 0.05% |
| chair | 1 | 0.00% |

## 3. Estadísticas de Seguimiento (Etapa 2 - Flujo Óptico)

### Resumen
- **Método utilizado:** lucas-kanade
- **Objetos únicos rastreados:** 233
- **Tracks activos promedio:** 18.47
- **Duración media de tracks:** 310.75 frames
- **Duración máxima:** 3918 frames
- **Duración mínima:** 30 frames

### Estadísticas Internas del Tracker
- **Total rastreados:** 274
- **Tracks perdidos:** 247
- **Cambios de ID:** 0

## 4. Rendimiento del Sistema

| Métrica | Valor |
|---------|-------|
| Tiempo de procesamiento | 203.53s |
| FPS de procesamiento | 19.26 |
| Relación FPS (proc/video) | 0.33x |

## 5. Análisis Comparativo

### Detecciones vs Seguimiento

- **Tasa de confirmación:** 114.2%
- **Detecciones totales:** 63375
- **Tracks confirmados:** 233

## 6. Conclusiones

### Fortalezas
1. El sistema detectó exitosamente objetos en 3921 frames
2. Se rastrearon 233 objetos únicos con IDs consistentes
3. El método lucas-kanade proporcionó seguimiento estable

### Observaciones
- Duración media de seguimiento: 310.8 frames
- Tasa de procesamiento: 19.3 FPS

---

*Generado automáticamente por el Pipeline Integrado de Detección y Seguimiento*
