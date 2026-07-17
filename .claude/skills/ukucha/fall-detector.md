# Skill: UKUCHA Fall Detector — Especificacion Generativa Completa

## Proposito

Este skill contiene TODA la especificacion necesaria para regenerar el detector
de caidas desde cero. No es documentacion — es un blueprint ejecutable.

Un AI que lea este archivo debe poder generar `webcam_fall.py` funcional sin
ver el codigo original.

## Archivo de Salida

`webcam_fall.py` — archivo unico, ejecutable con:
```bash
venv\Scripts\python.exe webcam_fall.py [indice_camara]
```

## Dependencias Exactas

```
ultralytics==8.2.81    # YOLOv8 — deteccion de personas
mediapipe==0.10.14     # Pose estimation 2D + 3D world landmarks
opencv-contrib-python==4.11.0.86
numpy==1.26.4
```

Modelo YOLO: `yolov8n.pt` (descarga automatica, clase 0 = persona).

---

## Pipeline Completo

```
Frame webcam
    │
    ▼
YOLO v8n (clase 0, conf >= 0.40)
    │
    ├── Filtro: alto >= 60px, ancho >= 20px
    ├── Filtro: aspect ratio >= 0.20 (proporcion humana)
    ├── Filtro: cache no-persona (5 frames sin pose → objeto)
    │
    ▼
Crop persona → MediaPipe Pose
    │
    ├── Sin landmarks → marcar sin_pose, rectangulo gris, skip
    ├── Con landmarks → marcar con_pose
    │
    ▼
evaluar_visibilidad(landmarks, alto_box, ancho_box, frame_h, frame_w)
    │
    ├── Cobertura bbox > 70% frame → "MUY CERCA" (label rojo, skip)
    ├── Hombros + caderas en frame → "completo"
    ├── Hombros + 2 body landmarks en frame → "parcial"
    └── Menos → "insuficiente" (skip)
    │
    ▼
calcular_score_caida(5 senales ponderadas)
    │
    ▼
detectar_sentado(geometria de torso + piernas)
    │
    ▼
PersonState.update(score, sentado_geometrico)
    │
    ├── Suavizado: promedio movil 3 frames
    ├── Histeresis: 0.05 para evitar oscilacion
    ├── Clasificacion + transicion temporal
    │
    ▼
Renderizado: bbox color, label estado, landmarks, alertas
```

---

## Constantes de Configuracion

```python
FUENTE_VIDEO = 0              # Indice de camara (CLI override)
VENTANA_ANCHO = 1280
VENTANA_ALTO = 720
MOSTRAR_LANDMARKS = True
MODELO_YOLO = "yolov8n.pt"

# Visibilidad de landmarks
MIN_VISIBILIDAD = 0.5         # Landmarks principales
MIN_VISIBILIDAD_PARCIAL = 0.3 # Landmarks secundarios
MIN_ALTO_BBOX = 60            # Pixeles minimos de alto
MIN_KEYPOINTS_PARCIAL = 3     # Keypoints para modo parcial
MIN_CONFIANZA_YOLO = 0.40     # Confianza minima YOLO

# Umbrales de score de caida
UMBRAL_SCORE_CAIDO = 0.40     # >= esto → EN EL SUELO
UMBRAL_SCORE_CAYENDO = 0.25   # >= esto → CAYENDO

# Transiciones temporales
DELTA_CAYENDO = 0.12          # Delta minimo para detectar transicion
FRAMES_CONFIRMAR = 6          # Frames para confirmar estado (~200ms a 30fps)

# Alertas
SEGUNDOS_ALERTA_CRITICA = 5   # Segundos en suelo para EMERGENCIA

# Tracking
IOU_MIN_MATCH = 0.15          # IoU minimo para match entre frames
SCORE_SMOOTH_FRAMES = 3       # Frames de promedio movil
MAX_FRAMES_SIN_POSE = 5       # Frames sin pose → objeto inanimado
MIN_ASPECT_HUMANO = 0.20      # Aspect ratio minimo de bbox humano
```

---

## Las 5 Senales de Deteccion de Caida

### Senal 1: Angulo 3D del Torso (PESO: 0.35 — la mas importante)

**Que mide**: Inclinacion del torso respecto a la vertical usando `pose_world_landmarks` (3D en metros, independiente de perspectiva de camara).

**Calculo**:
```
vector_torso = promedio_3d(caderas) - promedio_3d(hombros)
angulo = arccos(dot(vector_torso, [0,1,0]) / norm(vector_torso))
```

**Normalizacion**: `_normalizar(angulo, 25, 55)`
- <= 25° → 0.0 (vertical, no caida)
- >= 55° → 1.0 (horizontal, caida)
- Entre medias → interpolacion lineal

**Requisito**: al menos 1 hombro Y 1 cadera visibles.

**CRITICO — Bug del angulo invertido**:
El vector del torso DEBE ser `cadera - hombro` (de arriba hacia abajo).
Si se calcula como `hombro - cadera`, personas paradas dan ~180° en vez de ~0°.
El repo de referencia (koesan/Mediapipe-Fall-Detector) tiene los parametros
de la funcion invertidos — `aci_hesapla(hip, shoulder)` pasa cadera primero
pero el parametro se llama `shoulder`. NO copiar ese orden.

### Senal 2: Ratio de Extension de Piernas (PESO: 0.25)

**Que mide**: Cuanto se extienden las piernas respecto al torso en 3D.

**Calculo**:
```
caida_pierna = rodilla_3d.y - cadera_3d.y
ratio = caida_pierna / altura_torso
```

**Umbrales**:
- ratio > 0.7 → 0.0 (piernas extendidas hacia abajo = de pie)
- ratio < 0.15 → 1.0 (piernas casi al nivel de caderas = caido)
- Entre medias → interpolacion inversa

**Requisito**: al menos 1 rodilla Y 1 cadera visibles.

### Senal 3: Compactacion Vertical de Keypoints (PESO: 0.15)

**Que mide**: Relacion entre dispersion vertical y horizontal de los keypoints 2D visibles.

**Calculo**:
```
compactacion = spread_y / spread_x
```
donde spread = max - min de coordenadas de landmarks visibles en el crop.

**Requisitos**:
- Minimo 6 landmarks visibles Y dentro del frame (no hallucinados en bordes)
- spread_x > 10 pixeles (evitar division por ruido)
- Verificar con `_landmark_en_frame()`: 0.05 < x < 0.95 Y 0.05 < y < 0.95

**Umbrales**:
- >= 1.5 → 0.0 (cuerpo vertical)
- <= 0.5 → 1.0 (cuerpo horizontal)

### Senal 4: Angulo 2D Cabeza-Tobillos (PESO: 0.15)

**Que mide**: Angulo entre la nariz y el centro de tobillos en 2D.

**Calculo**:
```
angulo = abs(90 - degrees(atan2(tobillo_y - nariz_y, tobillo_x - nariz_x)))
```

**Normalizacion**: `_normalizar(angulo, 30, 60)`

**Requisito**: nariz visible (>0.5) Y al menos 1 tobillo visible.

### Senal 5: Aspect Ratio del Bounding Box (PESO: 0.10 — auxiliar)

**Que mide**: Proporcion alto/ancho del bbox de YOLO.

**Calculo**:
```
aspect = alto_box / ancho_box
```

**Umbrales**:
- >= 1.3 → 0.0 (persona vertical)
- <= 0.5 → 1.0 (persona horizontal)

**IMPORTANTE**: esta senal tiene el MENOR peso porque es engañosa para
personas sentadas (bbox cuadrado ≠ caida).

### Score Final

```python
total_peso = sum(pesos de senales disponibles)
score = sum(senal_i * peso_i) / total_peso
```

La normalizacion por `total_peso` permite funcionar con senales faltantes
(ej: sin piernas visibles, se excluye senal 2 y se redistribuye el peso).

---

## Deteccion Geometrica de SENTADO (Independiente del Score)

**Por que es separada**: Sentado con torso vertical da score bajo (~0.10),
indistinguible de "de pie" por score. Pero el usuario necesita ver SENTADO.

**Funcion `detectar_sentado(landmarks, world_landmarks)`**:

```
1. Verificar: al menos 1 hombro Y 1 cadera visibles
2. Calcular angulo torso 3D
3. Si angulo > 30° → NO sentado (torso inclinado)
4. Si rodillas visibles:
   - Calcular ratio pierna = (rodilla_y - cadera_y) / altura_torso
   - Si ratio < 0.5 → SENTADO (piernas no extendidas)
5. Si rodillas NO visibles:
   - Calcular distancia torso en coordenadas normalizadas
   - Si distancia > 0.3 → SENTADO (torso ocupa mucho del bbox,
     piernas estan dobladas/ocultas)
6. Return True/False
```

El flag `sentado_geometrico` se pasa a `PersonState.update()` y tiene
prioridad sobre la clasificacion por score cuando el score es bajo.

---

## Maquina de Estados

### Los 5 Estados

| Estado | Color BGR | Significado |
|--------|-----------|-------------|
| DE PIE | (0, 200, 0) verde | Persona vertical, sin riesgo |
| SENTADO | (0, 200, 200) amarillo | Torso vertical, piernas dobladas |
| CAYENDO | (0, 165, 255) naranja | Transicion activa hacia caida |
| EN EL SUELO | (0, 0, 255) rojo | Persona caida, confirmada |
| RECUPERANDOSE | (255, 165, 0) naranja-azul | Levantandose del suelo |

Color adicional para modo parcial: `PARCIAL = (200, 200, 0)`.

### Clasificacion Base (por score suavizado)

```
score >= 0.40 → EN EL SUELO
score >= 0.40 - 0.05 Y estado_prev == EN EL SUELO → EN EL SUELO (histeresis)
score >= 0.25 → CAYENDO
sentado_geometrico == True → SENTADO
else → DE PIE
```

**Histeresis (0.05)**: para salir de EN EL SUELO, el score debe bajar a
0.35 (no solo a 0.39). Evita oscilacion en el borde del umbral.

### Transiciones Temporales

```
1. SI delta > 0.12 Y estado_prev in (DE PIE, SENTADO)
   → CAYENDO (transicion rapida detectada)

2. SI estado_base in (EN EL SUELO, SENTADO):
   - SI prev == EN EL SUELO Y delta < -0.12
     → RECUPERANDOSE
   - SI estado_base == EN EL SUELO
     → Iniciar/continuar timer de suelo
   - Return estado_base

3. SI estado_base == DE PIE:
   - SI prev == RECUPERANDOSE Y promedio scores >= 0.25
     → RECUPERANDOSE (mantener hasta score estable)
   - SI prev == RECUPERANDOSE Y promedio < 0.25
     → DE PIE (recuperacion completa, reset timer)
   - Else → DE PIE, reset timer
```

### Suavizado de Score

```python
scores_raw = deque(maxlen=3)  # ultimos 3 scores crudos
score_smooth = promedio(scores_raw)  # se usa para clasificacion
```

El score RAW se calcula cada frame. El score SMOOTH (promedio 3 frames)
se usa para clasificar y para calcular delta. Esto elimina saltos por
frames ruidosos.

### Alertas

- **CAIDA DETECTADA**: cuando `caida_confirmada` es True
  - Requiere: ultimos 6 frames TODOS en CAYENDO o EN EL SUELO
  - Solo en modo `completo` (no parcial)

- **EMERGENCIA**: cuando `alerta_critica` es True
  - Requiere: `tiempo_en_suelo >= 5 segundos`
  - Solo en modo `completo`
  - Texto parpadea (4 Hz): "!! EMERGENCIA !!" + "PERSONA EN EL SUELO"

---

## Tracker por IoU

### Proposito

Mantener identidad de cada persona entre frames. Sin tracker, cada frame
crea "personas nuevas" y se pierde el historial de estados.

### Algoritmo

```
1. Para cada bbox actual, calcular IoU con todos los bbox previos
2. Filtrar pares con IoU >= 0.15
3. Ordenar por IoU descendente (greedy matching)
4. Asignar matches uno a uno (sin repetir)
5. Bbox sin match → nueva persona (PersonState nuevo)
6. Personas previas sin match → eliminar
```

**IoU bajo (0.15)**: necesario porque cuando alguien CAE, el bbox cambia
drasticamente de vertical (alto) a horizontal (ancho). Con IoU alto (0.3)
se pierde el tracking durante la caida — exactamente cuando mas importa.

### Cache No-Persona

```
- Si YOLO detecta algo pero MediaPipe NO encuentra pose en N frames
  consecutivos (MAX_FRAMES_SIN_POSE=5) → marcar como objeto
- Objetos marcados se muestran con borde gris fino, sin procesamiento
- Si MediaPipe encuentra pose de nuevo → resetear contador
```

Esto evita gastar CPU en sabanas, mochilas, sillas que YOLO confunde
con personas.

### Filtro de Proporcion Humana

```python
aspect_bbox = alto_box / ancho_box
if aspect_bbox < 0.20:  # MIN_ASPECT_HUMANO
    marcar_sin_pose(pid)
    continue
```

Un humano caido tiene aspect minimo ~0.25. Algo con aspect 0.15 es
una sabana extendida o un objeto plano.

---

## Evaluacion de Visibilidad

### Funcion `evaluar_visibilidad(landmarks, alto_box, ancho_box, frame_h, frame_w)`

Retorna: `'completo'`, `'parcial'`, `'muy_cerca'`, o `'insuficiente'`.

```
1. Cobertura = (alto_box * ancho_box) / (frame_h * frame_w)
   Si > 0.70 → 'muy_cerca'

2. Contar hombros visibles (vis > 0.5) Y dentro del frame (0.05-0.95)
   Contar caderas visibles (vis > 0.5) Y dentro del frame

3. Si hombros >= 1 Y caderas >= 1 → 'completo'

4. Contar body landmarks debajo de nariz que esten en frame:
   [hombros, codos, caderas]
   Si hombros >= 1 Y cuerpo_real >= 2 → 'parcial'

5. Else → 'insuficiente'
```

### Verificacion de Landmarks en Frame

```python
def _landmark_en_frame(lm_entry):
    return 0.05 < lm_entry.x < 0.95 and 0.05 < lm_entry.y < 0.95
```

**CRITICO**: MediaPipe HALLUCINA landmarks fuera del crop visible.
Cuando solo se ve la cara, "inventa" hombros en los bordes del frame
con coordenadas x≈0.0 o x≈1.0. Sin este filtro, una cara closeup
se clasifica como persona completa y da falsos positivos.

---

## Modo Parcial

Cuando la visibilidad es `'parcial'`:
- El estado se muestra con prefijo `~` (ej: `~SENTADO`)
- Color de bbox: amarillo verdoso `(200, 200, 0)`
- NO dispara alertas de caida ni emergencia
- Las senales disponibles se ponderan normalmente (el denominador
  `total_peso` solo suma los pesos de senales que SI estan disponibles)

---

## Interfaz Visual (UI)

### Ventana

```python
cv2.namedWindow("UKUCHA Fall Detector", cv2.WINDOW_NORMAL)
cv2.resizeWindow("UKUCHA Fall Detector", 1280, 720)
```

- Tecla `q`: salir
- Tecla `f`: toggle fullscreen

### Label por Persona

```
{estado} T:{angulo_torso} C:{compactacion} S:{score%} [{n_senales}s]
```

Ejemplo: `SENTADO T:11 C:1.4 S:15% [4s]`

- Fondo: color del estado, rectangulo relleno
- Texto: blanco, FONT_HERSHEY_SIMPLEX 0.5, thickness 2
- Posicion: encima del bbox

### Alertas Globales

CAIDA DETECTADA:
```python
cv2.putText(frame, "!! CAIDA DETECTADA !!",
            (30, 70), FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 3)
```

EMERGENCIA (parpadea a 4 Hz, dos lineas):
```python
cv2.putText(frame, "!! EMERGENCIA !!", (30, 60), ..., 1.0, (0,0,255), 3)
cv2.putText(frame, "PERSONA EN EL SUELO", (30, 100), ..., 0.8, (0,0,255), 2)
```

Footer:
```python
cv2.putText(frame, "UKUCHA Fall Detector | 'q' salir | 'f' fullscreen",
            (10, frame_h - 10), ..., 0.5, (200,200,200), 1)
```

### Timer de Emergencia

Cuando `alerta_critica` es True, mostrar segundos en suelo:
```python
cv2.putText(frame, f"{tiempo:.0f}s", (x1, y2+20), ..., 0.6, (0,0,255), 2)
```

---

## Seleccion de Camara

```python
# Default: indice 0 (camara integrada)
FUENTE_VIDEO = 0

# Override por CLI:
# python webcam_fall.py 1    → USB webcam
# python webcam_fall.py 2    → tercera camara
# python webcam_fall.py video.mp4  → archivo de video

# Si no abre, listar camaras disponibles:
for i in range(5):
    test = cv2.VideoCapture(i)
    if test.isOpened():
        print(f"Camara {i}: {w}x{h}")
    test.release()
```

Warm-up: leer y descartar 5 frames antes de iniciar procesamiento
(las primeras frames suelen estar sobreexpuestas).

---

## Bugs Conocidos y Como Evitarlos

### Bug 1: Angulo del torso invertido (~180° para personas paradas)

**Causa**: Calcular `hombro - cadera` en vez de `cadera - hombro`.
**Solucion**: `torso_vec = cadera_3d - hombro_3d` (siempre).
**Referencia**: El repo koesan/Mediapipe-Fall-Detector invierte los
parametros (`aci_hesapla(kalca, omuz)` = hip, shoulder). NO copiar.

### Bug 2: Landmarks hallucinados en bordes del frame

**Causa**: MediaPipe inventa landmarks fuera del area visible con
coordenadas x≈0 o y≈0 y visibility > 0.5.
**Solucion**: `_landmark_en_frame()` verifica 0.05 < x < 0.95.

### Bug 3: SENTADO oscila con DE PIE

**Causa**: Score fluctua ±0.02 alrededor del umbral entre frames.
**Solucion**: Suavizado de 3 frames + histeresis de 0.05.

### Bug 4: Persona sentada clasificada como EN EL SUELO

**Causa**: Bbox cuadrado + compactacion moderada inflan el score.
**Solucion**: (1) Deteccion geometrica de sentado separada del score,
(2) bbox con peso bajo (0.10), (3) torso 3D como senal dominante (0.35).

### Bug 5: Tracking se pierde durante caida

**Causa**: Bbox cambia de vertical a horizontal, IoU cae bajo el umbral.
**Solucion**: IoU minimo bajo (0.15).

### Bug 6: Sabana/objeto detectado como persona

**Causa**: YOLO clase 0 con confianza baja (~30-40%).
**Solucion**: (1) MIN_CONFIANZA_YOLO = 0.40, (2) MediaPipe como
segundo filtro (sin skeleton = no persona), (3) cache no-persona
despues de 5 frames sin pose.

### Bug 7: UnicodeDecodeError en Windows

**Causa**: Python en Windows usa cp1252 por defecto, no UTF-8.
**Solucion**: `os.environ["LC_ALL"] = "en_US.UTF-8"` al inicio,
o pasar `encoding='utf-8'` a `open()`.

### Bug 8: Texto de emergencia cortado

**Causa**: Texto muy largo para el ancho del frame.
**Solucion**: Dividir en 2 lineas con fuente mas chica.

---

## Estructura del Archivo

```python
# webcam_fall.py

# 1. Imports
import os, sys, math, time, cv2, numpy, deque, YOLO, mediapipe

# 2. Configuracion (constantes)
FUENTE_VIDEO, UMBRALES, etc.

# 3. Carga de modelos (YOLO, MediaPipe)

# 4. Constantes de landmarks
_SHOULDER_LM, _HIP_LM, _KNEE_LM, _ANKLE_LM, _ALL_BODY_LM

# 5. Colores por estado

# 6. Funciones utilitarias
_vis(), _vis_parcial(), _normalizar(), _angulo_3d_vs_vertical(),
_angulo_2d(), _promedio_3d(), _calcular_iou(), _landmark_en_frame()

# 7. evaluar_visibilidad()

# 8. detectar_sentado() ← ANTES del scoring

# 9. calcular_score_caida() ← llama a detectar_sentado()

# 10. class PersonState ← maquina de estados con suavizado

# 11. class PersonTracker ← IoU matching + cache no-persona

# 12. def main() ← loop principal

# 13. if __name__ == "__main__": main()
```

---

## Checklist de Verificacion Post-Generacion

Despues de generar el codigo, verificar:

- [ ] `os.environ["LC_ALL"]` se setea ANTES de imports de mediapipe
- [ ] Vector torso: `cadera - hombro` (no al reves)
- [ ] `_landmark_en_frame()` filtra landmarks en bordes (0.05-0.95)
- [ ] Compactacion requiere 6+ landmarks Y spread_x > 10px
- [ ] Score final usa `total_peso` dinamico (no peso fijo)
- [ ] `detectar_sentado()` es independiente del score
- [ ] Histeresis en `_clasificar_base()`
- [ ] `caida_confirmada` solo cuenta CAYENDO + EN EL SUELO (no SENTADO)
- [ ] Alertas solo en modo `completo` (no parcial)
- [ ] Warm-up de 5 frames al inicio
- [ ] Ventana con WINDOW_NORMAL (redimensionable)
- [ ] Tecla 'f' para fullscreen, 'q' para salir
- [ ] Emergencia en 2 lineas (no 1 linea larga)
- [ ] CLI acepta indice de camara como argumento
