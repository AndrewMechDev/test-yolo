# Skill: UKUCHA — Sistema Integral de Seguridad Minera/SAR

## Objetivo

Sistema de seguridad para mineria y busqueda/rescate (SAR) que detecta caidas,
EPPs faltantes, personas atrapadas bajo escombros, y zonas de riesgo. Combina
3 modelos de vision por computadora con fusion cruzada para clasificar 6
escenarios de emergencia en tiempo real.

Proyecto para FLIT Hackathon 2026.

## Arquitectura General

```
┌──────────────────────────────────────────────────────────────────┐
│                        UKUCHA SYSTEM                             │
│                                                                  │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐     │
│  │ Fall Detector │  │ EPP Detector │  │  Rescue Detector   │     │
│  │ YOLOv8n      │  │ YOLOv8m SH17 │  │ YOLOv8s-seg DResp │     │
│  │ + MediaPipe  │  │ + ByteTrack  │  │ (cada N frames)    │     │
│  └──────┬───────┘  └──────┬───────┘  └──────┬─────────────┘     │
│         │                 │                  │                    │
│         └────────┬────────┴─────────┬────────┘                   │
│                  │                  │                             │
│         ┌───────▼──────┐  ┌───────▼──────────────┐              │
│         │ FUSION LAYER │  │  result.plot(canvas)  │              │
│         │ EPP x Rescue │  │  (mascaras DRespNeT)  │              │
│         └──────┬───────┘  └──────────────────────┘              │
│                │                                                 │
│    ┌───────────┴────────────────────────────┐                   │
│    │  6 CLASIFICACIONES DE ESCENARIO        │                   │
│    │  1. Caida normal                       │                   │
│    │  2. Persona bajo escombros (bodypart)  │                   │
│    │  3. Victima en escombros (completa)    │                   │
│    │  4. Civil detectado (DRespNeT)         │                   │
│    │  5. Caida en escombros                 │                   │
│    │  6. Zona de escombros (sin persona)    │                   │
│    └───────────┬────────────────────────────┘                   │
│                │                                                 │
│    ┌───────────┴──────────┐  ┌──────────────────┐               │
│    │  Evidencia           │  │  Server (FastAPI) │               │
│    │  snapshots + CSV     │  │  notificaciones   │               │
│    └──────────────────────┘  └──────────────────┘               │
│                                                                  │
│    ┌─────────────────────────────────────────────┐               │
│    │  Robot Autonomo (ESP32-S3)                  │               │
│    │  GPS + gas/polvo + camara + audio            │               │
│    └─────────────────────────────────────────────┘               │
└──────────────────────────────────────────────────────────────────┘
```

## Archivos del Proyecto

```
ukucha-fall-detector/
├── ukucha_detector.py          # Pipeline unificado (3 detectores + fusion)
├── webcam_fall.py              # Fall detector standalone (NO importa de detectors/)
├── server.py                   # FastAPI backend (telemetria + detecciones)
├── requirements.txt            # Dependencias pinneadas
├── detectors/
│   ├── fall_detector.py        # Clase FallDetector (reusable)
│   ├── epp_detector.py         # Clase EppDetector (reusable)
│   └── rescue_detector.py      # Clase RescueDetector (reusable)
├── models/
│   ├── yolov8n.pt              # Personas (COCO, descarga automatica)
│   ├── epp_yolo8m.pt           # EPP 17 clases SH17
│   └── drespnet_best.pt        # Escombros 11 clases DRespNeT
├── outputs/detections/         # Snapshots + CSV de victimas confirmadas
└── .claude/skills/ukucha/      # Estos skills
```

## Pipeline Unificado — ukucha_detector.py

### Flujo por Frame

```
1. WebcamStream.read() → frame (hilo aparte, sin lag)
2. infer_frame = frame.copy()   # copia LIMPIA para inferencia
3. FallDetector.process(infer_frame, canvas=frame)
4. RescueDetector.process(infer_frame) cada N frames
   └── extract_access() → accesos transitables
   └── extract_hazards() → rubble, civilians, rescue_teams, blocked
   └── result.plot(img=frame) → mascaras/cajas DRespNeT
5. EppDetector.process(infer_frame, canvas=frame)
   └── victims (tid, bbox, confirmable)
   └── bodyparts (tid, name, bbox) — partes aisladas
6. FUSION:
   └── link_victims_access() → rutas de rescate
   └── classify_rubble_victims() → escenarios de escombros
   └── draw_blocked_access() → accesos bloqueados con X
7. EVIDENCIA: confirmar victimas persistentes → snapshot + CSV
8. NOTIFICACIONES: enviar eventos al server (borde de subida)
9. HUD: FPS, contadores, alertas, banner de indicios
```

### Separacion infer_frame / canvas

CRITICO: cada detector recibe `infer_frame` (limpio) para inferir y `frame`
(canvas) para dibujar. Si se infiere sobre un frame ya anotado, el modelo
interpreta cajas/texto como parte de la escena — degrada deteccion en cadena.

### Patron de Reuso de DRespNeT entre Frames

DRespNeT (segmentacion) corre cada `--env-every` frames (default 5). Los
datos logicos (`accesses`, `hazards`, etc.) se REUSAN entre recalculos
porque el entorno fisico no cambia rapido. Pero el DIBUJO (`result.plot()`)
solo se aplica en el frame donde se recalculo — si se dibujara sobre frames
salteados, las cajas quedarian en posiciones de N frames atras.

## Fusion EPP x DRespNeT — classify_rubble_victims()

Cruza detecciones de EPP (personas/bodyparts) con DRespNeT (escombros) para
clasificar escenarios. Usa `_overlaps()`: centro de box A dentro de box B,
o IoU > 0.1.

### Los 6 Escenarios

| # | Escenario | Deteccion | Color | Visual |
|---|---|---|---|---|
| 1 | Caida normal | FallDetector score alto, persona completa, SIN rubble | Rojo | Alertas existentes |
| 2 | Persona bajo escombros | EPP bodypart (cabeza/manos/pie) + rubble overlap | Magenta (180,0,180) | Borde grueso + label + alerta parpadeante |
| 3 | Victima en escombros | EPP persona completa + rubble overlap | Magenta | Borde + "VICTIMA EN ESCOMBROS" |
| 4 | Civil detectado | DRespNeT civilian_visible/group_of_civilians | Azul-naranja (200,100,0) | Label con confianza, + "BAJO ESCOMBROS" si rubble overlap |
| 5 | Caida en escombros | FallDetector EN EL SUELO/CAYENDO + rubble overlap | Rojo | "CAIDA EN ESCOMBROS" adicional |
| 6 | Zona de escombros | rubble/debris sin persona cerca | Teal (0,140,140) | Label informativo "ESCOMBROS: tipo" |

Accesos bloqueados: `entry_door_blocked`, `entry_window_blocked` → X roja sobre la caja, "BLOQUEADO: tipo".

### Banner de Indicios de Persona

Cuando hay bodyparts aisladas (sin rubble), aparece un banner ambar (0,165,255)
en y=112: `INDICIO DE PERSONA - cabeza y manos detectada(s)`. Traduccion
automatica via `BODYPART_ES = {head: cabeza, face: rostro, hands: manos, foot: pie}`.

## Filtro Anatomico — es_plausible_humano()

En `detectors/fall_detector.py`. YOLO (COCO) confunde objetos con forma
humanoide (silla+manta, ropa colgada) con personas. MediaPipe SIEMPRE
devuelve 33 landmarks (nunca falla), asi que fuerza un esqueleto con
geometria imposible.

Verifica ratio ancho_hombros / alto_torso usando world landmarks 3D.
Rango: 0.15 - 3.0 (deliberadamente amplio para no rechazar personas reales).
Si falla: caja gris con "objeto? no-humano".

## Deduplicacion de Victimas — _same_person()

Combina IoU >= 0.3 OR distancia de centros <= 0.5 * diagonal promedio.
Solo IoU falla cuando la persona gesticula/se mueve (bbox cambia forma).

## Sistema de Evidencia

### Confirmacion de Victimas

- Track ID estable (ByteTrack del EPP detector)
- Solo `confirmable=True` (persona completa, no bodypart aislada)
- Persistir N frames (`CONFIRM_FRAMES=3`) antes de confirmar
- Dedup espacial con `_same_person()` y `logged_boxes`
- Al confirmar: snapshot JPEG + fila en CSV + print + server notification

### Archivos de Salida

```
outputs/detections/
├── detections_log.csv           # timestamp, victim_id, snapshot
├── victima_42_20260718_153045.jpg
└── ...
```

### Poda de Memoria

Cada 300 frames (~10s a 30fps), limpiar IDs no vistos en 900 frames (~30s).
Evita memory leak de `victim_seen` y `victim_last_frame`.

## Notificaciones al Server

Via `ServerNotifier` (hilo daemon, cola acotada maxsize=20, no bloqueante).
Envio por borde de subida (no cada frame):

| Evento | tipo | Cuando |
|---|---|---|
| Victima confirmada | `victima_confirmada` | Evidencia generada |
| Caida detectada | `caida_detectada` | Transicion a alerta |
| Caida critica | `caida_critica` | Transicion a critica (>5s suelo) |
| Persona bajo escombros | `persona_bajo_escombros` | Transicion de 0 a >0 rubble victims |
| Caida en escombros | `caida_en_escombros` | Transicion de 0 a >0 fall+rubble |

## CLI — Argumentos

```bash
venv\Scripts\python.exe ukucha_detector.py [opciones]
```

| Argumento | Default | Descripcion |
|---|---|---|
| `--cam N` | 0 | Indice de camara |
| `--conf-victim F` | 0.25 | Umbral personas/bodyparts (recall) |
| `--conf-epp F` | 0.30 | Umbral EPP rescatista (precision) |
| `--conf-env F` | 0.35 | Umbral DRespNeT |
| `--env-every N` | 5 | DRespNeT cada N frames |
| `--route-frac F` | 0.35 | Distancia max victima-acceso (fraccion diagonal) |
| `--show-all-epp` | False | Mostrar EPP menor (guantes, gafas...) |
| `--no-fall` | False | Desactivar capa de caidas |
| `--no-epp` | False | Desactivar capa de EPP |
| `--no-rescue` | False | Desactivar capa de entorno |
| `--server-url URL` | None | URL de server.py para notificaciones |

Validacion: todos los floats se clampean a [0.0, 1.0], env-every a min 1.

## Jerarquia Visual de Alertas

1. **Rojo parpadeante (4Hz)** — EMERGENCIA / PERSONA EN EL SUELO (>5s)
2. **Rojo** — CAIDA DETECTADA
3. **Magenta parpadeante (3Hz)** — PERSONA BAJO ESCOMBROS
4. **Ambar fijo** — INDICIO DE PERSONA (bodyparts sin rubble)
5. **Teal** — ZONA DE ESCOMBROS (informativo)
6. **Rojo oscuro + X** — ACCESO BLOQUEADO

### HUD (3-4 lineas top-left)

```
FPS: 25.3                                              (verde)
VICTIMAS: 2 (unicas conf.: 1)  RESCATISTAS: 0  EPP: 0 (rojo si hay victimas)
ENTORNO: 4  RUTAS: 1  BAJO ESCOMBROS: 1  BLOQUEADOS: 2 (magenta/cyan/gris)
INDICIO DE PERSONA - manos detectada(s)                 (ambar, solo si hay bodyparts)
```

## Stack de Software

```
Python 3.12 (venv local: venv\Scripts\python.exe)
ultralytics==8.2.81           # YOLOv8
mediapipe==0.10.14            # Pose estimation
opencv-contrib-python==4.11.0.86
fastapi==0.139.2              # API server
torch==2.6.0+cu124            # CUDA 12.4 (RTX 4050 Laptop, 6GB VRAM)
lap==0.5.13                   # ByteTrack tracking
numpy==1.26.4                 # Pinneado (ultralytics <2.0.0 requiere <2.x)
```

VRAM estimada: yolov8n ~6MB + yolo8m ~100MB + yolov8s-seg ~45MB + MediaPipe CPU = ~200MB total.

## Hardware — Robot Autonomo (ESP32-S3)

### Componentes

| Componente | Cantidad | Funcion |
|---|---|---|
| ESP32-S3 | 2 | Microcontroladores (control + percepcion) |
| GPS Ublox NEO-M8N | 1 | Posicionamiento |
| Driver TB6612FNG | 2 | Control de 4 motores DC |
| Motoreductores | 4 | Traccion 4WD |
| TOF VL53L0X | 1 | Distancia/obstaculos (0-2m) |
| Sensor polvo | 1 | Particulas PM2.5 |
| MQ-2 | 1 | Gas combustible/humo |
| MQ-135 | 1 | CO2, NH3, calidad aire |
| Camara OV7670 | 1 | Vision del robot |
| WS2812B | 1 | LEDs indicadores |
| INMP441 | 2 | Microfonos I2S (pendiente) |

### Distribucion ESP32s

```
ESP32 #1 — CONTROL: TB6612FNG x2, GPS, VL53L0X, polvo, MQ-2, MQ-135, WS2812B
ESP32 #2 — PERCEPCION: OV7670, INMP441 x2, WiFi → server FastAPI
```

### Protocolo Robot → Server

```
POST /api/telemetria   → sensores, GPS, alertas
POST /api/frame        → imagen JPEG del robot
POST /api/deteccion    → eventos de deteccion (desde ukucha_detector.py)
GET  /api/detecciones  → historial de detecciones
```

### Limites de Gas (D.S. 024-2016-EM Peru)

| Gas | TWA | STEL | Sensor |
|---|---|---|---|
| CO | 25 ppm | 50 ppm | MQ-2 |
| NO2 | 3 ppm | 5 ppm | MQ-135 |
| CO2 | 5000 ppm | 30000 ppm | MQ-135 |
| H2S | 10 ppm | 15 ppm | MQ-2 |

## Convenciones del Proyecto

- Entorno virtual: SIEMPRE `venv\Scripts\python.exe` (Windows), nunca python global
- Codigo fuente: ingles (variables, funciones, comentarios)
- UI labels en pantalla: espanol
- Commits: conventional commits en espanol, sin Co-Authored-By (ver `commits.md`)
- Cada detector = modulo standalone + clase reusable
- Separar infer_frame (limpio, inferencia) de canvas (anotaciones)
- Pesos del modelo en `models/`, listados en `.gitignore`
