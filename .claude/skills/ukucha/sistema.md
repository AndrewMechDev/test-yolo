# Skill: UKUCHA — Sistema Integral de Seguridad Minera

## Objetivo

Sistema de seguridad para mineria que detecta caidas, EPPs faltantes, y personas
atrapadas bajo escombros. Combina vision por computadora (servidor/edge) con
hardware autonomo (robot ESP32-S3) para monitoreo en tiempo real en tuneles y
zonas de riesgo.

## Arquitectura General

```
┌─────────────────────────────────────────────────────────┐
│                    UKUCHA SYSTEM                        │
│                                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ Fall Detector │  │ EPP Detector │  │   Rescue     │  │
│  │  (webcam)     │  │  (webcam)    │  │  Detector    │  │
│  │              │  │              │  │ (escombros)  │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘  │
│         │                 │                 │          │
│         └────────┬────────┴────────┬────────┘          │
│                  │                 │                    │
│           ┌──────▼──────┐  ┌──────▼──────┐             │
│           │  Server     │  │  Dashboard  │             │
│           │  (FastAPI)  │  │  (frontend) │             │
│           └──────┬──────┘  └─────────────┘             │
│                  │                                      │
│           ┌──────▼──────────────────────┐               │
│           │  Robot Autonomo (ESP32-S3)  │               │
│           │  - Navegacion GPS           │               │
│           │  - Sensores de gas/polvo    │               │
│           │  - Camara OV7670            │               │
│           │  - Audio (INMP441)          │               │
│           └─────────────────────────────┘               │
└─────────────────────────────────────────────────────────┘
```

## Modulos de Vision

### 1. Fall Detector (IMPLEMENTADO)

Skill: `ukucha/fall-detector.md`

Detecta caidas en tiempo real via webcam usando YOLOv8 + MediaPipe Pose.
Sistema de 5 senales ponderadas, maquina de 5 estados, tracking IoU.

### 2. EPP Detector (IMPLEMENTADO)

Skill: `ukucha/epp-detector.md`
Modulo: `detectors/epp_detector.py`

Detecta Equipo de Proteccion Personal y clasifica personas como
VICTIMA (sin EPP) o RESCATISTA (con EPP fuerte encima).

- Modelo: `models/epp_yolo8m.pt` (YOLOv8m, SH17, 17 clases)
- Tracking: ByteTrack (IDs estables entre frames)
- Umbral por categoria: bajo para personas (recall), alto para EPP (precision)

### 3. Rescue Detector (IMPLEMENTADO)

Skill: `ukucha/rescue-detector.md`
Modulo: `detectors/rescue_detector.py`

Detecta entorno de rescate: escombros, niveles de debris, y accesos
transitables/bloqueados (puertas/ventanas).

- Modelo: `models/drespnet_best.pt` (YOLOv8s-seg fine-tuneado en DRespNeT, 11 clases)
- Segmentacion (mascaras), no solo bounding boxes
- **Caveat conocido**: entrenado con imagenes AEREAS (dron). Con camara
  terrestre hay domain shift — menos confiable que en el paper original
  (Box mAP@50 ~= 0.30, Mask mAP@50 ~= 0.31 en test)

### 4. Pipeline Unificado (IMPLEMENTADO)

Modulo: `ukucha_detector.py` — orquesta los 3 detectores sobre una sola
camara: caidas + EPP corren cada frame, DRespNeT (el mas costoso, con
segmentacion) corre cada N frames configurable (`--env-every`).
Fusiona ademas una "ruta de rescate": linea desde cada victima detectada
al acceso transitable mas cercano (si estan a distancia razonable).

## Stack de Software

### Servidor / Vision (Python)

```
Python 3.12 (venv local)
ultralytics==8.2.81           # YOLOv8
mediapipe==0.10.14            # Pose estimation
opencv-contrib-python==4.11.0.86
fastapi==0.139.2              # API server
torch==2.6.0+cu124            # Backend ML — CUDA 12.4 (RTX 4050)
lap==0.5.13                   # ByteTrack (tracking del EPP detector)
numpy==1.26.4
```

### Robot (C/C++ - Arduino/PlatformIO)

```
ESP32-S3 (2 unidades)
  - ESP32 #1: Control de motores + navegacion + sensores
  - ESP32 #2: Camara OV7670 + audio + comunicacion WiFi
Framework: Arduino o ESP-IDF
Comunicacion: WiFi (HTTP/WebSocket al servidor FastAPI)
```

## Hardware — Robot Autonomo

### Componentes Actuales

| Componente | Cantidad | Funcion |
|-----------|----------|---------|
| ESP32-S3 | 2 | Microcontroladores principales |
| GPS Ublox NEO-M8N | 1 | Posicionamiento en mina |
| Driver TB6612FNG | 2 | Control de motores DC |
| Motoreductores amarillos | 4 | Traccion (4WD) |
| Chasis 3D | 1 | Estructura impresa |
| TOF VL53L0X | 1 | Distancia/obstaculos (0-2m) |
| Sensor de polvo | 1 | Calidad de aire (particulas) |
| Sensor de gas MQ-2 | 1 | Gas combustible/humo |
| Sensor de gas MQ-135 | 1 | Calidad aire (CO2, NH3) |
| Camara OV7670 | 1 | Vision del robot |
| WS2812B 8 bits | 1 | Indicadores LED |
| Bateria 3S LiPo | 1 | Alimentacion |

### Componentes Faltantes

| Componente | Cantidad | Funcion |
|-----------|----------|---------|
| INMP441 | 2 | Microfonos digitales I2S (deteccion de audio) |
| LM2596 | 3 | Reguladores step-down (5V, 3.3V) |
| ILI9341 320x240 | 1 | Pantalla tactil (opcional) |

### Distribucion de ESP32s

```
ESP32 #1 — CONTROL
├── TB6612FNG x2 (4 motores)
├── GPS NEO-M8N (UART)
├── VL53L0X (I2C)
├── Sensor polvo (ADC)
├── MQ-2 (ADC)
├── MQ-135 (ADC)
├── WS2812B (GPIO)
└── LM2596 (alimentacion)

ESP32 #2 — PERCEPCION
├── OV7670 (paralelo/SPI)
├── INMP441 x2 (I2S)
├── ILI9341 (SPI) [opcional]
└── WiFi → servidor FastAPI
```

### Protocolo de Comunicacion Robot → Servidor

```
POST /api/telemetria
{
  "robot_id": "ukucha-01",
  "timestamp": "2026-07-17T15:30:00Z",
  "gps": {"lat": -12.0464, "lng": -77.0428, "alt": 4200},
  "sensores": {
    "gas_mq2": 245,
    "gas_mq135": 180,
    "polvo_pm25": 35.2,
    "distancia_tof": 0.85,
    "bateria_v": 11.4
  },
  "alertas": ["gas_alto", "polvo_elevado"]
}

POST /api/frame
Content-Type: multipart/form-data
- frame: imagen JPEG del OV7670
- robot_id: "ukucha-01"
```

### Limites de Gas (D.S. 024-2016-EM)

| Gas | Limite TWA | Limite STEL | Sensor |
|-----|-----------|-------------|--------|
| CO | 25 ppm | 50 ppm | MQ-2 |
| NO2 | 3 ppm | 5 ppm | MQ-135 |
| CO2 | 5000 ppm | 30000 ppm | MQ-135 |
| H2S | 10 ppm | 15 ppm | MQ-2 |

## Convenciones del Proyecto

- Entorno virtual: SIEMPRE `venv\Scripts\python.exe` (Windows)
- Codigo fuente: ingles (variables, funciones, comentarios)
- UI labels en pantalla: espanol
- Commits: conventional commits en espanol (ver `commits.md`)
- Un modulo de vision = un archivo Python principal
- Cada modulo debe funcionar standalone (ejecutable directo)

## Datasets Recomendados

### Para EPP Detection
- Roboflow: "Construction Safety" (~5000 imgs, helmets + vests)
- Roboflow: "PPE Detection" (~2000 imgs)
- Kaggle: "Safety Helmet Detection" (~10000 imgs)

### Para Rescue Detection
- COCO con clase "person" en contexto de escombros
- Custom dataset con augmentation (oclusiones parciales)
- Thermal images datasets (si hay camara termica)

### Para Fall Detection (complementario)
- UR Fall Detection Dataset (videos reales de caidas)
- Le2i Fall Detection Dataset
- Multiple Cameras Fall Dataset (MCFD)
