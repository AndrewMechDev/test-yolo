# UKUCHA Fall Detector

## Stack

- Python 3.12 con venv local (`venv/`)
- YOLOv8 (ultralytics) para deteccion de personas
- MediaPipe Pose para estimacion de postura (2D + 3D world landmarks)
- OpenCV para captura y visualizacion
- FastAPI (server.py) para telemetria ESP32-CAM

## Ejecutar

```bash
venv\Scripts\python.exe webcam_fall.py
```

## Estructura

- `webcam_fall.py` — detector principal con sistema multi-senal
- `server.py` — backend FastAPI para telemetria de gases y frames
- `requirements.txt` — dependencias pinneadas

## Convenciones

- Commits: ver `.claude/skills/commits.md`
- Entorno virtual: SIEMPRE usar `venv\Scripts\python.exe`, nunca python global
- Codigo fuente en ingles (variables, funciones, comentarios)
- Interfaz de usuario (labels en pantalla) en español
