# Skill: UKUCHA Rescue Detector — Entorno de Escombros y Accesos

## Objetivo

Detectar el entorno de una zona de desastre/rescate: nivel de escombros
(rubble/debris) y accesos transitables o bloqueados (puertas/ventanas).
Se usa en conjunto con el EPP detector para trazar una "ruta de rescate"
desde cada victima hacia el acceso seguro mas cercano.

Este documento permite regenerar `detectors/rescue_detector.py` desde
cero si el archivo se pierde, sin ver el codigo original.

## Modelo

- Pesos: `models/drespnet_best.pt` (YOLOv8s-seg, segmentacion — no solo
  bounding boxes)
- Base: fine-tuning de `yolov8s-seg.pt` sobre DRespNeT filtrado a 11
  clases, entrenado por el equipo (Anderbstz/data) fuera de este repo
- Dataset origen: DRespNeT (Cranfield University, CC BY 4.0),
  https://arxiv.org/abs/2508.16016 — **imagenes AEREAS (dron/UAV)**

## Clases del modelo (11, IDs 0-10)

| ID | Clase | Significado |
|---|---|---|
| 0 | `civilian_visible` | civil visible individual |
| 1 | `group_of_civilians` | grupo de civiles |
| 2 | `rescue_team` | equipo de rescate |
| 3 | `rubble` | escombros generales |
| 4 | `debris_heavy` | escombro pesado |
| 5 | `debris_light` | escombro liviano |
| 6 | `debris_moderate` | escombro moderado |
| 7 | `entry_door_accessible` | puerta transitable |
| 8 | `entry_door_blocked` | puerta bloqueada |
| 9 | `entry_window_accessible` | ventana transitable |
| 10 | `entry_window_blocked` | ventana bloqueada |

```python
ACCESS_CLASSES = {"entry_door_accessible", "entry_window_accessible"}
```
Solo estas 2 clases cuentan como "acceso" para la ruta de rescate; las
`*_blocked` se detectan/muestran pero NO se usan como destino de ruta.

## CAVEAT CRITICO — domain shift

El modelo fue entrenado con **imagenes aereas** (vista desde dron). El
robot/camara de UKUCHA es **terrestre/horizontal**. Esto genera un
domain shift real: rubble/debris/accesos se detectan con menos
confianza que en el paper original.

Metricas del modelo propio en su test set: **Box mAP@50 ~= 0.30,
Mask mAP@50 ~= 0.31** (comparado a 92.7% del paper con 28 clases y mas
datos). No prometer deteccion perfecta de escombros en demo — es una
limitacion conocida y documentada, no un bug a "arreglar" sin re-entrenar
con datos terrestres.

## Costo computacional

Es el detector mas caro de los 3 (segmentacion + mascaras). En el
pipeline unificado (`ukucha_detector.py`) se corre cada N frames
(parametro `--env-every`, default 5) en vez de cada frame, para no
tirar el FPS general. Fall detector y EPP detector si corren cada frame.

## Interfaz esperada (`RescueDetector`)

```python
class RescueDetector:
    def __init__(self, model_path="models/drespnet_best.pt", device=None): ...
    def process(self, frame, conf_env=0.35):
        # NO dibuja in-place (es modelo de segmentacion)
        # retorna el objeto `result` de ultralytics (o None)
    def extract_access(self, result, conf_env=0.35) -> list[tuple[str, list[float]]]:
        # retorna [(nombre_clase, [x1,y1,x2,y2]), ...] solo para ACCESS_CLASSES
    def count_detections(self, result) -> int
```

Para dibujar el resultado sobre un frame: usar `result.plot(img=frame)`
(fusiona mascaras/cajas sobre el frame ya anotado por otras capas, en
vez de generar un frame nuevo desde cero).

## Bugs a evitar

- **No confundir `predict()` con `track()`** — a diferencia del EPP
  detector, aca NO hace falta tracking de IDs (el entorno no "se mueve"
  frame a frame de forma relevante), usar `predict()` simple.
- **No correr cada frame sin necesidad** — es el cuello de botella de
  VRAM/FPS del pipeline. Respetar `env_every`.
- **No usar clases `*_blocked` como destino de ruta de rescate** — solo
  `entry_door_accessible` y `entry_window_accessible` son transitables.

## Verificacion

1. Correr `python detectors/rescue_detector.py` standalone con webcam.
2. Confirmar que imprime la advertencia de domain shift al iniciar.
3. Sobre imagenes de escombros reales (o `datasets/drespnet_ukucha/test/images/`
   si el dataset esta disponible), confirmar que produce alguna deteccion
   (aunque sea de baja confianza) — no debe crashear ni devolver `None`
   en `result` para una imagen valida.

## References

- Script de referencia original: `run_ukucha_dual.py` (funcion `extract_access`)
  del repo del compañero (Anderbstz/data), adaptado a modulo standalone aqui.
- Skill de entrenamiento original (repo del compañero):
  `ukucha-drespnet-training` — filtrado de clases, hiperparametros de entrenamiento
- Skill relacionada: `ukucha/epp-detector.md`, `ukucha/fall-detector.md`
- DRespNeT paper: https://arxiv.org/abs/2508.16016
