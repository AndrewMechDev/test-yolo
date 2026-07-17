# Skill: UKUCHA EPP Detector — Clasificacion Victima/Rescatista

## Objetivo

Detectar personas en camara y clasificarlas segun si llevan Equipo de
Proteccion Personal (EPP) puesto: **VICTIMA** (sin EPP, o solo una
parte del cuerpo aislada visible) vs **RESCATISTA** (con casco/chaleco/
traje de proteccion encima). Ademas reporta items de EPP individuales
detectados en escena.

Este documento permite regenerar `detectors/epp_detector.py` desde cero
si el archivo se pierde, sin ver el codigo original.

## Modelo

- Pesos: `models/epp_yolo8m.pt` (YOLOv8m)
- Dataset de entrenamiento: SH17 (17 clases), entrenado por el equipo
  fuera de este repo (no hay dataset local — el modelo ya viene entrenado)
- Clases del modelo (`model.names`):
  `person, ear, ear-mufs, face, face-guard, face-mask, foot, tool,
  glasses, gloves, helmet, hands, head, medical-suit, shoes,
  safety-suit, safety-vest`
- Clases que realmente funcionan bien en la practica (segun pruebas del
  equipo): `helmet`, `ear-mufs` (orejeras), `gloves`, `safety-vest`.
  Las demas (glasses, shoes, face-mask, etc.) son menos confiables —
  no descalificar el sistema si fallan, priorizar las 4 fuertes.

## Categorias de clasificacion

```python
PERSON_CLASS = "person"
BODYPART = {"head", "face", "hands", "foot"}          # partes aisladas -> posible victima
RESCUER_SIGNAL = {"helmet", "safety-vest", "safety-suit", "medical-suit"}  # EPP fuerte
EQUIP_OTHER = {"gloves", "face-mask", "face-guard", "glasses", "shoes", "ear-mufs", "tool"}  # EPP menor
```

## Algoritmo de clasificacion (`analyze_people`)

1. Correr YOLO en modo `track()` (no `predict()`) para obtener IDs
   estables entre frames — usar `tracker="bytetrack.yaml"`, `persist=True`.
   Requiere el paquete `lap` instalado (`pip install lap`).
2. Separar detecciones en 3 grupos por nombre de clase y umbral de
   confianza:
   - `persons`: clase `person` con `conf >= conf_victim` (umbral BAJO,
     ~0.25 — prioriza recall, no perder ninguna persona)
   - `parts`: clases en `BODYPART` con `conf >= conf_victim`
   - `equip`: clases en `RESCUER_SIGNAL` (o tambien `EQUIP_OTHER` si
     `show_all_epp=True`) con `conf >= conf_epp` (umbral ALTO, ~0.45 —
     prioriza precision, evitar ruido de falsos EPP)
3. Para cada persona: si el centro de algun EPP "fuerte" (`RESCUER_SIGNAL`)
   cae DENTRO de su bounding box → **RESCATISTA** (verde). Si no →
   **VICTIMA** (rojo).
4. Para cada parte de cuerpo aislada (fuera de CUALQUIER bbox de persona)
   → tambien cuenta como posible **VICTIMA** (persona parcialmente
   visible bajo escombros, por ejemplo una mano asomando).
5. Dibujar todo: victimas en rojo, rescatistas en verde, EPP individual
   en naranja con su nombre + confianza.

## Umbrales por defecto

| Parametro | Default | Razon |
|---|---|---|
| `conf_victim` | 0.25 | bajo = mas recall detectando personas/partes |
| `conf_epp` | 0.45 | alto = menos ruido de EPP mal detectado |
| `show_all_epp` | False | por defecto solo se dibuja EPP "fuerte" (RESCUER_SIGNAL) |

## Bugs a evitar

- **NO usar `predict()` para tracking en vivo** — pierde el ID entre
  frames, rompe conteo de "victimas unicas". Usar `track(persist=True)`.
- **NO usar el mismo umbral para persona y EPP** — si se usa el umbral
  alto para personas, se pierden victimas parcialmente visibles
  (recall bajo). Si se usa el umbral bajo para EPP, aparecen falsos
  cascos/chalecos todo el tiempo (precision baja).
- **Si `import lap` falla con `ModuleNotFoundError`**: el paquete debe
  instalarse explicitamente en el venv del proyecto
  (`venv\Scripts\python.exe -m pip install lap`). El auto-update de
  ultralytics puede instalarlo en el Python de sistema equivocado en
  vez del venv si hay mas de un Python en el PATH — verificar con
  `pip show lap` DENTRO del venv activo.
- **Partes de cuerpo dentro de una persona ya detectada no cuentan
  aparte** — evita doble conteo de la misma victima (chequear
  `inside(centro_parte, bbox_persona)` antes de agregarla a `victims`).

## Interfaz esperada (`EppDetector`)

```python
class EppDetector:
    def __init__(self, model_path="models/epp_yolo8m.pt", device=None): ...
    def process(self, frame, conf_victim=0.25, conf_epp=0.45,
                show_all_epp=False, track=True) -> dict:
        # dibuja sobre frame in-place
        # retorna {"victims": [(track_id, bbox), ...], "n_rescuer": int, "n_epp": int}
```

## Verificacion

1. Correr `python detectors/epp_detector.py` standalone con webcam.
2. Con una persona sin nada puesto → debe marcar VICTIMA (rojo).
3. Con casco puesto → debe marcar RESCATISTA (verde) sobre esa persona.
4. Confirmar que los IDs de tracking (`#N`) no cambian frame a frame
   para la misma persona mientras se mueve.

## References

- Script de referencia original: `run_ukucha_dual.py` (funcion `analyze_people`)
  del repo del compañero (Anderbstz/data), adaptado a modulo standalone aqui.
- Skill relacionada: `ukucha/rescue-detector.md`, `ukucha/fall-detector.md`
