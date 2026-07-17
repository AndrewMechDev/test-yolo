"""
UKUCHA Fall Detector — Deteccion de caidas en tiempo real.
Usa YOLOv8 + MediaPipe Pose con un sistema de 4 senales:
  1. Angulo 3D del torso (world landmarks, inmune a perspectiva)
  2. Ratio de extension de piernas (3D, detecta sentado/acostado)
  3. Angulo 2D cabeza-tobillos (complementario)
  4. Aspect ratio del bounding box
"""
import os
os.environ["LC_ALL"] = "en_US.UTF-8"

import math
import cv2
import numpy as np
from collections import deque
from ultralytics import YOLO
import mediapipe as mp

# ──────────────────────────────────────────────
# CONFIGURACION
# ──────────────────────────────────────────────
FUENTE_VIDEO = 0
FRAMES_CONFIRMAR = 3
MOSTRAR_LANDMARKS = True
MODELO_YOLO = "yolov8n.pt"
MIN_VISIBILIDAD = 0.5
MIN_ALTO_BBOX = 80

UMBRAL_SCORE_CAIDO = 0.45
UMBRAL_SCORE_CAYENDO = 0.25
# ──────────────────────────────────────────────

print("Cargando modelo YOLO...")
model = YOLO(MODELO_YOLO)
print("YOLO cargado OK.")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

LM = mp_pose.PoseLandmark
historiales: dict[int, deque] = {}


# ── Indices de landmarks ──
_TORSO_LANDMARKS = [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER, LM.LEFT_HIP, LM.RIGHT_HIP]
_KNEE_LANDMARKS = [LM.LEFT_KNEE, LM.RIGHT_KNEE]
_ANKLE_LANDMARKS = [LM.LEFT_ANKLE, LM.RIGHT_ANKLE]


def _vis(landmarks, punto):
    return landmarks[punto.value].visibility > MIN_VISIBILIDAD


def _normalizar(valor, bajo, alto):
    """Normaliza valor a [0, 1] entre umbrales."""
    if valor <= bajo:
        return 0.0
    if valor >= alto:
        return 1.0
    return (valor - bajo) / (alto - bajo)


def _angulo_3d_vs_vertical(vec):
    """Angulo en grados entre un vector 3D y el eje vertical (Y+)."""
    vertical = np.array([0.0, 1.0, 0.0])
    norm = np.linalg.norm(vec)
    if norm < 1e-6:
        return 0.0
    cos_a = np.dot(vec, vertical) / norm
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def _angulo_2d(punto_bajo, punto_alto):
    """Angulo respecto a la vertical entre dos puntos 2D."""
    dy = punto_bajo[1] - punto_alto[1]
    dx = punto_bajo[0] - punto_alto[0]
    return abs(90 - np.degrees(math.atan2(dy, dx)))


def torso_visible(landmarks):
    return all(_vis(landmarks, p) for p in _TORSO_LANDMARKS)


def _promedio_3d(wl, puntos):
    """Promedio de coordenadas 3D de una lista de landmarks."""
    coords = np.array([[wl[p.value].x, wl[p.value].y, wl[p.value].z] for p in puntos])
    return coords.mean(axis=0)


def calcular_score_caida(landmarks, world_landmarks, w_p, h_p, alto_box, ancho_box):
    """
    Sistema de 4 senales con pesos dinamicos.
    Retorna (score, debug_dict).
    """
    wl = world_landmarks
    signals = {}
    weights = {}

    # ── Senal 1: Angulo 3D del torso (world landmarks) ──
    hombro_3d = _promedio_3d(wl, [LM.LEFT_SHOULDER, LM.RIGHT_SHOULDER])
    cadera_3d = _promedio_3d(wl, [LM.LEFT_HIP, LM.RIGHT_HIP])
    torso_vec = cadera_3d - hombro_3d
    angulo_torso_3d = _angulo_3d_vs_vertical(torso_vec)

    signals['torso3d'] = _normalizar(angulo_torso_3d, 15, 45)
    weights['torso3d'] = 0.25

    # ── Senal 2: Ratio de extension de piernas (3D) ──
    angulo_piernas = None
    rodillas_vis = any(_vis(landmarks, p) for p in _KNEE_LANDMARKS)

    if rodillas_vis:
        rodillas_visibles = [p for p in _KNEE_LANDMARKS if _vis(landmarks, p)]
        rodilla_3d = _promedio_3d(wl, rodillas_visibles)

        torso_h = abs(cadera_3d[1] - hombro_3d[1])
        caida_pierna = rodilla_3d[1] - cadera_3d[1]
        ratio_pierna = caida_pierna / max(torso_h, 0.01)

        if ratio_pierna > 0.7:
            signals['piernas'] = 0.0
        elif ratio_pierna < 0.15:
            signals['piernas'] = 1.0
        else:
            signals['piernas'] = 1.0 - (ratio_pierna - 0.15) / (0.7 - 0.15)

        angulo_piernas = ratio_pierna
        weights['piernas'] = 0.30

    # ── Senal 3: Angulo 2D cabeza-tobillos ──
    angulo_cuerpo_2d = None
    nariz = landmarks[LM.NOSE.value]
    tobillos_vis = [p for p in _ANKLE_LANDMARKS if _vis(landmarks, p)]

    if nariz.visibility > MIN_VISIBILIDAD and tobillos_vis:
        coords_tobillos = [
            (landmarks[p.value].x * w_p, landmarks[p.value].y * h_p)
            for p in tobillos_vis
        ]
        tobillo_centro = (
            sum(c[0] for c in coords_tobillos) / len(coords_tobillos),
            sum(c[1] for c in coords_tobillos) / len(coords_tobillos),
        )
        cabeza = (nariz.x * w_p, nariz.y * h_p)
        angulo_cuerpo_2d = _angulo_2d(tobillo_centro, cabeza)
        signals['cuerpo2d'] = _normalizar(angulo_cuerpo_2d, 25, 55)
        weights['cuerpo2d'] = 0.20

    # ── Senal 4: Aspect ratio del bounding box ──
    aspect = alto_box / max(ancho_box, 1)
    if aspect >= 1.5:
        signals['bbox'] = 0.0
    elif aspect <= 0.8:
        signals['bbox'] = 1.0
    else:
        signals['bbox'] = (1.5 - aspect) / (1.5 - 0.8)
    weights['bbox'] = 0.25

    # ── Score ponderado (pesos se normalizan al total disponible) ──
    total_peso = sum(weights.values())
    score = sum(signals[k] * weights[k] for k in signals) / total_peso

    debug = {
        'torso3d': angulo_torso_3d,
        'piernas': angulo_piernas,
        'cuerpo2d': angulo_cuerpo_2d,
        'aspect': aspect,
        'score': score,
        'signals': signals,
    }
    return score, debug


def clasificar_por_score(score):
    if score >= UMBRAL_SCORE_CAIDO:
        return "CAIDO", (0, 0, 255)
    elif score >= UMBRAL_SCORE_CAYENDO:
        return "CAYENDO", (0, 165, 255)
    else:
        return "DE PIE", (0, 255, 0)


def main():
    print(f"Abriendo fuente de video: {FUENTE_VIDEO}")
    cap = cv2.VideoCapture(FUENTE_VIDEO)

    if not cap.isOpened():
        print("=" * 50)
        print("ERROR: No se pudo abrir la camara/video.")
        print()
        print("Prueba estas soluciones:")
        print("  1. Si usas webcam, verifica que este conectada")
        print("  2. Cambia FUENTE_VIDEO = 1  (segunda camara)")
        print("  3. En laptops con Windows Hello (camara IR),")
        print("     la webcam real puede ser el indice 1 o 2")
        print("  4. Si usas video, verifica la ruta del archivo")
        print("=" * 50)
        return

    for _ in range(5):
        cap.read()

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_real = cap.get(cv2.CAP_PROP_FPS) or 30
    print(f"Video abierto: {ancho}x{alto} @ {fps_real:.0f} FPS")
    print("Presiona 'q' para salir.")
    print()

    with mp_pose.Pose(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if isinstance(FUENTE_VIDEO, str):
                    print("Video terminado.")
                else:
                    print("ERROR leyendo frame. Se desconecto la camara?")
                break

            resultados = model(frame, verbose=False)
            personas_en_frame: set[int] = set()

            for resultado in resultados:
                if resultado.boxes is None or len(resultado.boxes) == 0:
                    continue

                for idx_persona, (bbox, clase, conf) in enumerate(zip(
                    resultado.boxes.xyxy,
                    resultado.boxes.cls,
                    resultado.boxes.conf
                )):
                    if int(clase) != 0:
                        continue

                    x1, y1, x2, y2 = map(int, bbox)
                    ancho_box = x2 - x1
                    alto_box = y2 - y1

                    if alto_box < MIN_ALTO_BBOX or ancho_box < 20:
                        continue

                    personas_en_frame.add(idx_persona)

                    y1c = max(0, y1)
                    y2c = min(frame.shape[0], y2)
                    x1c = max(0, x1)
                    x2c = min(frame.shape[1], x2)
                    persona = frame[y1c:y2c, x1c:x2c]

                    if persona.size == 0:
                        continue

                    persona_rgb = cv2.cvtColor(persona, cv2.COLOR_BGR2RGB)

                    try:
                        pose_result = pose.process(persona_rgb)
                    except Exception as e:
                        print(f"Error en MediaPipe: {e}")
                        continue

                    if not pose_result.pose_landmarks:
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                        continue

                    lm = pose_result.pose_landmarks.landmark

                    if not torso_visible(lm):
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 1)
                        continue

                    if not pose_result.pose_world_landmarks:
                        continue

                    wl = pose_result.pose_world_landmarks.landmark
                    h_p, w_p = persona.shape[:2]

                    try:
                        score, dbg = calcular_score_caida(
                            lm, wl, w_p, h_p, alto_box, ancho_box
                        )
                    except (IndexError, AttributeError):
                        continue

                    estado, color = clasificar_por_score(score)

                    if idx_persona not in historiales:
                        historiales[idx_persona] = deque(maxlen=FRAMES_CONFIRMAR)
                    historiales[idx_persona].append(estado)

                    hist = historiales[idx_persona]
                    caida_confirmada = (
                        len(hist) == FRAMES_CONFIRMAR
                        and all(e in ("CAYENDO", "CAIDO") for e in hist)
                    )

                    if MOSTRAR_LANDMARKS:
                        mp_drawing.draw_landmarks(
                            persona, pose_result.pose_landmarks,
                            mp_pose.POSE_CONNECTIONS
                        )
                        frame[y1c:y2c, x1c:x2c] = persona

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    t3 = f"{dbg['torso3d']:.0f}"
                    lg = f"{dbg['piernas']:.2f}" if dbg['piernas'] is not None else "-"
                    label = f"{estado} T3D:{t3} LR:{lg} S:{score:.0%}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
                    cv2.putText(frame, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                    if caida_confirmada:
                        cv2.putText(frame, "!! CAIDA DETECTADA !!",
                                    (50, 80), cv2.FONT_HERSHEY_SIMPLEX,
                                    1.5, (0, 0, 255), 4)

            for k in list(historiales):
                if k not in personas_en_frame:
                    del historiales[k]

            cv2.putText(frame, "UKUCHA Fall Detector | 'q' para salir",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow("UKUCHA Fall Detector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Finalizado.")


if __name__ == "__main__":
    main()
