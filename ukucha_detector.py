"""
ukucha_detector.py — Pipeline unificado UKUCHA: 1 camara, 3 detectores.

Combina en un solo frame:
  1. FallDetector   (detectors/fall_detector.py)  — caidas / posturas (YOLOv8n + MediaPipe Pose)
  2. EppDetector     (detectors/epp_detector.py)   — EPP + victima/rescatista (yolo8m.pt, SH17)
  3. RescueDetector  (detectors/rescue_detector.py) — entorno/escombros/accesos (DRespNeT best.pt)

Cada detector es independiente y standalone (ver su propio __main__).
Este archivo es la capa de orquestacion + fusion (ruta de rescate
victima -> acceso transitable mas cercano).

Optimizacion de costo GPU: DRespNeT (segmentacion, el mas caro) se corre
cada --env-every frames; fall + EPP corren cada frame.

Uso:
    venv\\Scripts\\python.exe ukucha_detector.py
    venv\\Scripts\\python.exe ukucha_detector.py --cam 1 --env-every 3
Salir: 'q'.
"""
import argparse
import csv
import queue
import threading
import time
from datetime import datetime
from math import hypot
from pathlib import Path

import cv2
import requests

from detectors.fall_detector import FallDetector
from detectors.epp_detector import EppDetector, CONF_VICTIM_DEFAULT, CONF_EPP_DEFAULT
from detectors.rescue_detector import RescueDetector, CONF_ENV_DEFAULT

COL_ROUTE = (0, 255, 255)

# Evidencia de victimas confirmadas (snapshot + registro CSV)
DET_DIR = Path(__file__).resolve().parent / "outputs" / "detections"
CONFIRM_FRAMES = 3  # frames que una victima debe persistir para registrarse
DEDUP_IOU = 0.3     # IoU minimo para considerar que dos bboxes son la misma persona


class ServerNotifier:
    """
    Envia eventos de deteccion a server.py (POST /api/deteccion) sin
    bloquear el loop de video. Corre en un hilo daemon aparte con una cola
    acotada (maxsize=20): si el server esta caido, lento, o no esta
    corriendo, los eventos simplemente se descartan — NUNCA se traba ni
    se propaga una excepcion hacia el loop principal de captura/deteccion.
    Deshabilitado por defecto (opt-in via --server-url).
    """

    def __init__(self, base_url, timeout=1.5):
        self.enabled = bool(base_url)
        self.timeout = timeout
        self._warned = False
        if self.enabled:
            self.url = f"{base_url.rstrip('/')}/api/deteccion"
            self._q = queue.Queue(maxsize=20)
            self._thread = threading.Thread(target=self._worker, daemon=True)
            self._thread.start()

    def send(self, event: dict):
        if not self.enabled:
            return
        try:
            self._q.put_nowait(event)
        except queue.Full:
            pass  # server lento: se descarta el evento, no se acumula lag

    def _worker(self):
        while True:
            event = self._q.get()
            try:
                requests.post(self.url, json=event, timeout=self.timeout)
            except requests.exceptions.RequestException as e:
                if not self._warned:
                    print(f"[server] No se pudo enviar evento a {self.url}: {e}")
                    print("[server] (¿server.py no esta corriendo? se silencian avisos futuros)")
                    self._warned = True


class WebcamStream:
    """Captura en hilo aparte para eliminar el lag."""

    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            print(f"Error: No se pudo acceder a la camara con indice: {src}")
            self.running = False
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.ret, self.frame = self.cap.read()
        self._lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self._lock:
                    self.ret = ret
                    self.frame = frame
            time.sleep(0.005)

    def read(self):
        with self._lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def stop(self):
        self.running = False
        self.cap.release()


def pick_device():
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _center(xyxy):
    x1, y1, x2, y2 = xyxy
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _iou(a, b):
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _inside_box(pt, box):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def link_victims_access(frame, victims, accesses, max_dist):
    """Dibuja la ruta de rescate desde cada victima al acceso transitable mas cercano."""
    n_links = 0
    for _, vbox in victims:
        vc = _center(vbox)
        best, best_d = None, 1e12
        for _, abox in accesses:
            ac = _center(abox)
            if _inside_box(ac, vbox):
                continue
            d = hypot(vc[0] - ac[0], vc[1] - ac[1])
            if d < best_d:
                best_d, best = d, abox
        if best is not None and best_d <= max_dist:
            ac = _center(best)
            cv2.line(frame, (int(vc[0]), int(vc[1])), (int(ac[0]), int(ac[1])), COL_ROUTE, 2)
            cv2.putText(frame, "RUTA DE RESCATE",
                        (int((vc[0] + ac[0]) / 2) - 60, int((vc[1] + ac[1]) / 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL_ROUTE, 2)
            n_links += 1
    return n_links


def banner(frame, text, y, color=(255, 255, 255)):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(frame, (5, y - th - 6), (15 + tw, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cam", type=int, default=0)
    parser.add_argument("--conf-victim", type=float, default=CONF_VICTIM_DEFAULT)
    parser.add_argument("--conf-epp", type=float, default=CONF_EPP_DEFAULT)
    parser.add_argument("--conf-env", type=float, default=CONF_ENV_DEFAULT)
    parser.add_argument("--env-every", type=int, default=5,
                        help="correr DRespNeT 1 de cada N frames (mas alto = mas FPS)")
    parser.add_argument("--route-frac", type=float, default=0.35,
                        help="distancia max victima-acceso, como fraccion de la diagonal")
    parser.add_argument("--show-all-epp", action="store_true")
    parser.add_argument("--no-fall", action="store_true", help="desactivar capa de caidas")
    parser.add_argument("--no-epp", action="store_true", help="desactivar capa de EPP")
    parser.add_argument("--no-rescue", action="store_true", help="desactivar capa de entorno/escombros")
    parser.add_argument("--server-url", type=str, default=None,
                        help="URL base de server.py (ej: http://localhost:8000) para enviar "
                             "eventos de deteccion. Si se omite, no se envia nada (default).")
    args = parser.parse_args()

    args.conf_victim = max(0.0, min(1.0, args.conf_victim))
    args.conf_epp = max(0.0, min(1.0, args.conf_epp))
    args.conf_env = max(0.0, min(1.0, args.conf_env))
    args.route_frac = max(0.0, min(1.0, args.route_frac))
    args.env_every = max(1, args.env_every)

    if args.no_fall and args.no_epp and args.no_rescue:
        print("ADVERTENCIA: todos los detectores estan desactivados "
              "(--no-fall --no-epp --no-rescue). Solo se mostrara la camara.")

    device = pick_device()
    print(f"Dispositivo: {'cuda:0' if device == 0 else device}")

    models_dir = Path(__file__).resolve().parent / "models"
    required_models = []
    if not args.no_fall:
        required_models.append(("yolov8n.pt", "fall detector"))
    if not args.no_epp:
        required_models.append(("epp_yolo8m.pt", "EPP detector"))
    if not args.no_rescue:
        required_models.append(("drespnet_best.pt", "rescue detector"))
    for fname, desc in required_models:
        if not (models_dir / fname).exists():
            print(f"ERROR: no se encontro models/{fname} (requerido por {desc}).")
            print(f"  Colocar el archivo en: {models_dir / fname}")
            return

    notifier = ServerNotifier(args.server_url)
    if notifier.enabled:
        print(f"Eventos de deteccion -> {notifier.url}")

    DET_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DET_DIR / "detections_log.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["timestamp", "victim_id", "snapshot"])

    fall_detector = None if args.no_fall else FallDetector(device=device)
    epp_detector = None if args.no_epp else EppDetector(device=device)
    rescue_detector = None if args.no_rescue else RescueDetector(device=device)

    cam = WebcamStream(src=args.cam)
    if not cam.running:
        return

    window_name = "UKUCHA - Deteccion Integral (caidas + EPP + rescate)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    prev_time = time.time()
    frame_idx = 0
    last_env_result = None
    victim_seen = {}    # track_id (EPP) -> frames consecutivos visto
    logged_ids = set()  # track_id ya registrados con snapshot+CSV
    logged_boxes = {}   # track_id -> ultimo bbox conocido (para dedup espacial)
    victim_last_frame = {}  # track_id -> ultimo frame_idx donde se vio
    PRUNE_INTERVAL = 300    # podar cada N frames (~10s a 30fps)
    PRUNE_STALE = 900       # borrar IDs no vistos en N frames (~30s)
    prev_alerta_caida = False
    prev_critica_caida = False

    print("\nListo. Presiona 'q' para salir.")
    print(f"Evidencia -> {DET_DIR}")

    try:
        while True:
            ret, frame = cam.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            frame_idx += 1
            h, w = frame.shape[:2]
            diag = hypot(w, h)
            now = time.monotonic()

            # Copia LIMPIA del frame de camara: se usa SOLO para inferencia en
            # los 3 modelos. 'frame' es el canvas que acumula las anotaciones
            # y es lo que finalmente se muestra. Si se infiere sobre un frame
            # ya dibujado (cajas/texto de un detector anterior), el modelo
            # siguiente interpreta esos pixeles como si fueran parte real de
            # la escena — degrada deteccion en cadena. Por eso cada detector
            # recibe infer_frame para inferir y frame (canvas) para dibujar.
            infer_frame = frame.copy()

            hay_alerta_caida = False
            hay_critica_caida = False
            victims, n_rescuer, n_epp = [], 0, 0
            accesses = []
            n_env = 0

            # 1) Caidas — infiere sobre infer_frame, dibuja sobre frame (canvas)
            if fall_detector is not None:
                info_fall = fall_detector.process(infer_frame, now, mostrar_landmarks=True,
                                                   device=device, canvas=frame)
                hay_alerta_caida = info_fall["hay_alerta"]
                hay_critica_caida = info_fall["hay_critica"]

            # 2) Entorno/escombros (DRespNeT) — infiere sobre infer_frame,
            #    cada N frames (el mas costoso); fusiona sobre frame (canvas)
            #
            # IMPORTANTE: el overlay (plot) solo se dibuja en el MISMO frame
            # donde se acaba de recalcular. Si se reusaran las cajas de
            # last_env_result sobre el frame actual en frames "salteados",
            # quedarian dibujadas en la posicion de hace N frames — si la
            # camara o la escena se movio, se ve una caja de "escombro" o
            # "acceso" en un lugar donde ya no hay nada, engañoso para un
            # sistema de seguridad. Las posiciones (accesses/n_env) para la
            # logica de ruta de rescate SI se reusan entre recalculos (el
            # entorno fisico no cambia tan rapido), solo el DIBUJO no.
            if rescue_detector is not None:
                recompute_env = (args.env_every <= 1
                                 or frame_idx % args.env_every == 0
                                 or last_env_result is None)
                if recompute_env:
                    last_env_result = rescue_detector.process(infer_frame, conf_env=args.conf_env)
                    if last_env_result is not None:
                        frame[:] = last_env_result.plot(img=frame)
                if last_env_result is not None:
                    accesses = rescue_detector.extract_access(last_env_result, conf_env=args.conf_env)
                    n_env = rescue_detector.count_detections(last_env_result)

            # 3) EPP + victima/rescatista — infiere sobre infer_frame, dibuja sobre frame (canvas)
            if epp_detector is not None:
                info_epp = epp_detector.process(
                    infer_frame, conf_victim=args.conf_victim, conf_epp=args.conf_epp,
                    show_all_epp=args.show_all_epp, canvas=frame,
                )
                victims = info_epp["victims"]
                n_rescuer = info_epp["n_rescuer"]
                n_epp = info_epp["n_epp"]

            # Fusion: ruta de rescate victima -> acceso transitable
            n_routes = 0
            if victims and accesses:
                n_routes = link_victims_access(frame, victims, accesses, args.route_frac * diag)

            # EVIDENCIA: confirmar y registrar victimas nuevas (requiere track_id
            # del EPP detector; victimas sin id estable -detecciones sueltas de
            # una sola vez- no se confirman para evitar falsos positivos)
            for tid, vbox in victims:
                if tid is None:
                    continue
                victim_seen[tid] = victim_seen.get(tid, 0) + 1
                victim_last_frame[tid] = frame_idx
                if victim_seen[tid] == CONFIRM_FRAMES and tid not in logged_ids:
                    already = any(_iou(vbox, lb) >= DEDUP_IOU
                                  for lb in logged_boxes.values())
                    if already:
                        logged_ids.add(tid)
                        continue
                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    snap = DET_DIR / f"victima_{tid}_{ts}.jpg"
                    if not cv2.imwrite(str(snap), frame):
                        print(f"[EVIDENCIA] ADVERTENCIA: no se pudo guardar {snap.name}")
                    with open(csv_path, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([ts, tid, snap.name])
                    logged_ids.add(tid)
                    logged_boxes[tid] = vbox
                    print(f"[EVIDENCIA] Victima #{tid} confirmada -> {snap.name}")
                    notifier.send({"tipo": "victima_confirmada", "victim_id": tid,
                                   "snapshot": snap.name})
                elif tid in logged_boxes:
                    logged_boxes[tid] = vbox

            # Notificar al server SOLO en transiciones (borde de subida), no
            # cada frame — evita spam si el estado se mantiene por segundos
            if hay_critica_caida and not prev_critica_caida:
                notifier.send({"tipo": "caida_critica",
                               "detalle": "persona en el suelo por tiempo prolongado"})
            elif hay_alerta_caida and not prev_alerta_caida:
                notifier.send({"tipo": "caida_detectada"})
            prev_alerta_caida, prev_critica_caida = hay_alerta_caida, hay_critica_caida

            if frame_idx % PRUNE_INTERVAL == 0:
                stale = [t for t, f in victim_last_frame.items()
                         if frame_idx - f > PRUNE_STALE and t not in logged_ids]
                for t in stale:
                    victim_seen.pop(t, None)
                    victim_last_frame.pop(t, None)

            # HUD
            now_wall = time.time()
            fps = 1.0 / max(now_wall - prev_time, 1e-6)
            prev_time = now_wall
            banner(frame, f"FPS: {fps:.1f}", 28, (0, 255, 0))
            if epp_detector is not None:
                banner(frame, f"VICTIMAS: {len(victims)} (unicas conf.: {len(logged_ids)})  "
                              f"RESCATISTAS: {n_rescuer}  EPP: {n_epp}",
                       56, (0, 0, 255) if victims else (200, 200, 200))
            if rescue_detector is not None:
                banner(frame, f"ENTORNO: {n_env}  RUTAS: {n_routes}", 84,
                       COL_ROUTE if n_routes else (200, 200, 200))

            if hay_critica_caida:
                blink = int(now * 4) % 2 == 0
                if blink:
                    cv2.putText(frame, "!! EMERGENCIA !!", (30, h - 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
                    cv2.putText(frame, "PERSONA EN EL SUELO", (30, h - 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            elif hay_alerta_caida:
                cv2.putText(frame, "!! CAIDA DETECTADA !!", (30, h - 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

            cv2.putText(frame, "UKUCHA | 'q' salir", (10, h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\nInterrumpido manualmente.")
    finally:
        print("Liberando recursos...")
        cam.stop()
        if fall_detector is not None:
            fall_detector.close()
        cv2.destroyAllWindows()
        print("Finalizado.")


if __name__ == "__main__":
    main()
