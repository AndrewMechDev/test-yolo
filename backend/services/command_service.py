"""CommandService: valida comandos entrantes del panel web, determina el
target_node correcto por tipo de comando (el panel no necesita conocer la
topologia de hardware), asigna un cmd_id incremental, y trackea si llega
confirmacion (CmdAckPacket) dentro de un timeout -- util para depurar
fallos de ESP-NOW en el canal de bajada.
"""
from __future__ import annotations

import itertools
import logging
import threading
from typing import Callable, Dict, Type

from pydantic import BaseModel, ValidationError

from backend.schemas.downlink import DownlinkCommand

logger = logging.getLogger(__name__)

SendFn = Callable[[DownlinkCommand], None]

_ACK_TIMEOUT_S = 3.0


class SetMotorsParams(BaseModel):
    m1: int
    m2: int
    m3: int
    m4: int


class SetLedsParams(BaseModel):
    pattern: str


class CameraRestartParams(BaseModel):
    pass


_COMMAND_TARGET_NODE: Dict[str, str] = {
    "set_motors": "esp32_s3_no2",
    "set_leds": "esp32_s3_no2",
    "camera_restart": "esp32_s3_no1",
}

_COMMAND_PARAM_SCHEMA: Dict[str, Type[BaseModel]] = {
    "set_motors": SetMotorsParams,
    "set_leds": SetLedsParams,
    "camera_restart": CameraRestartParams,
}


class CommandService:
    def __init__(self, send_fn: SendFn, ack_timeout_s: float = _ACK_TIMEOUT_S):
        self._send_fn = send_fn
        self._ack_timeout_s = ack_timeout_s
        self._cmd_id_counter = itertools.count(1)
        self._pending: Dict[int, threading.Timer] = {}
        self._lock = threading.Lock()

    def dispatch(self, command: str, params: dict) -> DownlinkCommand:
        target_node = _COMMAND_TARGET_NODE.get(command)
        schema = _COMMAND_PARAM_SCHEMA.get(command)
        if target_node is None or schema is None:
            raise ValueError(f"Comando desconocido: {command!r}")
        try:
            validated = schema.model_validate(params)
        except ValidationError as e:
            raise ValueError(f"Parametros invalidos para {command!r}: {e}") from e

        cmd_id = next(self._cmd_id_counter)
        cmd = DownlinkCommand(
            target_node=target_node, cmd_id=cmd_id, command=command,
            params=validated.model_dump(),
        )
        self._register_pending(cmd_id, command)
        self._send_fn(cmd)
        return cmd

    def on_ack(self, cmd_id: int, status: str) -> None:
        with self._lock:
            timer = self._pending.pop(cmd_id, None)
        if timer is not None:
            timer.cancel()
            logger.info("cmd_id=%d confirmado (status=%s)", cmd_id, status)
        else:
            logger.warning(
                "cmd_id=%d recibio ack pero ya no estaba pendiente (timeout previo o duplicado)",
                cmd_id,
            )

    def _register_pending(self, cmd_id: int, command: str) -> None:
        timer = threading.Timer(self._ack_timeout_s, self._on_timeout, args=(cmd_id, command))
        timer.daemon = True
        with self._lock:
            self._pending[cmd_id] = timer
        timer.start()

    def _on_timeout(self, cmd_id: int, command: str) -> None:
        with self._lock:
            still_pending = self._pending.pop(cmd_id, None) is not None
        if still_pending:
            logger.warning(
                "cmd_id=%d (%s) SIN CONFIRMACION tras %.1fs -- posible falla ESP-NOW",
                cmd_id, command, self._ack_timeout_s,
            )
