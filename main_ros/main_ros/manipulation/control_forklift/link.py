"""Acceso exclusivo al puerto serial de la Tang."""

from __future__ import annotations

import glob
import os
import time

import serial
from .protocol import IRReading, Parser, Position, Session, Status


DEFAULT_PORT = "/dev/serial/by-id/usb-SIPEED_JTAG_Debugger_FactoryAIOT_Pro-if01-port0"


# The Tang's USB debugger (Sipeed BL702 JTAG + UART): if01 is the UART. After a
# replug, or with another debugger, the by-id name can change: look for it.
PORT_GLOBS = (
    "/dev/serial/by-id/*SIPEED*if01*",
    "/dev/serial/by-id/*Sipeed*if01*",
    "/dev/serial/by-id/*FactoryAIOT*if01*",
    "/dev/serial/by-id/*JTAG_Debugger*if01*",
)


def resolve_port(port: str = DEFAULT_PORT) -> str:
    """`port` if it exists, else the Tang's UART found by name; a clear error if none."""
    if port and os.path.exists(port):
        return port
    for pattern in PORT_GLOBS:
        found = sorted(glob.glob(pattern))
        if found:
            print(f"Puerto {port} no existe; usando {found[0]}", flush=True)
            return found[0]
    present = sorted(glob.glob("/dev/serial/by-id/*")) or ["(nada en /dev/serial/by-id)"]
    tty = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")) or ["(ningun ttyUSB/ttyACM)"]
    raise serial.SerialException(
        f"Tang no encontrada: {port} no existe y no hay ningun SIPEED ...if01 conectado.\n"
        f"  /dev/serial/by-id: {', '.join(present)}\n"
        f"  tty: {', '.join(tty)}\n"
        "  Revisa el cable USB de la FPGA (lsusb, dmesg | tail -20).")


class MotorLink:
    def __init__(self, port: str = DEFAULT_PORT) -> None:
        self.port = resolve_port(port)
        self.serial = serial.Serial(self.port, 115200, timeout=0, write_timeout=0.2, exclusive=True)
        self.parser = Parser()
        self.rx_bytes = 0            # diagnostics: raw bytes received, and the last ones
        self.rx_tail = b""

    def send(self, frame: bytes) -> None:
        self.serial.write(frame)

    def poll(self) -> list[Status | Position | Session | IRReading]:
        data = self.serial.read(self.serial.in_waiting or 1)
        if data:
            self.rx_bytes += len(data)
            self.rx_tail = (self.rx_tail + data)[-60:]
        return self.parser.feed(data)

    def reopen(self) -> None:
        """Close and open the UART again (a silent FTDI / BL702 link after start-up)."""
        try:
            self.serial.close()
        except serial.SerialException:
            pass
        time.sleep(0.5)
        self.port = resolve_port(self.port)
        self.serial = serial.Serial(self.port, 115200, timeout=0, write_timeout=0.2, exclusive=True)
        self.parser = Parser()

    def close(self) -> None:
        try:
            self.serial.write(b"X\nD\n")
            self.serial.flush()
        except serial.SerialException:
            pass
        finally:
            self.serial.close()
