"""Read a USB or Bluetooth DualShock 4 through the Linux joydev interface."""

import errno
import os
import struct
from dataclasses import dataclass
from fcntl import ioctl

# Linux input-event-codes.h. joydev indices vary with the HID driver.
LX, LY, RX, HAT_X, HAT_Y = 0, 1, 3, 16, 17
CROSS, CIRCLE, TRIANGLE, L1, R1 = 0x130, 0x131, 0x133, 0x136, 0x137
EVENT = struct.Struct("=IhBB")


@dataclass(frozen=True)
class Input:
    event: str = ""
    sticks: tuple = (0.0, 0.0, 0.0)


class Gamepad:
    def __init__(self, device):
        self.file = device
        os.set_blocking(self.file.fileno(), False)
        axes = bytearray(64)
        buttons = bytearray(1024)
        ioctl(self.file, 0x80406A32, axes)
        ioctl(self.file, 0x84006A34, buttons)
        self.axes = list(axes[: ioctl_count(self.file, 0x80016A11)])
        self.buttons = struct.unpack("=512H", buttons)[: ioctl_count(self.file, 0x80016A12)]
        if not {LX, LY, RX, HAT_X, HAT_Y} <= set(self.axes) or not {CROSS, CIRCLE, TRIANGLE, L1, R1} <= set(
            self.buttons
        ):
            raise ValueError("Expected a Linux DualShock-compatible gamepad")
        self.values = {}
        self.held = set()

    def poll(self):
        event = ""
        while True:
            try:
                data = self.file.read(EVENT.size)
            except OSError as exc:
                if exc.errno == errno.EAGAIN:
                    break
                raise
            if data is None:
                break
            if len(data) != EVENT.size:
                raise ConnectionError("Gamepad disconnected")
            _, value, kind, index = EVENT.unpack(data)
            initial = bool(kind & 0x80)
            if kind & 2:
                code = self.axes[index]
                previous = self.values.get(code, 0)
                self.values[code] = value
                if code == HAT_X and value and not previous and not initial and event != "stop":
                    event = "next" if value > 0 else "previous"
                elif code == HAT_Y and value > 0 and previous <= 0 and not initial and event != "stop":
                    event = "dance"
            elif kind & 1:
                code = self.buttons[index]
                rising = value and code not in self.held and not initial
                if value:
                    self.held.add(code)
                else:
                    self.held.discard(code)
                if rising and event != "stop":
                    if code == CIRCLE:
                        event = "stop"
                    elif code == TRIANGLE and L1 in self.held:
                        event = "prepare"
                    elif code == CROSS and R1 in self.held:
                        event = "run"
        sticks = []
        for code in (LY, LX, RX):
            value = max(-1.0, min(1.0, -self.values.get(code, 0) / 32767))
            sticks.append(0.0 if abs(value) <= 0.08 else value)
        return Input("stop" if CIRCLE in self.held else event, tuple(sticks))


def ioctl_count(device, request):
    count = bytearray(1)
    ioctl(device, request, count)
    return count[0]
