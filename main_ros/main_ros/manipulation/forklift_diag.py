"""Forklift diagnostics for a whole real run: one log that shows why the lift stopped.

Started by the Program Manager with the real forklift (program_manager.yaml step
forklift_diag); its output lands in <run log dir>/forklift_diag.txt. It records:

* every change of the lift's ROS state (/forklift/state, both bottom switches D3 and D5,
  the IR state, the camera's support case) with a timestamp;
* the lift height (/forklift/current_height_mm): when it starts, and when it stops
  arriving for more than 2 s;
* the controller's own view every second (its socket: telemetry from the FPGA, the
  session handshake, the calibration, whether forklift_operate holds it), logged when
  it changes;
* whether the Tang's serial device exists (USB present / gone), and which processes
  have it open (only the controller should), logged when it changes;
* the kernel's USB messages (disconnects, error -71, over-current) as they happen, when
  this user may read the kernel log (else one line saying how to allow it).

Usage: ros2 run main_ros forklift_diag --socket <controller socket> --port <Tang port>
"""

import argparse
import json
import os
import re
import socket
import subprocess
import threading
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String

STRING_TOPICS = ('forklift/state', 'forklift/bottom_switch_state',
                 'forklift/bottom_d5_switch_state', 'forklift/ir_state',
                 'forklift/support_case')
KERNEL_PATTERN = re.compile(r'usb|tty|ftdi|cp210x|-71|disconnect|over-?current|voltage',
                            re.IGNORECASE)


def controller_view(path, timeout=0.5):
    """The controller's readiness reply as one short line (or why there is none)."""
    try:
        with socket.socket(socket.AF_UNIX) as link:
            link.settimeout(timeout)
            link.connect(path)
            with link.makefile('rwb') as stream:
                stream.write(b'{"action":"readiness"}\n')
                stream.flush()
                line = stream.readline()
        if not line:
            return 'controller closed the socket'
        r = json.loads(line)
        if not r.get('ok', True) and 'reason' not in r:
            return 'controller error: ' + str(r.get('error'))
        return (f"ready={r.get('ready')} reason='{r.get('reason')}' "
                f"telemetry={r.get('telemetry')} bitstream_current={r.get('protocol_current')} "
                f"calibrated={r.get('calibrated')} held_by_operate={r.get('occupied')}")
    except FileNotFoundError:
        return 'no controller socket (forklift_controller not running yet)'
    except (OSError, ValueError) as exc:
        return f'socket error: {exc}'


def tty_holders(path):
    """'pid command' of every process with the serial device open (a second reader
    steals the FPGA's bytes from the controller)."""
    try:
        target = os.path.realpath(path)
    except OSError:
        return []
    found = []
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        fd_dir = f'/proc/{pid}/fd'
        try:
            for fd in os.listdir(fd_dir):
                if os.path.realpath(os.path.join(fd_dir, fd)) == target:
                    with open(f'/proc/{pid}/cmdline', 'rb') as f:
                        cmd = f.read().replace(b'\0', b' ').decode(errors='replace').strip()
                    found.append(f'{pid} {cmd[:100]}')
                    break
        except OSError:
            continue
    return sorted(found)


class ForkliftDiag(Node):
    def __init__(self, sock, port, period):
        super().__init__('forklift_diag')
        self.sock, self.port = sock, port
        self.t0 = time.monotonic()
        self.last = {}
        self.height_at = None
        self.height = None
        self.height_reported = False
        self.view = None
        self.usb = None
        self.holders = None
        for topic in STRING_TOPICS:
            self.create_subscription(String, topic,
                                     lambda m, t=topic: self.on_string(t, m.data), 10)
        self.create_subscription(Float64, 'forklift/current_height_mm', self.on_height, 10)
        self.alive = self.create_publisher(String, 'forklift/diag/alive', 1)
        self.create_timer(period, self.tick)
        self.say(f'forklift diagnostics: socket {sock}, Tang port {port}')
        threading.Thread(target=self.kernel_log, daemon=True).start()

    def say(self, text):
        print(f'[{time.strftime("%H:%M:%S")} +{time.monotonic() - self.t0:6.1f}s] {text}',
              flush=True)

    def on_string(self, topic, value):
        if self.last.get(topic) != value:
            self.say(f'{topic}: {value}')
            self.last[topic] = value

    def on_height(self, msg):
        now = time.monotonic()
        if self.height_at is None or now - self.height_at > 2.0:
            self.say(f'forklift/current_height_mm: arriving again ({msg.data:.1f} mm)'
                     if self.height_reported else
                     f'forklift/current_height_mm: first value {msg.data:.1f} mm '
                     '(forklift_operate found the physical zero)')
        self.height_reported = True
        self.height, self.height_at = msg.data, now

    def tick(self):
        self.alive.publish(String(data='ok'))
        view = controller_view(self.sock)
        if view != self.view:
            self.say('controller: ' + view)
            self.view = view
        self.ticks = getattr(self, 'ticks', 0) + 1
        holders = tty_holders(self.port) if self.ticks % 5 == 1 else self.holders
        if holders != self.holders:
            self.say(f'Tang serial open by {len(holders)} process(es): '
                     + ('; '.join(holders) if holders else '-'))
            self.holders = holders
        usb = os.path.exists(self.port)
        if usb != self.usb:
            target = os.path.realpath(self.port) if usb else '-'
            self.say(f'Tang USB serial {"PRESENT" if usb else "GONE"} ({target})')
            self.usb = usb
        if self.height_at is not None and time.monotonic() - self.height_at > 2.0 \
                and self.height_reported:
            self.say(f'forklift/current_height_mm: no value for 2 s '
                     f'(last {self.height:.1f} mm)')
            self.height_reported = False

    def kernel_log(self):
        """Kernel USB messages as they happen (dmesg -w), if this user may read them."""
        for cmd in (['dmesg', '-w', '--since', 'now'], ['dmesg', '-w']):
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True)
            except OSError as exc:
                self.say(f'kernel log: cannot start dmesg ({exc})')
                return
            first = True
            skip_old = cmd[-1] == '-w'          # plain -w replays the whole buffer first
            started = time.monotonic()
            for line in proc.stdout:
                if first and ('Operation not permitted' in line or 'invalid option' in line
                              or 'unrecognized option' in line):
                    break
                first = False
                if skip_old and time.monotonic() - started < 1.0:
                    continue
                if KERNEL_PATTERN.search(line):
                    self.say('kernel: ' + line.rstrip())
            else:
                return
            proc.kill()
        self.say('kernel log: not readable by this user; to log USB drops, run once: '
                 'sudo sysctl -w kernel.dmesg_restrict=0')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--period', type=float, default=1.0)
    args, _ = parser.parse_known_args()
    rclpy.init()
    node = ForkliftDiag(args.socket, os.path.expanduser(args.port), args.period)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.say('forklift diagnostics: stopped')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
