"""Wait for real FPGA telemetry before starting forklift_operate under launch."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

from main_ros.control.direct_exec import run_argv


def readiness(socket_path, timeout=1.0):
    with socket.socket(socket.AF_UNIX) as link:
        link.settimeout(timeout)
        link.connect(socket_path)
        with link.makefile('rwb') as stream:
            stream.write(b'{"action":"readiness"}\n')
            stream.flush()
            line = stream.readline()
    if not line:
        raise ConnectionError('controlador cerró el socket')
    reply = json.loads(line)
    if not reply.get('ok'):
        raise RuntimeError(reply.get('error', 'controlador rechazó la consulta'))
    return reply


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--calibration', required=True)
    parser.add_argument('--socket', required=True)
    parser.add_argument('--timeout', type=float, default=60.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout debe ser positivo')
    deadline = time.monotonic() + args.timeout
    last_notice = None
    while time.monotonic() < deadline:
        try:
            status = readiness(args.socket)
            if status['port'] != args.port or Path(status['calibration']) != Path(args.calibration).expanduser().resolve():
                raise RuntimeError('el socket pertenece a otro puerto o archivo de calibración')
            if status['ready']:
                print('FPGA lista; iniciando forklift_operate', flush=True)
                # the executable itself, not `ros2 run` (no wrapper process left)
                argv = run_argv('main_ros', 'forklift_operate',
                                ['--port', args.port, '--calibration', args.calibration,
                                 '--socket', args.socket, '--ros-args',
                                 '-p', 'use_sim_time:=false'])
                os.execvp(argv[0], argv)
            notice = status['reason']
        except (OSError, ConnectionError, ValueError) as exc:
            notice = str(exc)
        if notice != last_notice:
            print('Esperando controlador: ' + notice, flush=True)
            last_notice = notice
        time.sleep(.4)
    raise SystemExit('Tiempo agotado esperando telemetría de la FPGA: ' + str(last_notice))


if __name__ == '__main__':
    main()
