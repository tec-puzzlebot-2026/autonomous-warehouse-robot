"""forklift_diag: the controller's readiness as one log line, from a fake socket."""
import json
import os
import socket
import sys
import tempfile
import threading

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
pytest.importorskip('rclpy')
from main_ros.manipulation.forklift_diag import controller_view  # noqa: E402


def test_no_socket_says_the_controller_is_not_running():
    assert 'not running' in controller_view('/tmp/definitely_missing_fk.sock')


def test_reply_is_summarised():
    path = os.path.join(tempfile.mkdtemp(), 'fk.sock')
    server = socket.socket(socket.AF_UNIX)
    server.bind(path)
    server.listen(1)

    def serve():
        conn, _ = server.accept()
        with conn, conn.makefile('rwb') as s:
            s.readline()
            s.write((json.dumps({'ready': False, 'reason': 'esperando telemetría de la FPGA',
                                 'telemetry': False, 'protocol_current': False,
                                 'calibrated': True, 'occupied': False}) + '\n').encode())
            s.flush()
    threading.Thread(target=serve, daemon=True).start()
    line = controller_view(path)
    assert 'ready=False' in line and 'telemetry=False' in line and 'calibrated=True' in line
