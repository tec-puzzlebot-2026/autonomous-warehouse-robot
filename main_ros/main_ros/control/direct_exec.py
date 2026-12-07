"""direct_exec.py — start ROS 2 executables without the `ros2 run` wrapper (no ROS)
=================================================================================
`ros2 run PKG EXE ...` keeps a Python process of its own alive next to the node for
as long as the node runs (about 35 MB each on the Jetson Nano). With some fifteen
scripts that is half a gigabyte of the Nano's 2 GB. The executable `ros2 run` finds is
<prefix>/lib/PKG/EXE for a prefix on AMENT_PREFIX_PATH; started from there directly,
the node is the only process (same arguments, same environment, same SIGINT).
"""
# Author: Raymundo Gomez
import os
import re
import shlex

_RUN = re.compile(r'^\s*ros2\s+run\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_.\-]+)(.*)$', re.S)
_SHELL_OPS = ('|', ';', '&', '\n', '`', '$(')


def find_executable(package, executable, env=None):
    """<prefix>/lib/<package>/<executable> on AMENT_PREFIX_PATH (the first one, like
    ros2 run), or None."""
    prefixes = (env if env is not None else os.environ).get('AMENT_PREFIX_PATH', '')
    for prefix in prefixes.split(os.pathsep):
        if not prefix:
            continue
        path = os.path.join(prefix, 'lib', package, executable)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def direct_command(cmd, env=None):
    """'ros2 run PKG EXE args' -> 'exec /prefix/lib/PKG/EXE args' (bash replaced by the
    node: one process). Anything else, or an executable that is not found, unchanged."""
    m = _RUN.match(cmd or '')
    if not m:
        return cmd
    path = find_executable(m.group(1), m.group(2), env)
    if path is None:
        return cmd
    rest = m.group(3)
    lead = '' if any(op in rest for op in _SHELL_OPS) else 'exec '
    return f'{lead}{shlex.quote(path)}{rest}'


def run_argv(package, executable, args=(), env=None):
    """argv for subprocess / os.execv: the executable itself, else ['ros2', 'run', ...]."""
    path = find_executable(package, executable, env)
    head = [path] if path else ['ros2', 'run', package, executable]
    return head + list(args)
