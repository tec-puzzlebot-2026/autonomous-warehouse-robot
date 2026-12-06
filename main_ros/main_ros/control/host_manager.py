#!/usr/bin/env python3
# =============================================================================
# host_manager.py — Team Zero warehouse robot: host-side manager (laptop)
# =============================================================================
# The host PC only watches and commands the robot. It does it WITHOUT joining
# the robot's ROS 2 network: the laptop runs ROS 2 Humble, the robot side runs
# Jazzy, and Humble processes that receive Jazzy discovery data fail to decode
# it ("Bad alloc ... ParticipantEntitiesInfo") and can be killed for running
# out of memory. So:
#
#   1. the mission monitor runs ON THE ROBOT SIDE (Spark container / Jetson)
#      and is shown here in a terminal window through ssh (+ docker exec);
#   2. Foxglove Studio connects to the foxglove_bridge that the robot's
#      Program Manager starts (a websocket, not DDS);
#   3. optionally RViz (visualization rviz) — this one DOES need DDS.
#
# This script is plain Python (no rclpy). In this terminal it prints whether
# the robot's Foxglove bridge is reachable. Ctrl+C closes the monitor window
# and Foxglove Studio; the robot is not affected. When the monitor window
# closes (X finished on the robot, or Q) this side closes too.
#
# Start:  ros2 launch main_ros host.launch.py                 (sim)
#         ros2 launch main_ros host.launch.py mode:=real
#    or:  ros2 run main_ros host_manager --mode sim
#
# Logs: main_ros/logs/host_manager_<mode>_<date>_<time>/  manager.txt, all.txt,
#       one .txt per process
# =============================================================================
# Author: Raymundo Gomez

import argparse
import os
import shlex
import shutil
import signal
import socket
import subprocess
import threading
import time

import yaml

from main_ros.control.process_supervisor import ProcessSupervisor, run_log_dir


def find_config_dir():
    """main_ros/config: installed share first, then the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory
        d = os.path.join(get_package_share_directory('main_ros'), 'config')
        if os.path.isfile(os.path.join(d, 'host_manager.yaml')):
            return d
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, '..', '..', 'config'))


def parse_ws_url(url):
    """'ws://host:port' -> (host, port)."""
    rest = url.split('://', 1)[-1].strip('/')
    host, _, port = rest.partition(':')
    return host, int(port or 8765)


ADDRESS_CACHE = os.path.expanduser('~/.cache/team_zero/robot_address')


def _lookup(host, timeout):
    """IPv4 address of `host`, or '' if it does not resolve within `timeout` s (a failing
    mDNS lookup can block for many seconds: it runs in a thread that is let go)."""
    out = []

    def run():
        try:
            out.append(socket.getaddrinfo(host, 22, socket.AF_INET)[0][4][0])
        except (socket.gaierror, OSError):
            pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return out[0] if out else ''


def _resolve(host, tries, wait, timeout=2.0):
    """IPv4 address of `host` ('' if it does not resolve in `tries` attempts)."""
    for k in range(max(1, tries)):
        ip = _lookup(host, timeout)
        if ip:
            return ip
        if k + 1 < tries:
            time.sleep(wait)
    return ''


def _ssh_open(ip, timeout=2.0):
    """True if something answers on the ssh port of `ip`."""
    try:
        with socket.create_connection((ip, 22), timeout=timeout):
            return True
    except OSError:
        return False


def pin_robot_address(robot, log=print):
    """robot['ssh'] = user@<IP> for the whole session.

    "jetson.local" (mDNS) often fails to resolve on phone hotspots, and every ssh
    (monitor, log copy) then fails. The robot is looked for once, in this order, and
    the first address whose ssh port answers is used from then on:
      1. the name (mDNS), a few quick tries (resolve_tries, 2 s each);
      2. fallback_ips of the config (the Jetson's `hostname -I` on the usual networks);
      3. the last IP that worked (~/.cache/team_zero/robot_address).
    Plain IPs / non-.local names: unchanged.
    """
    ssh = str(robot.get('ssh', '') or '')
    user, _, host = ssh.rpartition('@')
    if not host or not host.endswith('.local'):
        return
    cache = {}
    try:
        with open(ADDRESS_CACHE) as f:
            cache = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        pass
    tries = int(robot.get('resolve_tries', 3))
    log(f'looking for the robot: {host} (mDNS, {tries} tries)...')
    candidates = []
    ip = _resolve(host, tries, 0.5)
    if ip:
        candidates.append((ip, f'{host} -> {ip}'))
    else:
        log(f'{host} does not resolve (mDNS)')
    for fb in robot.get('fallback_ips', []) or []:
        candidates.append((str(fb), f'fallback address {fb}'))
    if cache.get(host):
        candidates.append((str(cache[host]), f'last address that worked, {cache[host]}'))
    seen = set()
    for ip, how in candidates:
        if ip in seen:
            continue
        seen.add(ip)
        if _ssh_open(ip):
            log(f'robot: {how}')
            cache[host] = ip
            try:
                os.makedirs(os.path.dirname(ADDRESS_CACHE), exist_ok=True)
                with open(ADDRESS_CACHE, 'w') as f:
                    yaml.safe_dump(cache, f)
            except OSError:
                pass
            robot['ssh_name'] = ssh
            robot['ssh'] = f'{user}@{ip}' if user else ip
            return
        log(f'no answer on ssh from {ip} ({how})')
    log(f'WARNING: the robot was not found ({host}, '
        f'{", ".join(str(x) for x in robot.get("fallback_ips", []) or []) or "no fallback_ips"}'
        '): is it on and on the same network? `hostname -I` on the Jetson gives its '
        'address: add it to fallback_ips in host_manager.yaml. ssh keeps trying the name.')


# ssh to the robot: new IPs are accepted (the robot's key, not a stranger's: it is
# the address mDNS just gave for the robot), dead links noticed in 15 s
SSH_OPTS = ['-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3',
            '-o', 'StrictHostKeyChecking=accept-new', '-o', 'ConnectTimeout=8']


class HostManager:
    """Opens the monitor window and Foxglove; reports the robot link."""

    def __init__(self, mode, visualization, monitor, config_file):
        if mode not in ('sim', 'real'):
            raise ValueError(f'mode must be "sim" or "real", got "{mode}"')
        if visualization not in ('foxglove', 'rviz', 'none'):
            raise ValueError('visualization must be foxglove, rviz or none')
        self.mode = mode
        self.visualization = visualization
        self.open_monitor = monitor
        config_file = config_file or os.path.join(find_config_dir(), 'host_manager.yaml')
        with open(config_file) as f:
            self.cfg = yaml.safe_load(f)
        self.robot = dict((self.cfg.get('robot') or {}).get(mode) or {})
        self.log_dir = run_log_dir(f'host_manager_{mode}',
                                   str(self.cfg.get('log_root', '') or ''))
        self._mlog = open(os.path.join(self.log_dir, 'manager.txt'), 'a', buffering=1)
        self.sup = ProcessSupervisor(self.log_dir, logger=self._log)
        self.stopping = False
        self._link = None
        self._reported_exit = set()

        pin_robot_address(self.robot, self._log)
        self._log('=' * 64)
        self._log(f'Host manager — {mode.upper()} mode, visualization: {visualization}')
        self._log(f'config: {config_file}')
        self._log(f'logs  : {self.log_dir}')
        self._log(f'robot : ssh {self.robot.get("ssh") or "(this PC)"}'
                  + (f', container {self.robot["container"]}'
                     if self.robot.get('container') else ''))
        self._log('=' * 64)

    # =====================================================================
    # start-up
    # =====================================================================
    def start(self):
        killed = self.sup.kill_stale(self.cfg.get('stale_process_patterns', []))
        for pid, cmd in killed:
            self._log(f'killed leftover process {pid}: {cmd[:100]}')
        if self.visualization == 'foxglove':
            self._start_foxglove()
        elif self.visualization == 'rviz':
            self._start_rviz()
        if self.open_monitor:
            self._start_monitor()
        self._log('Host side ready. Bring the robot up with S in the monitor.')

    # ── Foxglove ─────────────────────────────────────────────────────────
    def _start_foxglove(self):
        self._log('── Foxglove ' + '─' * 52)
        url = str(self.robot.get('foxglove', '') or '')
        if not url:
            self._log(f'ERROR: set robot.{self.mode}.foxglove in host_manager.yaml '
                      '(ws://<robot address>:8765)')
            return
        fx = self.cfg.get('foxglove', {})
        if self.robot.get('local_bridge'):
            # The robot cannot run foxglove_bridge (the Jetson): run it here. It joins the
            # robot's ROS 2 network over DDS (same ROS 2 distribution on both sides).
            cmd = fx.get('bridge_cmd', 'ros2 run foxglove_bridge foxglove_bridge '
                                       '--ros-args -p port:=8765 -p address:=127.0.0.1')
            ok, msg = self.sup.start('foxglove_bridge', cmd)
            self._log(('started' if ok else 'cannot start') + f' foxglove_bridge on this PC: '
                      f'{msg}')
        if not fx.get('open_studio', True):
            self._log(f'Connect Foxglove to {url}')
            return
        apps = [a for a in fx.get('studio_commands', ['foxglove-studio', 'foxglove'])
                if shutil.which(a)]
        if not apps:
            self._log('Foxglove Studio (desktop) not found. Open Foxglove (desktop or '
                      'https://app.foxglove.dev) -> Open connection -> Foxglove '
                      f'WebSocket -> {url}')
            return
        link = f'foxglove://open?ds=foxglove-websocket&ds.url={url}/'
        self.sup.start('foxglove_studio', f'{shlex.quote(apps[0])} {shlex.quote(link)}')
        self._log(f'Foxglove Studio opened ({apps[0]}), connecting to {url}')

    # ── RViz (needs DDS to the robot) ────────────────────────────────────
    def _start_rviz(self):
        self._log('── RViz ' + '─' * 56)
        self._log('WARNING: RViz joins the robot\'s ROS 2 network over DDS. With a '
                  'Humble laptop and a Jazzy robot this can fail (see the header).')
        cmd = self.cfg.get('rviz', {}).get('cmd', 'rviz2 -d "$(ros2 pkg prefix planisferio)/share/planisferio/rviz/planisferio.rviz"')
        ok, msg = self.sup.start('rviz', cmd)
        self._log('RViz started' if ok else f'ERROR: RViz not started: {msg}')

    # ── monitor (runs on the robot side, shown here) ─────────────────────
    def remote_monitor_command(self):
        """Shell command that runs the monitor on the robot side."""
        r = self.robot
        run = f'{r.get("setup", "true")} && exec ros2 run main_ros mission_monitor'
        container = str(r.get('container', '') or '')
        if container:
            cmd = (f'docker exec -it -u "$(id -u):$(id -g)" {shlex.quote(container)} '
                   f'bash -c {shlex.quote(run)}')
        else:
            cmd = f'bash -c {shlex.quote(run)}'
        ssh = str(r.get('ssh', '') or '')
        if ssh:
            return ' '.join(['ssh', '-t'] + SSH_OPTS
                            + [shlex.quote(ssh), shlex.quote(cmd)])
        return cmd

    def monitor_command(self):
        """Command that opens the monitor in a new terminal window, or None."""
        mon = self.cfg.get('monitor', {})
        title = mon.get('title', 'Team Zero Mission Monitor')
        geometry = mon.get('geometry', '84x50')
        # Exit code 0 (X finished, or Q): the window closes by itself.
        # Anything else (ssh failed, container not running...): it stays open
        # so the error can be read.
        inner = '; '.join([
            'printf "\\033]11;#101010\\007\\033]10;#cfcfcf\\007"',
            self.remote_monitor_command(),
            'rc=$?',
            'if [ $rc -ne 0 ]; then echo; echo "Monitor ended with code $rc. '
            'Press ENTER to close this window."; read; fi',
        ])
        if shutil.which('gnome-terminal'):
            argv = ['gnome-terminal', '--wait', f'--title={title}',
                    f'--geometry={geometry}', '--', 'bash', '-c', inner]
        elif shutil.which('xterm'):
            argv = ['xterm', '-T', title, '-geometry', geometry, '-bg', '#101010',
                    '-fg', '#cfcfcf', '-fa', 'Monospace', '-fs', '10',
                    '-e', 'bash', '-c', inner]
        else:
            return None
        return ' '.join(shlex.quote(a) for a in argv)

    def _start_monitor(self):
        self._log('── Monitor ' + '─' * 53)
        cmd = self.monitor_command()
        if cmd is None:
            self._log('No gnome-terminal or xterm found. In a terminal run:  '
                      + self.remote_monitor_command())
            return
        ok, msg = self.sup.start('monitor', cmd)
        if ok:
            self._log('Monitor window opened (it runs on the robot side'
                      + (f' through ssh {self.robot.get("ssh")}' if self.robot.get('ssh')
                         else '') + ')')
        else:
            self._log(f'ERROR: monitor not opened: {msg}')

    # =====================================================================
    # watching
    # =====================================================================
    def watch(self):
        """Report the robot link and closed windows; False = time to close."""
        url = str(self.robot.get('foxglove', '') or '')
        if url:
            host, port = parse_ws_url(url)
            try:
                with socket.create_connection((host, port), timeout=1.0):
                    up = True
            except OSError:
                up = False
            if up != self._link:
                self._link = up
                self._log(f'robot Foxglove bridge {url}: '
                          + ('reachable' if up else 'NOT reachable (main.launch.py not '
                             'running yet, the bridge not started, or the network)'))
        for name in ('monitor', 'foxglove_studio', 'foxglove_bridge', 'rviz'):
            mp = self.sup.get(name)
            if mp is not None and not mp.stopping and not mp.alive() \
                    and name not in self._reported_exit:
                self._reported_exit.add(name)
                if name == 'monitor':
                    if self.cfg.get('exit_with_monitor', True):
                        self._log('Monitor window closed: closing the host side.')
                        return False
                    self._log('Monitor window closed. Reopen it with:  '
                              + self.remote_monitor_command())
                else:
                    self._log(f'{name} closed (code {mp.exit_code()}); see {mp.log_path}')
        return True

    # =====================================================================
    def _log(self, text):
        line = f'[{time.strftime("%H:%M:%S")}] {text}'
        print(line, flush=True)
        try:
            self._mlog.write(line + '\n')
        except ValueError:
            pass

    def shutdown(self):
        """Close what this manager opened (the robot keeps running)."""
        self.stopping = True
        self._log('Shutting down the host side (the robot is not affected)...')
        if not self.cfg.get('foxglove', {}).get('close_studio_on_exit', True):
            self.sup.procs.pop('foxglove_studio', None)
        self.sup.stop_all()
        for line in self.sup.report():
            self._log(line)
        self._log(f'Logs: {self.log_dir}')
        self.fetch_robot_logs()
        self.sup.close()

    # ── robot logs -> this PC ────────────────────────────────────────────
    def fetch_logs_commands(self):
        """[(remote dir, shell command)] that copy the robot's logs here ([] = off).

        rsync when both sides have it (only new files travel); otherwise the newest
        `keep` entries of the folder as a tar stream over ssh.
        """
        r = self.robot
        f = r.get('fetch_logs') or {}
        ssh = str(r.get('ssh', '') or '')
        if not f.get('enabled', False) or not ssh:
            return []
        local = os.path.expanduser(str(f.get('local_dir', '~/robot_logs')))
        keep = int(f.get('keep', 5))
        opts = ' '.join(SSH_OPTS + ['-o', 'BatchMode=yes'])
        host = shlex.quote(ssh)
        out = []
        for remote in [str(p).strip() for p in (f.get('remote_dirs') or [])]:
            if not remote:
                continue
            # ssh and rsync start in the remote home: "~/x" -> "x"
            rel = remote[2:] if remote.startswith('~/') else remote
            name = os.path.basename(rel.rstrip('/')) or 'logs'
            dest = shlex.quote(os.path.join(local, name))
            # 3 = the folder is not on the robot; ssh's own failure (255) passes through
            have = (f'ssh {opts} {host} {shlex.quote("test -d " + shlex.quote(rel))}; '
                    'rc=$?; [ $rc -eq 1 ] && exit 3; [ $rc -ne 0 ] && exit $rc')
            rsync = (f'rsync -a --timeout=30 -e "ssh {opts}" '
                     f'{host}:{shlex.quote(rel + "/")} {dest}/')
            tar_remote = (f'cd {shlex.quote(rel)} && ls -1t | head -n {keep} '
                          f'| tr "\\n" "\\0" | xargs -0 -r tar -cf - --')
            tar = f'ssh {opts} {host} {shlex.quote(tar_remote)} | tar -xf - -C {dest}'
            cmd = (f'{have}; mkdir -p {dest} && '
                   f'if command -v rsync >/dev/null && ssh {opts} {host} '
                   f'"command -v rsync" >/dev/null 2>&1; then {rsync}; else {tar}; fi')
            out.append((remote, cmd))
        return out

    def fetch_robot_logs(self):
        """Copy the robot's logs to this PC (host_manager.yaml robot.<mode>.fetch_logs)."""
        cmds = self.fetch_logs_commands()
        if not cmds:
            return
        f = self.robot.get('fetch_logs') or {}
        local = os.path.expanduser(str(f.get('local_dir', '~/robot_logs')))
        wait = float(f.get('wait_s', 3.0))
        if wait > 0:                 # the Program Manager writes its report on the way out
            time.sleep(wait)
        ssh = str(self.robot.get('ssh', ''))
        opts = ' '.join(SSH_OPTS + ['-o', 'BatchMode=yes'])
        try:
            probe = subprocess.run(['bash', '-c', f'ssh {opts} {shlex.quote(ssh)} date +%s'],
                                   capture_output=True, text=True, timeout=30)
        except subprocess.TimeoutExpired:
            probe = subprocess.CompletedProcess([], 255, '', 'timed out')
        if probe.returncode != 0:
            why = (probe.stderr or '').strip().splitlines()[-1:] or ['no answer']
            self._log(f'Robot logs NOT copied: cannot ssh to {ssh} ({why[0]}).')
            if 'Permission denied' in (probe.stderr or ''):
                self._log(f'  ssh needs a key: run once  ssh-copy-id {ssh}')
            self._log('  When the robot answers:  ros2 run main_ros fetch_robot_logs')
            return
        self._check_robot_clock(probe.stdout)
        before = set(list_runs(local))   # what `latest` could already show
        self._log(f'Copying the robot logs to {local} ...')
        timeout = float(f.get('timeout_s', 120.0))
        copied = 0
        for remote, cmd in cmds:
            try:
                res = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True,
                                     timeout=timeout)
            except subprocess.TimeoutExpired:
                self._log(f'  {remote}: timed out (robot off or Wi-Fi down?)')
                continue
            if res.returncode == 0:
                copied += 1
                self._log(f'  {remote} -> {os.path.join(local, os.path.basename(remote.rstrip("/")))}')
            elif res.returncode == 3:
                self._log(f'  {remote}: no such folder on the robot (skipped)')
            elif res.returncode == 255:
                self._log(f'  {remote}: ssh to the robot failed (link dropped?)')
            else:
                text = (res.stderr or res.stdout or '').strip()
                err = text.splitlines()[-2:]
                self._log(f'  {remote}: copy failed (code {res.returncode}) '
                          + ' | '.join(err))
                if 'Permission denied' in text or 'Host key verification' in text:
                    self._log('  ssh needs a key (no password prompt here): run once  '
                              f'ssh-copy-id {self.robot.get("ssh")}')
        if copied == 0:
            self._log('Robot logs: nothing copied. Try again with:  '
                      f'ros2 run main_ros fetch_robot_logs --mode {self.mode}')
            return
        newest, fresh = link_latest_run(local, known=before)
        if newest:
            self._log(f'  latest run: {os.path.join(local, "latest")} -> {newest}')
        if newest and not fresh:
            self._log('  WARNING: no NEW Program Manager run came from the robot this time, '
                      'so latest still shows an older run. The robot side was not started '
                      '(S in the monitor), or it stopped before it made its log folder; '
                      'see ~/jetson_logs/main_ros_logs and the monitor window.')

    def _check_robot_clock(self, stdout, max_skew_s=120.0):
        """Warn when the robot clock is off: its run folders are named by it."""
        try:
            skew = float((stdout or '').strip().splitlines()[-1]) - time.time()
        except (ValueError, IndexError):
            return
        if abs(skew) > max_skew_s:
            self._log(f'  WARNING: the robot clock is {skew / 3600.0:+.2f} h off this PC '
                      '(no internet on this hotspot, so no time sync?). Run folder names '
                      'will look wrong. Set it from this PC:  '
                      f'ssh -t {self.robot.get("ssh")} "sudo date -s @$(date +%s)"')


def list_runs(local, prefix='program_manager_'):
    """{run folder path: time stamp in its name} for every copied Program Manager
    run under any subfolder of <local> (not through the `latest` link)."""
    runs = {}
    for sub in sorted(os.listdir(local)) if os.path.isdir(local) else []:
        base = os.path.join(local, sub)
        if sub == 'latest' or not os.path.isdir(base) or os.path.islink(base):
            continue
        for name in os.listdir(base):
            if name.startswith(prefix) and os.path.isdir(os.path.join(base, name)):
                runs[os.path.join(base, name)] = name.split('_', 3)[-1]
    return runs


def link_latest_run(local, prefix='program_manager_', known=None):
    """Point <local>/latest at the run this copy brought in; return (folder, fresh).

    `known` = the run folders that were here before the copy. A run that is new
    since then wins even if the robot clock named it "older" (a robot with no
    time sync names folders by a wrong clock). With no new run, latest keeps the
    newest by name and fresh is False. Run folders are named
    <prefix><mode>_<date>_<time>."""
    runs = list_runs(local, prefix)
    if not runs:
        return None, False
    new = {p: t for p, t in runs.items() if known is not None and p not in known}
    pool = new or runs
    newest = max(pool, key=lambda p: (pool[p], p))
    fresh = bool(new) if known is not None else True
    link = os.path.join(local, 'latest')
    try:
        if os.path.islink(link) or os.path.exists(link):
            os.remove(link)
        os.symlink(newest, link)
    except OSError:
        return None, fresh
    return newest, fresh


def fetch_main(args=None):
    """`ros2 run main_ros fetch_robot_logs`: copy the robot's logs now (no windows)."""
    ap = argparse.ArgumentParser(description="Copy the robot's logs to this PC")
    ap.add_argument('--mode', default='real', choices=['sim', 'real'])
    ap.add_argument('--config-file', default='')
    opts, _unknown = ap.parse_known_args(args)
    config_file = opts.config_file or os.path.join(find_config_dir(), 'host_manager.yaml')
    with open(config_file) as f:
        cfg = yaml.safe_load(f)
    robot = (cfg.get('robot') or {}).get(opts.mode) or {}
    fetch = dict(robot.get('fetch_logs') or {}, enabled=True, wait_s=0)
    holder = HostManager.__new__(HostManager)       # only the copy: no log dir, no windows
    holder.mode, holder.robot = opts.mode, dict(robot, fetch_logs=fetch)
    holder._log = lambda text: print(text, flush=True)
    pin_robot_address(holder.robot, holder._log)
    if not holder.fetch_logs_commands():
        print(f'robot.{opts.mode}: no ssh or no fetch_logs.remote_dirs in {config_file}')
        return 1
    holder.fetch_robot_logs()
    return 0


def main(args=None):
    """Parse the options, open everything, wait for Ctrl+C."""
    ap = argparse.ArgumentParser(description='Team Zero host-side manager')
    ap.add_argument('--mode', default='sim', choices=['sim', 'real'])
    ap.add_argument('--visualization', default='foxglove',
                    choices=['foxglove', 'rviz', 'none'])
    ap.add_argument('--monitor', default='true')
    ap.add_argument('--config-file', default='')
    opts, _unknown = ap.parse_known_args(args)
    manager = HostManager(opts.mode, opts.visualization,
                          opts.monitor.strip().lower() in ('true', '1', 'yes'),
                          opts.config_file)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        manager.start()
        while not stop.is_set():
            if not manager.watch():
                break
            stop.wait(1.0)
    finally:
        manager.shutdown()


if __name__ == '__main__':
    main()