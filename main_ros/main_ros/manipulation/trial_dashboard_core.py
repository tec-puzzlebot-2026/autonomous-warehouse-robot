"""Small, ROS-independent health rules for the physical pickup dashboard."""

import math


def sample_problem(now_mono, now_ros, arrival, stamp, max_age, publishers):
    """Explain why a topic cannot be used by the pickup preflight."""
    if publishers < 1:
        return "sin publicador"
    if arrival is None:
        return "sin mensajes"
    age = now_mono - arrival
    if age > max_age:
        return f"sin datos {age:.1f}s"
    if stamp is not None:
        if stamp <= 0:
            return "sello de tiempo cero"
        stamp_age = now_ros - stamp
        if not -0.15 <= stamp_age <= max_age + 0.25:
            return f"sello desfasado {stamp_age:+.1f}s"
    return None


def ready_blockers(stage, execute, health, required):
    """Return the reasons that should prevent the dashboard's R shortcut."""
    blockers = []
    if not execute:
        blockers.append("falta --execute")
    if stage != "READY":
        blockers.append(f"prueba {stage}")
    blockers.extend(name for name in required if health.get(name) is not None)
    return blockers


def forward_progress_m(origin, current):
    """Signed base travel along its heading at the start of the pickup."""
    dx, dy = current[0] - origin[0], current[1] - origin[1]
    return dx * math.cos(origin[2]) + dy * math.sin(origin[2])


class ZeroCoordinator:
    """Send one 0 mm goal, then wait for its own acknowledgement and arrival."""

    def __init__(self, active):
        self.state = 'WAITING' if active else 'DONE'
        self.sent_at = None
        self.pick_pending = False
        self.error = ''

    def request_pickup(self):
        self.pick_pending = True
        if self.state in ('DONE', 'FAILED'):
            self.state = 'WAITING'
            self.sent_at = None
            self.error = ''

    def fail(self, reason):
        self.state = 'FAILED'
        self.error = reason
        self.pick_pending = False
        return 'failed'

    def update(self, now, lift_state, state_at, ack_at, height_mm, height_at,
               subscribers, publishers, safe_to_start=True):
        if self.state not in ('WAITING', 'SENT'):
            return None
        if lift_state and lift_state.startswith(('FAULT', 'GOAL_NOT_REACHED')):
            return self.fail(lift_state)
        if lift_state and lift_state.startswith('WAIT_SWITCH_DATA') and self.state == 'SENT':
            return self.fail('cero en espera: faltan lecturas recientes de D3/D5')
        if self.state == 'WAITING':
            if (lift_state in ('READY_STOPPED', 'ARRIVED') and state_at is not None
                    and now - state_at <= .8 and subscribers >= 1 and publishers == 1
                    and safe_to_start):
                self.state = 'SENT'
                self.sent_at = now
                return 'send'
            return None
        if (ack_at is not None and ack_at >= self.sent_at
                and lift_state in ('ARRIVED', 'READY_STOPPED') and state_at is not None
                and state_at >= ack_at and height_at is not None
                and height_at >= ack_at and now - height_at <= .8
                and height_mm is not None
                and math.isfinite(height_mm) and abs(height_mm) <= 2.0):
            self.state = 'DONE'
            return 'done'
        if (now - self.sent_at > 2.5 and
                (ack_at is None or ack_at < self.sent_at)):
            return self.fail('el elevador no aceptó 0 mm; revisa telemetría D3/D5')
        if now - self.sent_at > 95.0:
            return self.fail('0 mm sin llegada confirmada en 95 s')
        return None
