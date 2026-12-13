"""Follow a sustained model slowdown with a bounded additional braking request."""
import math

import numpy as np

PLAN_POINTS = 33         # the model's plan: distance and speed at 33 moments over 10 s
SLOW_BAND = 0.3          # m/s: the slow point is the first plan point within this of the plan's lowest speed
SIGN_FRAC = 0.65         # the plan's slow speed must be at most this share of our speed ...
SIGN_DROP = 3.0          # ... and at least this many m/s below it
MIN_SPEED = 4.0          # m/s of ours: nothing below this
MIN_ROOM = 5.0           # m: nothing when the slow point is nearer than this
CONFIRM = 0.5            # s the sign must hold before anything is asked
CAP = 1.3                # m/s^2: the most it ever asks
BUILD = 1.0              # m/s^3: how fast its request may deepen
RELEASE = 2.0            # m/s^3: how fast it lets go
GATE = 3.0               # s: a tracked car is "a car ahead" only when we are less than this behind it
GAP_MIN_SPEED = 2.0      # m/s: that gap in seconds is worked out at no less than this speed of ours
HOLD_FRAC = 0.9          # once it has held CONFIRM: the sign is KEPT while the plan's slow speed is at most this share of ours ...
HOLD_DROP = 1.5          # ... and at least this many m/s below it


def slow_point(plan_x, plan_v):
  """(metres ahead, speed) of the plan's slow point, or None when the plan cannot be read."""
  if len(plan_x) != PLAN_POINTS or len(plan_v) != PLAN_POINTS:
    return None
  x = np.asarray(plan_x, dtype=float)
  v = np.asarray(plan_v, dtype=float)
  if not (np.isfinite(x).all() and np.isfinite(v).all()):
    return None
  k = int(np.argmax(v <= v.min() + SLOW_BAND))
  return float(x[k]), float(max(v[k], 0.0))


def even_rate(speed, slow_x, slow_v):
  """Steady braking (m/s^2, positive) that takes us from `speed` to `slow_v` over `slow_x` metres, at most CAP."""
  return min(CAP, (speed * speed - slow_v * slow_v) / (2.0 * max(slow_x, MIN_ROOM)))


class EarlyBrake:
  def __init__(self, dt, *, distant=True, hold=True):
    self.distant = distant
    self.hold = hold
    self.dt = dt
    self.timer = 0.0       # s the sign has held
    self.floor = 0.0       # m/s^2 (zero or negative): what this file is asking for at the moment
    self.sign = False
    self.errors = 0        # calls that could not be worked out and passed the model's request through

  def reset(self):
    self.timer, self.floor, self.sign = 0.0, 0.0, False

  def near(self, v_ego, leads):
    """True when a tracked car is near enough to count as "a car ahead" (pass the answer to update() as `lead`).

    leads: (leadOne, leadTwo) of radarState. A tracked car counts when we are less than GATE seconds behind it, or
    when its distance or our speed cannot be read.
    """
    try:
      v = float(v_ego)
      for lead in leads:
        if lead.status:
          if not self.distant:
            return True
          gap = float(lead.dRel)
          if not (math.isfinite(gap) and math.isfinite(v)) or gap / max(v, GAP_MIN_SPEED) < GATE:
            return True
      return False
    except Exception:
      # whatever went wrong, the answer is the one that keeps this file out of it, as before the change
      self.errors += 1
      return True

  def update(self, a_model, v_ego, plan_x, plan_v, active, lead):
    """The model's request, or the early braking if that is stronger.

    a_model: what the driving model asks now. v_ego: our speed. plan_x, plan_v: the model's plan (33 distances, 33
    speeds). active: Pilot mode in use, cruise in control, not standing, no accelerator. lead: a car is near ahead
    (the answer of near()).
    """
    try:
      if not active:
        self.reset()
        return a_model
      point = None if lead else slow_point(plan_x, plan_v)
      v = float(v_ego)
      held = self.hold and self.timer >= CONFIRM - 1e-6          # it is braking: from now on the keep test, not the start test
      frac, drop = (HOLD_FRAC, HOLD_DROP) if held else (SIGN_FRAC, SIGN_DROP)
      self.sign = bool(point is not None and math.isfinite(v) and v > MIN_SPEED and point[0] > MIN_ROOM
                       and point[1] <= frac * v and v - point[1] >= drop)
      self.timer = self.timer + self.dt if self.sign else 0.0
      want = -even_rate(v, point[0], point[1]) if self.sign and self.timer >= CONFIRM - 1e-6 else 0.0
      if want < self.floor:
        self.floor = max(want, self.floor - BUILD * self.dt)
      else:
        self.floor = min(want, self.floor + RELEASE * self.dt)
      if self.floor < 0.0 and self.floor < a_model:
        return float(self.floor)
      return a_model
    except Exception:
      # whatever went wrong, the planner gets exactly the model's own request, as without this file
      self.errors += 1
      self.reset()
      return a_model
