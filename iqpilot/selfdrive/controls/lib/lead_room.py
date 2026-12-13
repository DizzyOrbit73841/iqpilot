"""Temporarily shift the stop target for a moving lead, fading the shift with time, gap and speed."""
from dataclasses import replace
import math

GIVE = 4.6               # m: one car length, the most a stop target is moved on
FADE_FULL_SPEED = 5.0    # m/s: the car ahead at this speed or faster gets all of it ...
FADE_ZERO_SPEED = 0.0    # m/s: ... and it shrinks in step with that car's speed to none at this speed
ROOM_ZERO = 1.0          # s behind the car ahead: at this gap or less, none of it ...
ROOM_FULL = 1.5          # s: ... from this gap, all of it
GAP_MIN_SPEED = 2.0      # m/s: the gap in seconds is worked out at no less than this speed of ours
PERSIST_FULL = 1.0       # s the car ahead has been taken as stopping: up to here, all of it ...
PERSIST_ZERO = 4.0       # s: ... from here, none of it
RUN_DOWN = 1.0           # s of that count taken off per second in which the car ahead is not taken as stopping
CALL_GAP = 0.5           # s without a call (cruise off, the accelerator): the counts start afresh
LEAD_SOURCES = ('lead0', 'lead1')


def ramp(value, zero, full):
  """0 at `zero` and below, 1 at `full` and above, a straight line between."""
  return min(1.0, max(0.0, (value - zero) / (full - zero)))


def room(lead_speed, gap, speed, age=0.0):
  """Metres the stop target may be moved on: a car ahead doing `lead_speed` at `gap` metres, at our `speed`, which
  has been taken as stopping for `age` seconds."""
  if not all(math.isfinite(x) for x in (lead_speed, gap, speed, age)) or gap <= 0.0:
    return 0.0
  seconds_behind = gap / max(speed, GAP_MIN_SPEED)
  return (GIVE * ramp(lead_speed, FADE_ZERO_SPEED, FADE_FULL_SPEED) * ramp(seconds_behind, ROOM_ZERO, ROOM_FULL)
          * (1.0 - ramp(age, PERSIST_FULL, PERSIST_ZERO)))


class LeadRoom:
  def __init__(self):
    self.age = {}          # the stop planner's event id of a car ahead -> seconds it has been taken as stopping
    self.time = None       # the stop planner's clock at the latest call
    self.last = 0.0        # m, the most any target was moved on in the latest call (for tests and for reading back)
    self.errors = 0        # calls that could not be worked out and left the targets as they were

  def reset(self):
    self.age.clear()
    self.time = None
    self.last = 0.0

  def adjust(self, frame, leads, targets):
    """The stop planner's targets for the cars ahead, moved on by the room there is to give.

    frame: the StopFrame of this cycle (time is the stop planner's clock, speed is ours). leads: (leadOne, leadTwo) of
    radarState, in the order the targets were made from. targets: what LeadStopTargets.update() returned. Returns a
    tuple like it.
    """
    self.last = 0.0
    try:
      now = float(frame.time)
      elapsed = now - self.time if self.time is not None else 0.0
      if not 0.0 <= elapsed <= CALL_GAP:
        self.age.clear()
        elapsed = 0.0
      self.time = now
      out, counted = [], set()
      for target in targets:
        extra = 0.0
        if target.source in LEAD_SOURCES and not target.released and not target.stationary:
          lead = leads[int(target.source[-1])]
          if lead.status:
            if target.event_id not in counted:
              self.age[target.event_id] = self.age.get(target.event_id, 0.0) + elapsed
              counted.add(target.event_id)
            extra = room(float(lead.vLead), float(lead.dRel), float(frame.speed), self.age[target.event_id])
        if extra > 0.0:
          target = replace(target, position=target.position + extra)
          self.last = max(self.last, extra)
        out.append(target)
      for event_id in tuple(self.age):
        if event_id not in counted:
          self.age[event_id] -= RUN_DOWN * elapsed
          if self.age[event_id] <= 0.0:
            del self.age[event_id]
      return tuple(out)
    except Exception:
      # whatever went wrong, the stop planner gets exactly what it would have had without this file
      self.errors += 1
      self.age.clear()
      self.time = None
      self.last = 0.0
      return targets
