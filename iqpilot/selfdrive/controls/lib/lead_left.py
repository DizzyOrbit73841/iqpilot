"""Evaluate a lost moving lead against its recent lateral motion relative to the planned path."""
from dataclasses import replace
import math

import numpy as np

GRACE = 0.35             # s a car must stay lost before anything is done (the stop planner's own grace time)
NEAR = 45.0              # m: only a car lost this near; further away its sideways place is too rough
MOVING = 3.0             # m/s: only a car that was moving; a standing car cannot leave
SIDE_MIN = 0.4           # m off our path at the last sighting ...
MOVE_MIN = 0.4           # ... and this much further off, on the same side, than REF_AGO seconds before
REF_AGO = 1.5            # s
REF_SPAN = 1.5           # s: "before" is the middle value of the sightings from REF_AGO to REF_AGO + REF_SPAN ago
HIST_MIN = 1.0           # s of sightings needed; with less than REF_AGO the first HIST_HEAD s stands in for "before"
HIST_HEAD = 0.3          # s
LAST_N = 3               # sightings whose middle value is "the last sighting"
JUMP_MAX = 0.5           # m: no jump sideways bigger than this from one sighting to the next since "before"
WHEEL_MAX = 20.0         # deg: our own wheel within this for the last STEADY seconds
STEADY = 1.0             # s
BLINK_QUIET = 2.0        # s without a blinker of ours
KEEP = REF_AGO + REF_SPAN + 0.5
CALL_GAP = 0.5           # s without a call: everything starts afresh
LEAD_SOURCES = ('lead0', 'lead1')


def middle(values):
  s = sorted(values)
  n = len(s)
  return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def side_of(lead, position):
  """A tracked car's sideways place from our planned path at its distance (m, + = right of the path); nan when it is
  not tracked or cannot be worked out. The model's y grows to the right, the radar message's yRel to the left."""
  if not lead.status:
    return float('nan')
  x = np.asarray(position.x, dtype=float)
  y = np.asarray(position.y, dtype=float)
  d, y_rel = float(lead.dRel), float(lead.yRel)
  if len(x) < 2 or len(x) != len(y) or not (np.isfinite(x).all() and np.isfinite(y).all() and math.isfinite(d) and math.isfinite(y_rel)):
    return float('nan')
  return -y_rel - float(np.interp(d, x, y))


def leaving(hist, wheel_hist, last_blink):
  """True when the sightings `hist` [(time, side, distance, speed)] end with the car leaving our path as described
  above. wheel_hist: [(time, wheel angle)] of ours. last_blink: time a blinker of ours was last on, or None."""
  if len(hist) < LAST_N:
    return False
  t_last, _, d_last, v_last = hist[-1]
  if t_last - hist[0][0] < HIST_MIN - 1e-6:
    return False
  if not (math.isfinite(d_last) and math.isfinite(v_last)) or d_last > NEAR or v_last < MOVING:
    return False
  last = middle([h[1] for h in hist[-LAST_N:]])
  before = [h for h in hist if REF_AGO - 1e-6 <= t_last - h[0] <= REF_AGO + REF_SPAN + 1e-6]
  if not before:
    before = [h for h in hist if h[0] - hist[0][0] <= HIST_HEAD + 1e-6]
  ref = middle([h[1] for h in before])
  if not (math.isfinite(last) and math.isfinite(ref)):
    return False
  if abs(last) < SIDE_MIN or (last - ref) * (1.0 if last > 0.0 else -1.0) < MOVE_MIN:
    return False
  since = [h[1] for h in hist if h[0] >= before[0][0]]
  if not all(math.isfinite(x) for x in since) or max(abs(b - a) for a, b in zip(since, since[1:], strict=False)) > JUMP_MAX:
    return False                               # a jump sideways: another car has taken that place, not one car moving over
  if last_blink is not None and t_last - last_blink < BLINK_QUIET:
    return False
  wheels = [w for t, w in wheel_hist if t_last - t <= STEADY + 1e-6 and t <= t_last + 1e-6]
  return bool(wheels) and all(math.isfinite(w) and abs(w) <= WHEEL_MAX for w in wheels)


class LeadLeft:
  def __init__(self):
    self.slots = {}         # slot (0, 1) -> dict(hist, seen, target, leaving): the car tracked there, while it is tracked
    self.wheel = []         # [(time, wheel angle)] of the last seconds
    self.blink = None       # time a blinker of ours was last on
    self.time = None
    self.fired = 0          # targets released so far (for tests and for reading back)
    self.last = None        # the event id released in the latest call, or None
    self.errors = 0

  def reset(self):
    self.slots.clear()
    self.wheel = []
    self.blink = None
    self.time = None
    self.last = None

  def watch(self, frame, leads, position, wheel_deg, blinker, targets):
    """The stop planner's targets, plus a released copy of the target of a car that was leaving when it was lost.

    frame: the StopFrame of this cycle. leads: (leadOne, leadTwo) of radarState. position: the driving model's planned
    path (modelV2.position, with .x and .y). wheel_deg: our wheel angle. blinker: a blinker of ours is on. targets:
    what the stop planner is about to be given. Returns a tuple like it.
    """
    try:
      sides = (side_of(leads[0], position), side_of(leads[1], position))
    except Exception:
      self.errors += 1
      self.reset()
      return targets
    return self.step(frame, leads, sides, wheel_deg, blinker, targets)

  def step(self, frame, leads, sides, wheel_deg, blinker, targets):
    """watch() with the sideways places already worked out: sides = (first car's, second car's), m, nan when unknown."""
    self.last = None
    try:
      now = float(frame.time)
      if self.time is not None and not 0.0 <= now - self.time <= CALL_GAP:
        self.reset()
      self.time = now
      self.wheel = [(t, w) for t, w in self.wheel if now - t <= KEEP] + [(now, float(wheel_deg))]
      if blinker:
        self.blink = now
      held = {}                                 # slot -> the target the stop planner is being given for the car there
      for target in targets:
        if target.source in LEAD_SOURCES and not target.released:
          held[int(target.source[-1])] = target
      out = list(targets)
      for slot in (0, 1):
        w = self.slots.get(slot)
        if leads[slot].status:
          if w is None:
            w = self.slots[slot] = dict(hist=[])
          w['seen'] = now
          w['hist'] = [h for h in w['hist'] if now - h[0] <= KEEP] + [(now, float(sides[slot]), float(leads[slot].dRel), float(leads[slot].vLead))]
          w['target'] = held.get(slot)          # None while that car is not being stopped for
          w['leaving'] = w['target'] is not None and leaving(w['hist'], self.wheel, self.blink)
        elif w is not None:
          # A signal, a turn or a second track during the grace period makes attribution ambiguous.
          if blinker or not math.isfinite(wheel_deg) or abs(wheel_deg) > WHEEL_MAX or leads[1 - slot].status:
            w['leaving'] = False
          if now - w['seen'] <= GRACE:
            continue
          if w['target'] is not None and w['leaving']:
            out.append(replace(w['target'], released=True))
            self.fired += 1
            self.last = w['target'].event_id
          del self.slots[slot]
      return tuple(out)
    except Exception:
      # whatever went wrong, the stop planner gets exactly what it would have had without this file
      self.errors += 1
      self.reset()
      return targets
