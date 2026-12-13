"""lead_left.py on its own: when a lost car counts as having left our lane, and what the file never does."""
from dataclasses import dataclass
import math
import random

import pytest

from iqpilot.selfdrive.controls.lib import lead_left as ll
from iqpilot.selfdrive.controls.lib.lead_left import LeadLeft, leaving, side_of

DT = 0.05
NAN = float('nan')


@dataclass(frozen=True)
class Target:
  event_id: int
  source: str
  position: float = 50.0
  observed_at: float = 0.0
  stop_time: float = 0.0
  stationary: bool = False
  uncertainty: float = 0.5
  released: bool = False


class Frame:
  def __init__(self, time):
    self.time, self.speed = time, 12.0


class Car:
  def __init__(self, d=30.0, v=8.0, y_rel=0.0, status=True):
    self.status, self.dRel, self.vLead, self.yRel = status, d, v, y_rel


class Path:
  def __init__(self, x=(0.0, 100.0), y=(0.0, 0.0)):
    self.x, self.y = list(x), list(y)


NO_CAR = Car(status=False)


def drift(start=0.0, end=0.8, seconds=3.0, hold=1.5, d=30.0, v=8.0):
  """Sightings [(time, side, distance, speed)]: on our path for `hold` s, then sliding steadily from start to end."""
  n = int(seconds / DT)
  k0 = int(hold / DT)
  return [(k * DT, start if k < k0 else start + (end - start) * (k - k0 + 1) / (n - k0), d, v) for k in range(n)]


def calm(seconds=4.0, angle=2.0):
  return [(k * DT, angle) for k in range(int(seconds / DT))]


def test_the_numbers_are_the_tested_ones():
  assert (ll.GRACE, ll.NEAR, ll.MOVING, ll.SIDE_MIN, ll.MOVE_MIN, ll.REF_AGO, ll.REF_SPAN, ll.HIST_MIN, ll.HIST_HEAD, ll.LAST_N, ll.JUMP_MAX,
          ll.WHEEL_MAX, ll.STEADY, ll.BLINK_QUIET, ll.CALL_GAP) == (0.35, 45.0, 3.0, 0.4, 0.4, 1.5, 1.5, 1.0, 0.3, 3, 0.5, 20.0, 1.0, 2.0, 0.5)


# --- the sideways place ------------------------------------------------------------------------------------------------

def test_the_side_is_measured_from_our_path_and_is_positive_to_the_right():
  straight = Path()
  assert side_of(Car(y_rel=0.0), straight) == 0.0
  assert side_of(Car(y_rel=-1.0), straight) == pytest.approx(1.0)       # the radar message counts left as positive
  assert side_of(Car(y_rel=1.0), straight) == pytest.approx(-1.0)
  bend = Path(x=(0.0, 20.0, 40.0), y=(0.0, 0.5, 2.0))                   # our path goes right
  assert side_of(Car(d=30.0, y_rel=-1.25), bend) == pytest.approx(0.0)   # a car on our path in the bend is dead ahead
  assert side_of(Car(d=30.0, y_rel=0.0), bend) == pytest.approx(-1.25)


def test_no_side_for_a_car_that_is_not_tracked_or_a_path_that_cannot_be_read():
  assert math.isnan(side_of(NO_CAR, Path()))
  for path in (Path(x=(), y=()), Path(x=(0.0,), y=(0.0,)), Path(x=(0.0, 50.0), y=(0.0,)), Path(x=(0.0, NAN), y=(0.0, 0.0))):
    assert math.isnan(side_of(Car(), path))
  assert math.isnan(side_of(Car(d=NAN), Path())) and math.isnan(side_of(Car(y_rel=NAN), Path()))


# --- leaving or not ------------------------------------------------------------------------------------------------------

def test_a_near_moving_car_sliding_off_our_path_is_leaving():
  assert leaving(drift(), calm(), None) is True
  assert leaving(drift(end=-0.8), calm(), None) is True                 # either side


@pytest.mark.parametrize("case", ["far", "slow", "little_off", "little_move", "coming_back", "always_off", "jump", "blinker", "wheel", "wheel_just_before",
                                  "short", "side_unknown", "few", "no_wheel"])
def test_it_is_not_leaving(case):
  hist, wheel, blink = drift(), calm(), None
  if case == "far":
    hist = drift(d=45.5)
  elif case == "slow":
    hist = drift(v=2.9)
  elif case == "little_off":
    hist = drift(start=-0.2, end=0.39)                                  # moved far enough but ends under 0.4 m off
  elif case == "little_move":
    hist = drift(start=0.5, end=0.85)                                   # well off, but only 0.35 m further than before
  elif case == "coming_back":
    hist = drift(start=1.5, end=0.6)                                    # off our path but moving toward it
  elif case == "always_off":
    hist = drift(start=1.0, end=1.0)                                    # a car in the next lane that stays there
  elif case == "jump":
    hist = drift(start=0.0, end=0.0)
    hist = hist[:-8] + [(t, 0.9, d, v) for t, _, d, v in hist[-8:]]      # 0.9 m in one step: another car, not a move
  elif case == "blinker":
    blink = hist[-1][0] - 1.9
  elif case == "wheel":
    wheel = calm(angle=21.0)
  elif case == "wheel_just_before":
    wheel = [(t, 30.0 if abs(t - (hist[-1][0] - 0.9)) < 1e-6 else 2.0) for t, _ in calm()]
  elif case == "short":
    hist = drift(seconds=0.9, hold=0.2)
  elif case == "side_unknown":
    hist = [(t, NAN if k == len(hist) - 10 else s, d, v) for k, (t, s, d, v) in enumerate(hist)]
  elif case == "few":
    hist = hist[-2:]
  elif case == "no_wheel":
    wheel = []
  assert leaving(hist, wheel, blink) is False


def test_the_limits_sit_where_they_are_written():
  assert leaving(drift(d=45.0), calm(), None) and leaving(drift(v=3.0), calm(), None)
  assert leaving(drift(end=0.43), calm(), None) and not leaving(drift(end=0.41), calm(), None)
  assert leaving(drift(), calm(angle=20.0), None) and leaving(drift(), calm(angle=-20.0), None)
  last = drift()[-1][0]
  assert leaving(drift(), calm(), last - 2.0) and not leaving(drift(), calm(), last - 1.95)
  assert leaving(drift(seconds=1.25, hold=0.3), calm(), None)            # a short sighting: its first 0.3 s stands in for "before"


# --- the class -------------------------------------------------------------------------------------------------------------

DEFAULT_TARGET = Target(7, 'lead0')


def follow(left, sides, target=DEFAULT_TARGET, t0=0.0, d=30.0, v=8.0, wheel=2.0, blinker=False, slot=0):
  """The car in `slot` tracked for len(sides) cycles with those sideways places, the stop planner stopping for it."""
  out = None
  for k, side in enumerate(sides):
    leads = [NO_CAR, NO_CAR]
    leads[slot] = Car(d, v)
    s = [NAN, NAN]
    s[slot] = side
    out = left.step(Frame(t0 + k * DT), tuple(leads), tuple(s), wheel, blinker, (target,) if target is not None else ())
    assert out == ((target,) if target is not None else ())            # while the car is tracked nothing is ever added
  return t0 + len(sides) * DT


def lost(left, t0, cycles, targets=()):
  outs = []
  for k in range(cycles):
    outs.append(left.step(Frame(t0 + k * DT), (NO_CAR, NO_CAR), (NAN, NAN), 2.0, False, targets))
  return outs


SLIDE = [h[1] for h in drift()]


def test_a_car_that_was_leaving_is_released_once_after_the_grace_time():
  left = LeadLeft()
  target = Target(7, 'lead0', position=61.5)
  t = follow(left, SLIDE, target)
  outs = lost(left, t, 20)
  first = next(k for k, o in enumerate(outs) if o)
  assert first == 7                                                     # the 8th cycle without it: 0.40 s, the first past 0.35
  assert outs[first] == (Target(7, 'lead0', position=61.5, released=True),)
  assert all(o == () for k, o in enumerate(outs) if k != first)
  assert left.fired == 1 and left.errors == 0 and left.slots == {}


def test_what_the_stop_planner_is_given_is_passed_on_untouched_with_the_release_after_it():
  left = LeadLeft()
  t = follow(left, SLIDE, Target(7, 'lead0'))
  other = (Target(3, 'model', stationary=True), Target(9, 'lead1', released=True))
  outs = lost(left, t, 8, targets=other)
  assert all(o == other for o in outs[:7]) and outs[7] == other + (Target(7, 'lead0', released=True),)


def test_a_car_that_comes_back_within_the_grace_time_is_not_released():
  left = LeadLeft()
  t = follow(left, SLIDE)
  assert lost(left, t, 7) == [()] * 7
  t = follow(left, [0.8] * 5, t0=t + 7 * DT)
  assert left.fired == 0
  assert any(lost(left, t, 12))                                          # and when it then goes for good, it still is


def test_a_car_lost_dead_ahead_is_never_released():
  left = LeadLeft()
  t = follow(left, [0.05] * 80)
  assert lost(left, t, 60) == [()] * 60 and left.fired == 0


def test_a_car_the_stop_planner_was_not_stopping_for_is_never_released():
  left = LeadLeft()
  t = follow(left, SLIDE, target=None)                                   # no target at all for it
  assert lost(left, t, 30) == [()] * 30
  left = LeadLeft()
  t = follow(left, SLIDE[:-1], Target(7, 'lead0'))
  let_go = (Target(7, 'lead0', released=True),)                          # the stop planner itself let it go at the last sighting
  assert left.step(Frame(t), (Car(), NO_CAR), (SLIDE[-1], NAN), 2.0, False, let_go) == let_go
  assert lost(left, t + DT, 30) == [()] * 30 and left.fired == 0


def test_the_second_car_ahead_is_treated_the_same():
  left = LeadLeft()
  t = follow(left, SLIDE, Target(8, 'lead1'), slot=1)
  outs = lost(left, t, 10)
  assert outs[7] == (Target(8, 'lead1', released=True),) and left.fired == 1


def test_our_own_blinker_or_turning_keeps_it_out():
  for kw in (dict(blinker=True), dict(wheel=25.0), dict(wheel=-25.0)):
    left = LeadLeft()
    t = follow(left, SLIDE, **kw)
    assert lost(left, t, 30) == [()] * 30 and left.fired == 0


def test_a_standing_or_far_car_is_never_released():
  for kw in (dict(v=0.0), dict(v=2.9), dict(d=46.0)):
    left = LeadLeft()
    t = follow(left, SLIDE, **kw)
    assert lost(left, t, 30) == [()] * 30 and left.fired == 0


def test_a_break_in_the_calls_starts_everything_afresh():
  left = LeadLeft()
  t = follow(left, SLIDE)
  assert left.step(Frame(t + 0.6), (NO_CAR, NO_CAR), (NAN, NAN), 2.0, False, ()) == ()
  assert left.slots == {} and lost(left, t + 0.65, 20) == [()] * 20 and left.fired == 0
  left = LeadLeft()
  follow(left, SLIDE)
  left.reset()
  assert left.slots == {} and left.wheel == [] and left.blink is None and left.time is None


def test_watch_works_the_side_out_from_the_path_and_does_the_same():
  a, b = LeadLeft(), LeadLeft()
  path = Path()
  target = Target(7, 'lead0')
  for k, side in enumerate(SLIDE):
    car = Car(y_rel=-side)
    assert a.watch(Frame(k * DT), (car, NO_CAR), path, 2.0, False, (target,)) == b.step(Frame(k * DT), (car, NO_CAR), (side, NAN), 2.0, False, (target,))
  for k in range(len(SLIDE), len(SLIDE) + 10):
    assert a.watch(Frame(k * DT), (NO_CAR, NO_CAR), path, 2.0, False, ()) == b.step(Frame(k * DT), (NO_CAR, NO_CAR), (NAN, NAN), 2.0, False, ())
  assert a.fired == b.fired == 1


def test_anything_unexpected_hands_back_what_it_was_given():
  left = LeadLeft()
  targets = (Target(7, 'lead0'),)
  assert left.step(Frame(0.0), (object(), NO_CAR), (0.0, NAN), 2.0, False, targets) is targets and left.errors == 1
  assert left.step(Frame('x'), (Car(), NO_CAR), (0.0, NAN), 2.0, False, targets) is targets and left.errors == 2
  assert left.watch(Frame(0.0), (Car(), NO_CAR), None, 2.0, False, targets) is targets and left.errors == 3
  assert left.step(Frame(0.0), (Car(), NO_CAR), (0.0, NAN), None, False, targets) is targets and left.errors == 4
  assert left.slots == {} and left.fired == 0


def test_it_only_ever_adds_released_copies_of_targets_of_cars_no_longer_tracked():
  rng = random.Random(4)
  left = LeadLeft()
  t, fired, held = 0.0, 0, {}
  for _ in range(20000):
    t += DT
    leads, sides, targets = [], [], []
    for slot in (0, 1):
      on = rng.random() < 0.9
      leads.append(Car(rng.uniform(5, 60), rng.uniform(0, 15)) if on else NO_CAR)
      sides.append(rng.gauss(0.0, 1.0) if on else NAN)
      if on and rng.random() < 0.8:
        targets.append(Target(rng.randint(1, 4), f'lead{slot}', released=rng.random() < 0.2))
    targets = tuple(targets)
    out = left.step(Frame(t), tuple(leads), tuple(sides), rng.uniform(-30, 30), rng.random() < 0.05, targets)
    assert out[:len(targets)] == targets
    for extra in out[len(targets):]:
      slot = int(extra.source[-1])
      assert extra.released and not leads[slot].status and extra.event_id == held[slot]
      fired += 1
    for target in targets:
      if not target.released:
        held[int(target.source[-1])] = target.event_id
  assert left.errors == 0 and left.fired == fired


def test_the_file_reads_nothing_but_its_inputs():
  import inspect
  src = inspect.getsource(ll)
  for word in ("Params", "open(", "messaging", "import os", "import sys", "time.", "socket", "subprocess", "print("):
    assert word not in src, word


@pytest.mark.parametrize(('wheel', 'blinker', 'other'), [(21.0, False, NO_CAR), (NAN, False, NO_CAR), (0.0, True, NO_CAR), (0.0, False, Car())])
def test_ambiguity_during_grace_cancels_release(wheel, blinker, other):
  left = LeadLeft()
  t = follow(left, SLIDE)
  left.step(Frame(t), (NO_CAR, other), (NAN, 0.0), wheel, blinker, ())
  assert lost(left, t + DT, 20) == [()] * 20
  assert left.fired == 0 and left.errors == 0
