"""early_brake.py on its own: when it speaks up, how much it asks, and what it never does."""
import inspect
import random

import numpy as np
import pytest

from iqpilot.selfdrive.controls.lib import early_brake as eb
from iqpilot.selfdrive.controls.lib.early_brake import CAP, EarlyBrake, even_rate, slow_point

DT = 0.05
T = np.array([10.0 * (i / 32.0) ** 2 for i in range(33)])


def stop_plan(v, room):
  """A plan that brakes steadily from `v` to rest `room` metres on, on the model's time grid."""
  a = v * v / (2.0 * room)
  t = np.minimum(T, v / a)
  return (v * t - 0.5 * a * t * t), np.maximum(v - a * T, 0.0)


def flat_plan(v):
  return v * T, np.full(33, float(v))


def slow_plan(v, v_slow, room):
  """A plan that slows steadily to `v_slow` over `room` metres and then holds it."""
  a = (v * v - v_slow * v_slow) / (2.0 * room)
  t1 = (v - v_slow) / a
  t = np.minimum(T, t1)
  return (v * t - 0.5 * a * t * t) + v_slow * np.maximum(T - t1, 0.0), np.maximum(v - a * T, v_slow)


def run(brake, n, a_model, v, plan, active=True, lead=False):
  out = None
  for _ in range(n):
    out = brake.update(a_model, v, plan[0], plan[1], active, lead)
  return out


# --- reading the plan ----------------------------------------------------------------------------------------------

def test_the_numbers_are_the_tested_ones():
  assert (eb.SLOW_BAND, eb.SIGN_FRAC, eb.SIGN_DROP, eb.MIN_SPEED, eb.MIN_ROOM, eb.CONFIRM, eb.CAP, eb.BUILD, eb.RELEASE) == (
    0.3, 0.65, 3.0, 4.0, 5.0, 0.5, 1.3, 1.0, 2.0)


# --- which cars count as "a car ahead" (tune-up 3) -------------------------------------------------------------------

class Car:
  def __init__(self, d_rel, status=True):
    self.status, self.dRel = status, d_rel


NO_CAR = Car(0.0, False)


def test_the_far_car_numbers_are_the_tested_ones():
  assert (eb.GATE, eb.GAP_MIN_SPEED) == (3.0, 2.0)
  assert list(inspect.signature(EarlyBrake.near).parameters) == ['self', 'v_ego', 'leads']


def test_a_car_three_seconds_or_more_ahead_does_not_count():
  b = EarlyBrake(DT)
  assert b.near(13.0, (Car(39.1), NO_CAR)) is False             # 3.01 s behind it
  assert b.near(10.0, (Car(30.0), NO_CAR)) is False             # exactly 3 s: no longer near
  assert b.near(13.0, (Car(100.0), NO_CAR)) is False
  assert b.near(13.0, (NO_CAR, Car(60.0))) is False
  assert b.near(13.0, (NO_CAR, NO_CAR)) is False
  assert b.errors == 0


def test_a_car_less_than_three_seconds_ahead_counts():
  b = EarlyBrake(DT)
  assert b.near(13.0, (Car(38.9), NO_CAR)) is True              # 2.99 s behind it
  assert b.near(13.0, (Car(100.0), Car(20.0))) is True          # the second car is the near one
  assert b.near(13.0, (Car(5.0), NO_CAR)) is True
  assert b.near(30.0, (Car(89.0), NO_CAR)) is True and b.near(30.0, (Car(91.0), NO_CAR)) is False
  assert b.errors == 0


def test_at_walking_pace_the_gap_is_counted_at_two_metres_a_second():
  b = EarlyBrake(DT)
  assert b.near(0.5, (Car(5.9), NO_CAR)) is True                # 5.9 m at 2 m/s: 2.95 s
  assert b.near(0.5, (Car(6.1), NO_CAR)) is False


def test_a_car_that_cannot_be_read_counts_as_near():
  b = EarlyBrake(DT)
  assert b.near(13.0, (Car(float('nan')), NO_CAR)) is True
  assert b.near(float('nan'), (Car(60.0), NO_CAR)) is True
  assert b.near(13.0, (Car(float('inf')), NO_CAR)) is True
  assert b.errors == 0                                          # those are answered, not errors
  assert b.near(13.0, (object(), NO_CAR)) is True and b.errors == 1
  assert b.near(13.0, None) is True and b.errors == 2
  assert b.near('fast', (Car(60.0), NO_CAR)) is True and b.errors == 3


def test_a_car_that_is_not_tracked_is_not_read():
  b = EarlyBrake(DT)
  assert b.near(13.0, (Car(float('nan'), status=False), Car(1.0, status=False))) is False and b.errors == 0


def test_the_answer_is_a_plain_true_or_false_and_changes_nothing_inside():
  b = EarlyBrake(DT)
  x, v = stop_plan(13.0, 90.0)
  run(b, 40, -0.1, 13.0, (x, v))
  before = (b.timer, b.floor, b.sign)
  for cars in ((Car(60.0), NO_CAR), (Car(10.0), NO_CAR), (NO_CAR, NO_CAR)):
    assert type(b.near(13.0, cars)) is bool
  assert (b.timer, b.floor, b.sign) == before


def test_with_a_far_car_it_brakes_early_and_with_a_near_car_it_stays_out():
  plan = stop_plan(13.0, 90.0)
  far, close = EarlyBrake(DT), EarlyBrake(DT)
  for _ in range(60):
    a = far.update(-0.1, 13.0, plan[0], plan[1], True, far.near(13.0, (Car(60.0), NO_CAR)))
    c = close.update(-0.1, 13.0, plan[0], plan[1], True, close.near(13.0, (Car(30.0), NO_CAR)))
  assert a == pytest.approx(-(13.0 ** 2) / 180.0, abs=0.02)
  assert c == -0.1 and close.floor == 0.0


def test_closing_on_a_car_it_lets_go_gently_once_that_car_is_near():
  """We close at a steady 13 m/s on a car standing 70 m ahead while the plan shows the stop: the rule brakes while the
  car is far and lets go at its usual rate, not at once, when the gap falls under three seconds."""
  b = EarlyBrake(DT)
  gap, outs, nears = 70.0, [], []
  for _ in range(100):
    plan = stop_plan(13.0, max(gap - 4.0, 6.0))
    n = b.near(13.0, (Car(gap), NO_CAR))
    outs.append(b.update(0.0, 13.0, plan[0], plan[1], True, n))
    nears.append(n)
    gap -= 13.0 * DT
  k = nears.index(True)                                         # the cycle the car became near
  assert not any(nears[:k]) and all(nears[k:]) and 30 < k < 60
  assert outs[k - 1] < -1.0                                     # it was braking for the stop by then
  assert outs[k] == pytest.approx(outs[k - 1] + eb.RELEASE * DT, abs=1e-6)
  assert outs[-1] == 0.0 and max(o2 - o1 for o1, o2 in zip(outs[k - 1:], outs[k:], strict=False)) <= eb.RELEASE * DT + 1e-9



def test_the_slow_point_is_where_the_plan_first_gets_to_its_lowest_speed():
  x, v = stop_plan(13.0, 50.0)                              # at rest 50 m on, 7.7 s from now
  px, pv = slow_point(x, v)
  assert pv <= 0.3 and px == pytest.approx(50.0, abs=1.5)
  # a stop further off than the plan reaches: the point is the plan's end, and the even rate to it is the same braking
  x, v = stop_plan(13.0, 90.0)
  px, pv = slow_point(x, v)
  assert (px, pv) == (pytest.approx(x[-1]), pytest.approx(v[-1])) and pv > 3.0
  assert even_rate(13.0, px, pv) == pytest.approx(13.0 ** 2 / 180.0)
  # a plan that slows to 4 m/s and then picks up again: the point is where it first got down there, not the end
  x = np.linspace(0.0, 120.0, 33)
  v = np.r_[np.linspace(13.0, 4.0, 17), np.linspace(4.0, 9.0, 16)]
  px, pv = slow_point(x, v)
  assert pv == pytest.approx(4.0, abs=0.3) and px < x[17]
  # a plan that is down to a crawl by 40 m and creeps on to rest at 46 m: the point is where the crawl begins
  x = np.r_[np.linspace(0.0, 40.0, 21), np.linspace(40.5, 46.0, 12)]
  v = np.r_[np.linspace(13.0, 0.2, 21), np.linspace(0.18, 0.0, 12)]
  assert slow_point(x, v) == (pytest.approx(40.0), pytest.approx(0.2))
  # a flat plan: its "slow point" is its first point, at our own speed
  assert slow_point(*flat_plan(13.0)) == (0.0, 13.0)


def test_a_plan_that_cannot_be_read_gives_no_point():
  x, v = stop_plan(13.0, 90.0)
  assert slow_point(x[:20], v[:20]) is None
  assert slow_point([], []) is None
  bad = v.copy()
  bad[5] = float('nan')
  assert slow_point(x, bad) is None
  bad = x.copy()
  bad[9] = float('inf')
  assert slow_point(bad, v) is None


def test_the_even_rate_is_the_steady_braking_to_the_point_and_never_more_than_the_cap():
  assert even_rate(13.0, 90.0, 0.0) == pytest.approx(13.0 ** 2 / 180.0)       # 0.94: a stop 90 m on from 29 mph
  assert even_rate(15.0, 100.0, 4.0) == pytest.approx((225.0 - 16.0) / 200.0)   # 1.05: down to 9 mph in 100 m
  assert even_rate(15.0, 30.0, 0.0) == CAP                                     # would take 3.75: capped
  assert even_rate(15.0, 1.0, 0.0) == CAP


# --- when it speaks up ---------------------------------------------------------------------------------------------

def test_nothing_for_the_first_half_second_then_it_builds_up_to_the_even_rate():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  assert run(brake, 9, -0.1, 13.0, plan) == -0.1                 # 0.45 s of sign: still only the model's request
  assert brake.sign and brake.floor == 0.0
  out = run(brake, 3, -0.1, 13.0, plan)                          # 0.6 s: asking, building at 1.0 m/s^3
  assert out == pytest.approx(-0.15) and isinstance(out, float)
  out = run(brake, 30, -0.1, 13.0, plan)
  assert out == pytest.approx(-(13.0 ** 2) / 180.0, abs=0.02)    # settled at the even rate, 0.94
  assert brake.errors == 0


def test_it_never_asks_more_than_the_cap_and_builds_no_faster_than_built():
  brake = EarlyBrake(DT)
  plan = stop_plan(15.0, 40.0)                                   # an even stop from here would take 2.8
  outs = [brake.update(0.0, 15.0, plan[0], plan[1], True, False) for _ in range(80)]
  assert min(outs) == pytest.approx(-CAP)
  steps = np.diff(outs)
  assert steps.min() >= -eb.BUILD * DT - 1e-9


def test_when_the_sign_goes_it_lets_go_gently():
  brake = EarlyBrake(DT)
  run(brake, 60, 0.0, 13.0, stop_plan(13.0, 90.0))
  assert brake.floor < -0.9
  outs = [brake.update(0.2, 13.0, *flat_plan(13.0), True, False) for _ in range(20)]
  assert outs[0] == pytest.approx(-0.94 + eb.RELEASE * DT, abs=0.03)        # not gone at once
  assert outs[-1] == 0.2 and brake.floor == 0.0                             # gone within half a second, the model's request again


def test_the_model_asking_more_is_never_held_back():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  run(brake, 40, -0.1, 13.0, plan)
  assert brake.update(-2.4, 13.0, plan[0], plan[1], True, False) == -2.4
  assert brake.update(-0.95, 13.0, plan[0], plan[1], True, False) == -0.95
  assert brake.update(-0.5, 13.0, plan[0], plan[1], True, False) == pytest.approx(-0.94, abs=0.02)


def test_an_accelerating_request_toward_a_planned_stop_is_turned_into_the_even_braking():
  brake = EarlyBrake(DT)
  plan = stop_plan(10.0, 80.0)
  assert run(brake, 40, 1.0, 10.0, plan) == pytest.approx(-0.625, abs=0.02)


# --- when it stays silent ------------------------------------------------------------------------------------------

@pytest.mark.parametrize('case', ('flat', 'small_drop', 'drop_under_3', 'slow_car', 'too_near', 'lead', 'inactive', 'broken_plan'))
def test_it_stays_silent(case):
  brake = EarlyBrake(DT)
  v, a_model, active, lead = 13.0, 0.3, True, False
  plan = stop_plan(13.0, 90.0)
  if case == 'flat':
    plan = flat_plan(13.0)
  elif case == 'small_drop':
    plan = slow_plan(13.0, 9.0, 80.0)                      # 31% down: under the 35% the sign needs
  elif case == 'drop_under_3':
    v, plan = 6.0, slow_plan(6.0, 3.6, 30.0)               # 40% down but only 2.4 m/s
  elif case == 'slow_car':
    v, plan = 3.9, stop_plan(3.9, 20.0)
  elif case == 'too_near':
    plan = stop_plan(13.0, 4.5)
  elif case == 'lead':
    lead = True
  elif case == 'inactive':
    active = False
  elif case == 'broken_plan':
    plan = (plan[0][:10], plan[1][:10])
  for _ in range(60):
    assert brake.update(a_model, v, plan[0], plan[1], active, lead) == a_model
  assert brake.floor == 0.0 and brake.errors == 0


def test_a_sign_that_flickers_never_gets_to_ask():
  brake = EarlyBrake(DT)
  stop, flat = stop_plan(13.0, 90.0), flat_plan(13.0)
  for k in range(200):
    plan = flat if k % 9 == 8 else stop                    # the sign is never up for more than 0.4 s at a time
    assert brake.update(0.1, 13.0, plan[0], plan[1], True, False) == 0.1


def test_going_inactive_drops_everything_at_once():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  run(brake, 60, 0.0, 13.0, plan)
  assert brake.floor < -0.9
  assert brake.update(0.4, 13.0, plan[0], plan[1], False, False) == 0.4      # the accelerator, cruise off, standing
  assert (brake.floor, brake.timer, brake.sign) == (0.0, 0.0, False)
  assert run(brake, 9, 0.4, 13.0, plan) == 0.4                                # and it has to confirm afresh


def test_a_car_ahead_takes_it_out_and_it_lets_go_gently():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  run(brake, 60, 0.0, 13.0, plan)
  outs = [brake.update(0.0, 13.0, plan[0], plan[1], True, True) for _ in range(12)]
  assert outs[0] < -0.7 and outs[-1] == 0.0


# --- what it never does --------------------------------------------------------------------------------------------

def test_it_only_ever_adds_braking_and_never_past_the_cap():
  rng = random.Random(5)
  brake = EarlyBrake(DT)
  for _ in range(20000):
    v = rng.uniform(0.0, 40.0)
    kind = rng.random()
    if kind < 0.4:
      plan = stop_plan(max(v, 0.5), rng.uniform(3.0, 250.0))
    elif kind < 0.7:
      plan = slow_plan(max(v, 1.0), rng.uniform(0.0, max(v, 1.0) * 0.99), rng.uniform(5.0, 250.0))
    else:
      plan = flat_plan(v)
    a_model = rng.uniform(-3.5, 2.0)
    out = brake.update(a_model, v, plan[0], plan[1], rng.random() < 0.9, rng.random() < 0.1)
    assert out <= a_model
    assert out == a_model or out >= -CAP - 1e-9
  assert brake.errors == 0


def test_what_it_hands_back_is_a_plain_number():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  out = run(brake, 40, np.float64(-0.1), np.float32(13.0), plan)
  assert type(out) is float
  untouched = np.float64(-0.1)
  assert EarlyBrake(DT).update(untouched, 13.0, *flat_plan(13.0), True, False) is untouched


def test_anything_unexpected_hands_back_the_models_request():
  brake = EarlyBrake(DT)
  plan = stop_plan(13.0, 90.0)
  run(brake, 60, 0.0, 13.0, plan)
  assert brake.update(-0.2, 'fast', plan[0], plan[1], True, False) == -0.2
  assert brake.errors == 1 and brake.floor == 0.0
  assert brake.update(-0.2, 13.0, None, None, True, False) == -0.2
  assert brake.update(-0.2, 13.0, ['a'] * 33, plan[1], True, False) == -0.2
  assert brake.errors == 3
  assert run(brake, 40, -0.2, 13.0, plan) == pytest.approx(-0.94, abs=0.02)   # and it works again afterwards


def test_the_file_reads_nothing_but_its_inputs():
  src = inspect.getsource(eb)
  assert [line.strip() for line in src.splitlines() if line.startswith(('import ', 'from '))] == ['import math', 'import numpy as np']


# --- a whole approach ----------------------------------------------------------------------------------------------

class Approach:
  """A car coming up to a stop line with a 'model' that, like the real one, shows the stop in its plan from far out but
  asks for little until the braking needed has grown, and then asks what is needed."""
  def __init__(self, with_it, v=15.0, line=140.0):
    self.brake = EarlyBrake(DT) if with_it else None
    self.v, self.a, self.x, self.line = v, 0.0, 0.0, line
    self.asked = []

  def run(self):
    for _ in range(int(40 / DT)):
      room = self.line - self.x
      if room <= 0.3 or self.v <= 0.05:
        break
      need = self.v ** 2 / (2.0 * room)
      a_model = -need if need > 2.0 or room < 15.0 else -0.15 * need        # late, then all of it
      plan = stop_plan(self.v, room) if room < 110.0 else flat_plan(self.v)  # the plan shows the stop from 110 m out
      a = a_model if self.brake is None else self.brake.update(a_model, self.v, plan[0], plan[1], True, False)
      self.asked.append(a)
      self.a += (a - self.a) * DT / 0.3
      self.v = max(0.0, self.v + self.a * DT)
      self.x += self.v * DT
    return self


def test_a_whole_approach_is_evened_out_and_ends_at_the_same_place():
  late, early = Approach(False).run(), Approach(True).run()
  assert -min(late.asked) > 1.9                                   # the late braker's hardest
  assert -min(early.asked) < 1.35                                 # with the early start
  assert early.brake.errors == 0
  assert abs(early.x - late.x) < 3.0 and early.x <= early.line    # both reach the line, neither runs past it


# --- keeping it on once it is braking (tune-up 5) -------------------------------------------------------------------

def test_the_keep_numbers_are_the_tested_ones():
  assert (eb.HOLD_FRAC, eb.HOLD_DROP) == (0.9, 1.5)


def braking_for(v, v_slow, room, n=40):
  """An EarlyBrake that has been braking for n cycles, at `v` m/s, toward a slow point of `v_slow` m/s `room` metres on."""
  b = EarlyBrake(DT)
  run(b, n, 0.0, v, slow_plan(v, v_slow, room))
  assert b.sign and b.floor < -0.5
  return b


def as_tune_up_3(monkeypatch):
  """The start test as the keep test too: what the car did before this change."""
  monkeypatch.setattr(eb, 'HOLD_FRAC', eb.SIGN_FRAC)
  monkeypatch.setattr(eb, 'HOLD_DROP', eb.SIGN_DROP)


@pytest.mark.parametrize('v, kept', ((13.0, True), (12.0, True), (11.0, True), (10.9, True), (10.3, False), (9.8, False)))
def test_once_braking_it_is_kept_until_we_are_within_ninety_percent_and_one_and_a_half_metres_a_second(v, kept):
  """A turn taken at 9 m/s: the start test is gone below 13.8 m/s (9 is then more than 65% of our speed); the keep
  test holds down to about 10.5 m/s (9 + 1.5; the slow point reads up to 0.3 m/s above the plan's lowest speed)."""
  b = braking_for(20.0, 9.0, 100.0)
  plan = slow_plan(v, 9.0, 40.0)
  out = b.update(0.0, v, plan[0], plan[1], True, False)
  pv = slow_point(*plan)[1]
  assert b.sign is kept is (pv <= eb.HOLD_FRAC * v and v - pv >= eb.HOLD_DROP)
  if kept:
    assert out < -0.9 and b.timer > eb.CONFIRM                   # still braking
  else:
    assert out == pytest.approx(-1.3 + eb.RELEASE * DT) and b.timer == 0.0     # letting go, at the usual gentle rate


def test_at_highway_speed_it_is_the_ninety_percent_that_ends_it():
  """A slow-down from 83 to 51 mph: near the end, within 90% of our speed comes before within 1.5 m/s."""
  b = braking_for(37.0, 23.0, 250.0)
  plan = slow_plan(26.0, 23.0, 60.0)
  pv = slow_point(*plan)[1]
  assert pv <= 0.9 * 26.0 and 26.0 - pv >= 1.5
  b.update(0.0, 26.0, plan[0], plan[1], True, False)
  assert b.sign                                                  # the slow speed is at most 90% of ours: kept
  plan = slow_plan(25.0, 23.0, 50.0)
  pv = slow_point(*plan)[1]
  assert pv > 0.9 * 25.0 and 25.0 - pv >= 1.5
  b.update(0.0, 25.0, plan[0], plan[1], True, False)
  assert not b.sign                                              # more than 90% of ours, although 1.5 m/s or more below


def test_tune_up_3_let_go_there_half_way(monkeypatch):
  as_tune_up_3(monkeypatch)
  b = braking_for(20.0, 9.0, 100.0)
  b.update(0.0, 13.0, *slow_plan(13.0, 9.0, 40.0), True, False)
  assert not b.sign and b.timer == 0.0                           # 4 m/s above the turn's speed: let go


def test_the_keep_test_never_starts_it():
  """A plan whose slow speed is 80% of ours passes the keep test but not the start test: nothing, however long."""
  b = EarlyBrake(DT)
  plan = slow_plan(15.0, 12.0, 60.0)
  for _ in range(200):
    assert b.update(0.3, 15.0, plan[0], plan[1], True, False) == 0.3
  assert not b.sign and b.floor == 0.0 and b.timer == 0.0


def test_the_keep_test_applies_only_once_the_sign_has_held_half_a_second():
  start, keep_only = slow_plan(15.0, 5.0, 100.0), slow_plan(15.0, 12.0, 60.0)
  b = EarlyBrake(DT)
  run(b, 9, 0.0, 15.0, start)                                    # 0.45 s: not braking yet
  b.update(0.0, 15.0, keep_only[0], keep_only[1], True, False)
  assert not b.sign and b.timer == 0.0 and b.floor == 0.0
  b = EarlyBrake(DT)
  run(b, 10, 0.0, 15.0, start)                                   # 0.5 s: braking from this cycle on
  assert b.floor < 0.0
  b.update(0.0, 15.0, keep_only[0], keep_only[1], True, False)
  assert b.sign and b.floor < 0.0


def test_once_it_has_let_go_it_needs_the_start_test_again():
  b = braking_for(15.0, 5.0, 100.0)
  keep_only = slow_plan(15.0, 12.0, 60.0)
  b.update(0.0, 15.0, *flat_plan(15.0), True, False)            # the plan drops the slow-down for one cycle
  assert not b.sign and b.timer == 0.0
  outs = [b.update(0.0, 15.0, keep_only[0], keep_only[1], True, False) for _ in range(40)]
  assert not b.sign and outs[-1] == 0.0 and b.floor == 0.0
  assert max(np.diff(outs)) <= eb.RELEASE * DT + 1e-9            # and it let go at its usual gentle rate


@pytest.mark.parametrize('how', ('car ahead', 'inactive'))
def test_a_car_near_ahead_or_going_inactive_still_ends_it(how):
  b = braking_for(15.0, 5.0, 100.0)
  keep_only = slow_plan(15.0, 12.0, 60.0)
  b.update(0.0, 15.0, keep_only[0], keep_only[1], how != 'inactive', how == 'car ahead')
  assert not b.sign and b.timer == 0.0
  outs = [b.update(0.0, 15.0, keep_only[0], keep_only[1], True, False) for _ in range(40)]
  assert outs[-1] == 0.0 and not b.sign                          # and the keep test does not bring it back


@pytest.mark.parametrize('case', ('slow point too near', 'too slow', 'plan unreadable'))
def test_the_keep_test_still_needs_room_speed_and_a_plan(case):
  b = braking_for(15.0, 5.0, 100.0)
  if case == 'slow point too near':
    v, plan = 9.0, slow_plan(9.0, 5.0, 4.5)
  elif case == 'too slow':
    v, plan = 3.9, slow_plan(3.9, 1.0, 20.0)
  else:
    p = slow_plan(12.0, 5.0, 40.0)
    v, plan = 12.0, (p[0][:10], p[1][:10])
  b.update(0.0, v, plan[0], plan[1], True, False)
  assert not b.sign and b.timer == 0.0 and b.errors == 0


class TurnApproach:
  """A car coming up to a turn it takes at `v_turn`, with a 'model' that shows the turn's speed in its plan from `show`
  metres out but asks for little until the braking needed has grown past 1.6, then asks what is needed."""
  def __init__(self, v=22.0, v_turn=12.0, turn=200.0, show=150.0):
    self.brake = EarlyBrake(DT)
    self.v, self.v_turn, self.turn, self.show = v, v_turn, turn, show
    self.a, self.x, self.asked = 0.0, 0.0, []

  def run(self):
    for _ in range(int(40 / DT)):
      room = self.turn - self.x
      if room <= 0.3:
        break
      need = max(self.v ** 2 - self.v_turn ** 2, 0.0) / (2.0 * room)
      a_model = -need if need > 1.6 or room < 15.0 else -0.15 * need
      plan = slow_plan(self.v, self.v_turn, room) if room < self.show and self.v > self.v_turn + 0.05 else flat_plan(self.v)
      a = self.brake.update(a_model, self.v, plan[0], plan[1], True, False)
      self.asked.append(a)
      self.a += (a - self.a) * DT / 0.3
      self.v = max(0.0, self.v + self.a * DT)
      self.x += self.v * DT
    return self

  def steps(self):
    """Separate brakings: past 0.5, then eased under 0.25 for half a second or more, then past 0.5 again."""
    a = np.array(self.asked)
    hard = a < -0.5
    if not hard.any():
      return 0
    q0 = int(np.argmax(hard))
    easy = np.flatnonzero(a[q0:] > -0.25)
    if not len(easy):
      return 1
    parts = np.split(easy, np.flatnonzero(np.diff(easy) > 1) + 1)
    return 1 + sum(1 for p in parts if len(p) >= 10 and (a[q0 + p[-1]:] < -0.5).any())


def test_a_turn_that_braked_in_two_steps_now_brakes_in_one(monkeypatch):
  """From 49 mph to a turn taken at 27 mph: before, the rule let go 75 m out and the model braked again later."""
  kept = TurnApproach().run()
  as_tune_up_3(monkeypatch)
  before = TurnApproach().run()
  assert before.steps() == 2 and kept.steps() == 1
  assert -min(kept.asked) < -min(before.asked) - 0.05
  assert abs(kept.v - kept.v_turn) < 0.3 and abs(before.v - before.v_turn) < 0.3
  assert kept.brake.errors == 0


@pytest.mark.parametrize('case', (dict(v=20.0, v_turn=9.0, turn=170.0, show=130.0), dict(v=20.0, v_turn=6.0, turn=170.0, show=130.0),
                                  dict(v=15.0, v_turn=5.0, turn=130.0, show=100.0)))
def test_other_turns_are_one_braking_and_never_harder_than_before(case, monkeypatch):
  kept = TurnApproach(**case).run()
  as_tune_up_3(monkeypatch)
  before = TurnApproach(**case).run()
  assert kept.steps() == 1
  assert -min(kept.asked) <= -min(before.asked) + 0.01
  assert abs(kept.v - kept.v_turn) < 0.3


def test_tune5_changes_the_hold_but_preserves_tune4_onset():
  old, new = EarlyBrake(DT, hold=False), EarlyBrake(DT, hold=True)
  for _ in range(40):
    assert run(old, 1, 0., 16., slow_plan(16., 9., 80.)) == run(new, 1, 0., 16., slow_plan(16., 9., 80.))
  assert old.floor < 0
  assert run(old, 30, 0., 12., slow_plan(12., 9., 45.)) == 0.
  assert run(new, 30, 0., 12., slow_plan(12., 9., 45.)) < 0.
