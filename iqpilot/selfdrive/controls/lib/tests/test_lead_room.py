"""lead_room.py on its own and with IQ's real stop planner classes: what it moves, by how much, and what it never does."""
import math
import random
from dataclasses import replace
from types import SimpleNamespace

import pytest

from iqpilot.selfdrive.controls.lib import lead_room as lr
from iqpilot.selfdrive.controls.lib.lead_room import GIVE, LeadRoom, room
from iqpilot.selfdrive.controls.lib.stop_offset import LeadStopTargets, StopFrame, StopOffset, StopTarget

DT = 0.05
TIMES = tuple(10.0 * (i / 32) ** 2 for i in range(17))


def lead(d_rel=30.0, v=10.0, a=-1.0, status=True, track=7):
  return SimpleNamespace(status=status, dRel=d_rel, vLead=v, vRel=0.0, aLeadK=a, aLeadTau=1.5, modelProb=1.0, radarTrackId=track)


def no_lead():
  return lead(0.0, 0.0, 0.0, status=False, track=-1)


def target(source='lead0', position=50.0, stationary=False, released=False, event_id=1):
  return StopTarget(event_id, source, position, 0.0, 5.0, stationary, released=released)


def frame(speed=12.0, position=0.0, now=0.0, accel=0.0):
  return StopFrame(now, position, speed, accel, True, False, accel, speed)


# --- the amount ---------------------------------------------------------------------------------------------------

def test_the_numbers_are_the_tested_ones():
  assert (lr.GIVE, lr.FADE_FULL_SPEED, lr.FADE_ZERO_SPEED, lr.ROOM_ZERO, lr.ROOM_FULL, lr.GAP_MIN_SPEED) == (4.6, 5.0, 0.0, 1.0, 1.5, 2.0)
  assert (lr.PERSIST_FULL, lr.PERSIST_ZERO, lr.RUN_DOWN, lr.CALL_GAP) == (1.0, 4.0, 1.0, 0.5)


def test_a_full_car_length_behind_a_rolling_car_with_room():
  assert room(10.0, 30.0, 12.0) == pytest.approx(4.6)          # 2.5 s behind a car doing 22 mph
  assert room(5.0, 18.0, 12.0) == pytest.approx(4.6)           # just at both limits: 5 m/s, 1.5 s


def test_it_shrinks_with_the_car_aheads_speed_and_is_gone_when_it_stands():
  assert room(2.5, 30.0, 12.0) == pytest.approx(2.3)
  assert room(1.0, 30.0, 12.0) == pytest.approx(0.92)
  assert room(0.0, 30.0, 12.0) == 0.0
  assert room(-0.3, 30.0, 12.0) == 0.0                         # a car measured as rolling back


def test_none_of_it_when_close_and_all_of_it_from_a_second_and_a_half():
  v = 12.0
  assert room(10.0, 1.0 * v, v) == 0.0
  assert room(10.0, 0.6 * v, v) == 0.0
  assert room(10.0, 1.25 * v, v) == pytest.approx(2.3)
  assert room(10.0, 1.5 * v, v) == pytest.approx(4.6)
  assert room(10.0, 3.0 * v, v) == pytest.approx(4.6)


def test_the_gap_in_seconds_is_never_worked_out_below_walking_pace():
  # at a crawl the gap in metres over our speed would read as many seconds; 2 m/s is used instead
  assert room(10.0, 2.0, 0.2) == 0.0                           # 2 m behind: 1.0 s at 2 m/s
  assert room(10.0, 2.5, 0.2) == pytest.approx(2.3)
  assert room(10.0, 3.0, 0.0) == pytest.approx(4.6)


@pytest.mark.parametrize('bad', (float('nan'), float('inf'), -float('inf')))
def test_a_value_that_is_not_a_number_gives_nothing(bad):
  assert room(bad, 30.0, 12.0) == 0.0
  assert room(10.0, bad, 12.0) == 0.0
  assert room(10.0, 30.0, bad) == 0.0


def test_no_gap_gives_nothing():
  assert room(10.0, 0.0, 12.0) == 0.0
  assert room(10.0, -5.0, 12.0) == 0.0


def test_never_negative_never_more_than_a_car_length_and_never_less_for_more_room():
  rng = random.Random(7)
  for _ in range(20000):
    v_lead, gap, v = rng.uniform(-2.0, 45.0), rng.uniform(-5.0, 150.0), rng.uniform(0.0, 45.0)
    r = room(v_lead, gap, v)
    assert 0.0 <= r <= GIVE
    assert room(v_lead + rng.uniform(0.0, 5.0), gap, v) >= r - 1e-12          # a faster car ahead: not less
    assert room(v_lead, gap + rng.uniform(0.0, 20.0), v) >= r - 1e-12         # a longer gap: not less
    assert room(v_lead, gap, v + rng.uniform(0.0, 10.0)) <= r + 1e-12         # more speed of ours at the same gap: not more


# --- only while the braking is new ---------------------------------------------------------------------------------

def test_the_room_is_there_for_a_second_and_gone_after_four():
  assert room(10.0, 30.0, 12.0, age=0.0) == pytest.approx(4.6)
  assert room(10.0, 30.0, 12.0, age=1.0) == pytest.approx(4.6)
  assert room(10.0, 30.0, 12.0, age=2.5) == pytest.approx(2.3)
  assert room(10.0, 30.0, 12.0, age=4.0) == 0.0
  assert room(10.0, 30.0, 12.0, age=60.0) == 0.0
  assert room(10.0, 30.0, 12.0, age=float('nan')) == 0.0


def moved_by(room_now, now, targets, leads=None):
  out = room_now.adjust(frame(12.0, now=now), leads or (lead(30.0, 10.0), no_lead()), targets)
  return [o.position - t.position for o, t in zip(out, targets, strict=True)]


def test_a_car_that_keeps_braking_has_the_room_for_a_second_and_has_lost_it_after_four():
  room_now = LeadRoom()
  t = target(position=50.0)
  moved = [moved_by(room_now, k * DT, (t,))[0] for k in range(100)]
  assert moved[0] == pytest.approx(4.6) and moved[20] == pytest.approx(4.6)       # to 1.0 s: all of it
  assert moved[50] == pytest.approx(2.3, abs=0.03)                               # 2.5 s: half
  assert moved[80] == 0.0 and moved[-1] == 0.0                                   # from 4.0 s: none
  assert all(b <= a + 1e-9 for a, b in zip(moved, moved[1:], strict=False))      # it never comes back while the braking lasts
  assert room_now.errors == 0


def test_a_pause_in_the_braking_gives_back_only_as_much_as_the_pause_was_long():
  room_now = LeadRoom()
  t = target(position=50.0)
  gone = replace(t, released=True)
  now = 0.0
  for _ in range(61):                                  # 3.0 s of braking
    moved_by(room_now, now, (t,))
    now += DT
  assert moved_by(room_now, now, (t,))[0] == pytest.approx(room(10.0, 30.0, 12.0, age=3.05), abs=0.02)
  now += DT
  for _ in range(30):                                  # 1.5 s in which that car is not taken as stopping
    assert moved_by(room_now, now, (gone,)) == [0.0]
    now += DT
  assert moved_by(room_now, now, (t,))[0] == pytest.approx(room(10.0, 30.0, 12.0, age=1.60), abs=0.05)
  now += DT
  for _ in range(100):                                 # a long pause: the count is gone altogether
    moved_by(room_now, now, (gone,))
    now += DT
  assert moved_by(room_now, now, (t,))[0] == pytest.approx(4.6)
  assert len(room_now.age) == 1


def test_a_new_car_starts_afresh_and_two_cars_are_counted_apart():
  room_now = LeadRoom()
  leads = (lead(30.0, 10.0), lead(60.0, 10.0, track=9))
  a, b, c = target('lead0', 50.0, event_id=1), target('lead1', 80.0, event_id=2), target('lead0', 50.0, event_id=3)
  now = 0.0
  for _ in range(60):                                  # the first car brakes for 3 s
    moved_by(room_now, now, (a,), leads)
    now += DT
  first, second = moved_by(room_now, now, (a, b), leads)         # now the second one starts
  assert first == pytest.approx(room(10.0, 30.0, 12.0, age=3.0), abs=0.02) and second == pytest.approx(4.6)
  now += DT
  for _ in range(60):
    moved_by(room_now, now, (a, b), leads)
    now += DT
  first, second = moved_by(room_now, now, (a, b), leads)
  assert first == 0.0 and second == pytest.approx(room(10.0, 60.0, 12.0, age=3.10), abs=0.02)   # counted from the cycle it first showed in
  # another car takes the first one's place (the stop planner gives it a new number): all of it again
  assert moved_by(room_now, now + DT, (c, b), leads)[0] == pytest.approx(4.6)


def test_a_gap_between_calls_starts_the_counts_afresh():
  room_now = LeadRoom()
  t = target(position=50.0)
  for k in range(100):
    moved_by(room_now, k * DT, (t,))
  assert moved_by(room_now, 100 * DT, (t,)) == [0.0]
  assert moved_by(room_now, 100 * DT + 0.6, (t,))[0] == pytest.approx(4.6)       # cruise was off, or the accelerator down
  room_now.reset()
  assert room_now.age == {} and room_now.time is None


def test_the_same_target_listed_twice_is_counted_once():
  room_now = LeadRoom()
  t = target(position=50.0)
  for k in range(41):                                  # 2.0 s
    moved = moved_by(room_now, k * DT, (t, t))
  assert moved[0] == moved[1] == pytest.approx(room(10.0, 30.0, 12.0, age=2.0), abs=0.02)


# --- what it moves -------------------------------------------------------------------------------------------------

def test_a_rolling_car_aheads_target_is_moved_on_and_nothing_else_about_it_changes():
  room_now = LeadRoom()
  t = target(position=50.0)
  out = room_now.adjust(frame(12.0), (lead(30.0, 10.0), no_lead()), (t,))
  assert isinstance(out, tuple) and len(out) == 1
  assert out[0].position == pytest.approx(54.6)
  assert replace(out[0], position=t.position) == t
  assert room_now.last == pytest.approx(4.6) and room_now.errors == 0


def test_each_target_goes_with_its_own_car():
  out = LeadRoom().adjust(frame(12.0), (lead(30.0, 10.0), lead(60.0, 2.5, track=9)), (target('lead0', 50.0, event_id=1), target('lead1', 70.0, event_id=2)))
  assert [t.position for t in out] == pytest.approx([54.6, 72.3])
  assert [t.event_id for t in out] == [1, 2]
  # the same two targets the other way round still go with their own car
  out = LeadRoom().adjust(frame(12.0), (lead(30.0, 10.0), lead(60.0, 2.5, track=9)), (target('lead1', 70.0, event_id=2), target('lead0', 50.0, event_id=1)))
  assert [t.position for t in out] == pytest.approx([72.3, 54.6])


def test_what_it_leaves_alone():
  leads = (lead(30.0, 10.0), lead(60.0, 10.0))
  for t in (target(stationary=True),                 # a car that stands
            target(released=True),                   # a target the stop planner is letting go of
            target(source='model'),                  # a stop that is not for a car ahead
            target(source='stopLine'),
            target(source='lead2')):
    out = LeadRoom().adjust(frame(12.0), leads, (t,))
    assert out == (t,)
  # a car no longer measured, a car too close, a car at rest that is not flagged as standing
  for l0 in (lead(30.0, 10.0, status=False), lead(10.0, 10.0), lead(30.0, 0.0)):
    t = target()
    assert LeadRoom().adjust(frame(12.0), (l0, no_lead()), (t,)) == (t,)


def test_no_targets_is_no_targets():
  room_now = LeadRoom()
  assert room_now.adjust(frame(12.0), (no_lead(), no_lead()), ()) == ()
  assert room_now.last == 0.0 and room_now.errors == 0


def test_a_target_is_only_ever_moved_further_on_and_by_no_more_than_a_car_length():
  rng = random.Random(11)
  room_now = LeadRoom()
  for _ in range(5000):
    leads = tuple(lead(rng.uniform(0.0, 120.0), rng.uniform(-1.0, 40.0), rng.uniform(-6.0, 2.0), status=rng.random() < 0.8) for _ in range(2))
    targets = tuple(target(rng.choice(('lead0', 'lead1', 'model')), rng.uniform(-10.0, 200.0), stationary=rng.random() < 0.2, released=rng.random() < 0.2,
                           event_id=i) for i in range(rng.randrange(0, 4)))
    out = room_now.adjust(frame(rng.uniform(0.0, 40.0)), leads, targets)
    assert len(out) == len(targets) and room_now.errors == 0
    for before, after in zip(targets, out, strict=True):
      assert 0.0 <= after.position - before.position <= GIVE + 1e-9
      assert replace(after, position=before.position) == before


def test_anything_unexpected_hands_back_exactly_what_came_in():
  room_now = LeadRoom()
  targets = (target(),)
  broken = SimpleNamespace(status=True)                       # a car ahead with no speed or distance on it
  assert room_now.adjust(frame(12.0), (broken, no_lead()), targets) is targets
  assert room_now.errors == 1 and room_now.last == 0.0
  assert room_now.adjust(frame(12.0), (), targets) is targets                    # no cars at all for a car's target
  assert room_now.adjust(SimpleNamespace(), (lead(), no_lead()), targets) is targets   # a frame without a speed
  assert room_now.errors == 3
  # and it works again on the next good call
  assert room_now.adjust(frame(12.0), (lead(30.0, 10.0), no_lead()), targets)[0].position == pytest.approx(54.6)


# --- with IQ's stop planner ----------------------------------------------------------------------------------------

class Follow:
  """Our car behind one car ahead, IQ's two stop-planner classes in the loop, the plan followed with a short lag.

  The car ahead holds `v` and from 2 s brakes at `brake` for `brake_time` seconds (to a standstill if that is longer
  than it takes); then it keeps the speed it has.
  """
  def __init__(self, give, v=12.0, gap=28.0, brake=1.4, brake_time=3.0):
    self.room = LeadRoom() if give else None
    self.targets = LeadStopTargets(DT)
    self.planner = StopOffset(0.0, TIMES, delay=0.5, dt=DT)
    self.v, self.a, self.x = v, 0.0, 0.0
    self.lead_v, self.lead_x = v, gap
    self.brake, self.brake_time = brake, brake_time
    self.rows = []

  def run(self, seconds=30.0):
    a_cmd = 0.0
    for k in range(int(seconds / DT)):
      now = k * DT
      lead_a = -self.brake if 2.0 <= now < 2.0 + self.brake_time and self.lead_v > 0.0 else 0.0
      the_lead = lead(self.lead_x - self.x, self.lead_v, lead_a)
      fr = StopFrame(now, self.x, self.v, self.a, True, False, a_cmd, self.v)
      targets = self.targets.update(fr, (the_lead, no_lead()))
      stock = targets
      if self.room is not None:
        targets = self.room.adjust(fr, (the_lead, no_lead()), targets)
      plan = self.planner.update(fr, targets)
      a_cmd = plan.trajectory.acceleration if plan.trajectory is not None else min(0.0, 0.4 * (self.lead_v - self.v))
      self.rows.append((now, self.v, a_cmd, self.lead_x - self.x, self.lead_v, plan.trajectory is not None,
                        (targets[0].position - stock[0].position) if targets else 0.0))
      self.a += (a_cmd - self.a) * DT / 0.3
      self.v = max(0.0, self.v + self.a * DT)
      self.x += self.v * DT
      self.lead_v = max(0.0, self.lead_v + lead_a * DT)
      self.lead_x += self.lead_v * DT
    return self

  @property
  def hardest(self):
    return -min(r[2] for r in self.rows)

  @property
  def closest(self):
    return min(r[3] for r in self.rows)


def test_behind_a_car_that_brakes_for_longer_the_braking_is_not_harder():
  stock, with_room = Follow(False).run(), Follow(True).run()                       # 1.4 for 3 s, then it drives on
  assert with_room.hardest <= stock.hardest + 0.02
  assert stock.closest - with_room.closest < 1.5


def test_behind_a_car_that_slows_and_drives_on_the_braking_is_softer_and_some_gap_is_used():
  stock, with_room = Follow(False, brake=2.0, brake_time=1.5).run(), Follow(True, brake=2.0, brake_time=1.5).run()   # a dab on its brakes
  assert any(r[5] for r in stock.rows) and any(r[5] for r in with_room.rows)       # the stop planner asked in both
  assert with_room.hardest < stock.hardest - 0.05
  assert 0.0 < stock.closest - with_room.closest < GIVE
  assert with_room.closest > 8.0
  assert max(r[6] for r in with_room.rows) == pytest.approx(GIVE)


def test_behind_a_car_that_stops_we_come_to_rest_where_the_stop_planner_alone_would():
  stock, with_room = Follow(False, brake=1.5, brake_time=60.0).run(40.0), Follow(True, brake=1.5, brake_time=60.0).run(40.0)
  assert stock.rows[-1][1] == 0.0 and with_room.rows[-1][1] == 0.0                 # both at rest
  assert stock.rows[-1][3] == pytest.approx(3.0, abs=0.3)                          # IQ's 3 m behind the stopped car
  assert with_room.rows[-1][3] == pytest.approx(stock.rows[-1][3], abs=0.15)
  assert with_room.rows[-1][6] == 0.0                                              # nothing added once that car stands
  assert with_room.hardest < stock.hardest + 0.25                                  # and not meaningfully harder on the way


def test_when_we_are_close_nothing_changes_at_all():
  stock, with_room = Follow(False, gap=10.0).run(), Follow(True, gap=10.0).run()   # 0.83 s behind
  assert [r[:6] for r in stock.rows] == [r[:6] for r in with_room.rows]
  assert max(r[6] for r in with_room.rows) == 0.0


def test_a_car_ahead_that_does_not_brake_is_never_a_stop_target_so_nothing_is_moved():
  with_room = Follow(True, brake=0.0).run(10.0)
  assert not any(r[5] for r in with_room.rows)
  assert with_room.room.last == 0.0 or all(not r[5] for r in with_room.rows)


def test_the_file_reads_nothing_but_its_inputs():
  # no settings, no messaging, no logging: the module's own names are these and nothing imported beyond the two below
  import inspect
  src = inspect.getsource(lr)
  imports = [line.strip() for line in src.splitlines() if line.startswith(('import ', 'from '))]
  assert imports == ['from dataclasses import replace', 'import math']
  assert math.isfinite(GIVE)
