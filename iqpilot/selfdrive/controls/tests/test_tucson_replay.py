"""Verify profile isolation and history invalidation across the planner boundary."""
from types import SimpleNamespace

import pytest

from iqdbc.car.hyundai.interface import CarInterface
from iqdbc.car.hyundai.values import CAR, HyundaiFlags
from iqpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from iqpilot.selfdrive.controls.lib.tucson_replay import TucsonProfile
from iqpilot.selfdrive.controls.tests.test_tucson_lead_left import DT, V, drive, scene


def planner(flags=8206, longitudinal=True, **kwargs):
  cp = CarInterface.get_non_essential_params(CAR.HYUNDAI_TUCSON_4TH_GEN)
  cp.openpilotLongitudinalControl = longitudinal
  cp.flags = flags
  cp_iq = CarInterface.get_non_essential_params_iq(cp, CAR.HYUNDAI_TUCSON_4TH_GEN)
  return LongitudinalPlanner(cp, cp_iq, init_v=V, **kwargs)


def test_replay_is_explicit_and_layout_specific():
  assert planner().tucson_replay is None
  assert planner(tucson_profile=TucsonProfile.BASE).tucson_replay is None
  assert planner(flags=8206 | int(HyundaiFlags.HYBRID), tucson_profile=TucsonProfile.TUNE5).tucson_replay is None
  assert planner(longitudinal=False, tucson_profile=TucsonProfile.TUNE5).tucson_replay is None
  with pytest.raises(ValueError):
    planner(tucson_profile="hold")


@pytest.mark.parametrize(('profile', 'distant', 'left', 'hold'), [
  (TucsonProfile.TUNE2, False, False, False),
  (TucsonProfile.TUNE3, True, False, False),
  (TucsonProfile.TUNE4, True, True, False),
  (TucsonProfile.TUNE5, True, True, True),
])
def test_cumulative_profiles(profile, distant, left, hold):
  replay = planner(tucson_profile=profile).tucson_replay
  assert replay.lead_room is not None
  assert replay.early_brake.near(V, [SimpleNamespace(status=True, dRel=V * 4)]) is not distant
  assert replay.early_brake.hold is hold
  assert (replay.lead_left is not None) is left


class TimedFrame(dict):
  def __init__(self, now):
    super().__init__(scene(V, 0.0))
    self.valid = dict.fromkeys(self, True)
    self.alive = dict.fromkeys(self, True)
    self.logMonoTime = dict.fromkeys(self, int(now * 1e9))


@pytest.mark.parametrize('issue', ['brake', 'invalid', 'dead', 'skew', 'gap', 'backwards', 'repeat', 'disabled', 'override'])
def test_interrupted_history_cannot_release_a_stop(issue):
  p = planner(tucson_profile=TucsonProfile.TUNE5)
  drive(p, total=3.0)
  r = p.tucson_replay
  assert r.lead_left.slots[0]['leaving']
  r.early_brake.floor = -1.
  sm = TimedFrame(3.0)
  if issue == 'brake':
    sm['carState'].brakePressed = True
  elif issue == 'invalid':
    sm.valid['modelV2'] = False
  elif issue == 'dead':
    sm.alive['radarState'] = False
  elif issue == 'skew':
    sm.logMonoTime['carState'] -= 250_000_000
  elif issue in ('gap', 'backwards', 'repeat'):
    sm = TimedFrame({'gap': 3.5, 'backwards': 2.5, 'repeat': 3.0 - DT}[issue])
  elif issue == 'disabled':
    sm['carControl'].longActive = False
  elif issue == 'override':
    sm['iqCarState'].accelPressed = True
  p.update(sm)
  assert not r.ready and not r.lead_left.slots and not r.lead_room.age and r.early_brake.floor == 0.
  for i in range(1, 14):
    p.update(TimedFrame(3.0 + i * DT))
  assert r.ready and r.lead_left.fired == 0
