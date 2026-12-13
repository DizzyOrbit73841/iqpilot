"""The Tucson's car length of room inside the real planner: the stop behind a slowing car aims further on, on the Tucson only."""
import numpy as np
import pytest

from iqdbc.car.honda.interface import CarInterface as HondaInterface
from iqdbc.car.honda.values import CAR as HONDA
from iqdbc.car.hyundai.interface import CarInterface as HyundaiInterface
from iqdbc.car.hyundai.values import CAR as HYUNDAI
from iqpilot.cereal import car, log
import iqpilot.cereal.messaging as messaging
from iqpilot.common.constants import CV
from iqpilot.selfdrive.controls.lib.lead_room import GIVE, LeadRoom, room
from iqpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from iqpilot.selfdrive.controls.lib.tucson_replay import TucsonProfile
from iqpilot.selfdrive.iqmodeld.config import ModelConstants

DT = 0.05
TIMES = np.array(ModelConstants.T_IDXS)
LongState = car.CarControl.Actuators.LongControlState


def tucson(init_v=0.0, with_room=True):
  cp = HyundaiInterface.get_non_essential_params(HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  cp.openpilotLongitudinalControl = True
  cp.flags = 8206
  cp_iq = HyundaiInterface.get_non_essential_params_iq(cp, HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  planner = LongitudinalPlanner(cp, cp_iq, tucson_profile=TucsonProfile.TUNE5, init_v=init_v)
  if not with_room:
    planner.tucson_replay.lead_room = None
  return planner


def civic(init_v=0.0):
  cp = HondaInterface.get_non_essential_params(HONDA.HONDA_CIVIC)
  cp.openpilotLongitudinalControl = True
  return LongitudinalPlanner(cp, HondaInterface.get_non_essential_params_iq(cp, HONDA.HONDA_CIVIC), init_v=init_v)


def scene(v_ego, a_ego, lead=None, lead2=None, gas=False, cruise_in_control=True, pilot=True):
  """One planner step behind a car: lead = (gap m, its speed m/s, its acceleration m/s^2) or None."""
  radar = messaging.new_message('radarState')
  control = messaging.new_message('controlsState')
  ss = messaging.new_message('selfdriveState')
  cs = messaging.new_message('carState')
  cc = messaging.new_message('carControl')
  model = messaging.new_message('modelV2')

  position, velocity, acceleration = log.XYZTData.new_message(), log.XYZTData.new_message(), log.XYZTData.new_message()
  position.x = [float(x) for x in v_ego * TIMES]
  velocity.x = [float(v_ego)] * len(TIMES)
  acceleration.x = [0.0] * len(TIMES)
  model.modelV2.position, model.modelV2.velocity, model.modelV2.acceleration = position, velocity, acceleration
  model.modelV2.action.desiredAcceleration = 0.0
  model.modelV2.meta.disengagePredictions.gasPressProbs = [1.0] * 6

  for reader, spec, track in ((radar.radarState.leadOne, lead, 7), (radar.radarState.leadTwo, lead2, 9)):
    if spec is not None:
      gap, v_lead, a_lead = spec
      reader.status = True
      reader.radarTrackId = track
      reader.dRel = float(gap)
      reader.vLead = reader.vLeadK = float(v_lead)
      reader.vRel = float(v_lead - v_ego)
      reader.aLeadK = float(a_lead)
      reader.aLeadTau = 1.5
      reader.modelProb = 1.0
  control.controlsState.longControlState = LongState.pid if cruise_in_control else LongState.off
  ss.selfdriveState.enabled = True
  ss.selfdriveState.experimentalMode = pilot
  cs.carState.vEgo = float(v_ego)
  cs.carState.aEgo = float(a_ego)
  cs.carState.vCruise = float(30.0 * CV.MS_TO_KPH)
  cs.carState.vCruiseCluster = float(30.0 * CV.MS_TO_KPH)
  cs.carState.gasPressed = gas
  cs.carState.standstill = v_ego < 0.02
  cc.carControl.longActive = cruise_in_control
  cc.carControl.orientationNED = [0.0, 0.0, 0.0]
  return {'radarState': radar.radarState, 'controlsState': control.controlsState, 'selfdriveState': ss.selfdriveState, 'carState': cs.carState,
          'carControl': cc.carControl, 'vehicleParameters': messaging.new_message('vehicleParameters').vehicleParameters, 'modelV2': model.modelV2,
          'iqCarState': messaging.new_message('iqCarState').iqCarState, 'iqNavState': messaging.new_message('iqNavState').iqNavState,
          'iqLiveData': messaging.new_message('iqLiveData').iqLiveData, 'iqLiveLocation': messaging.new_message('iqLiveLocation').iqLiveLocation,
          'iqConstructionZone': messaging.new_message('iqConstructionZone').iqConstructionZone,
          'gpsLocation': messaging.new_message('gpsLocation').gpsLocation, 'gpsLocationExternal': messaging.new_message('gpsLocation').gpsLocation}


class Behind:
  """Our car behind one car ahead with the real planner in the loop; the plan is followed with a short lag.

  The car ahead holds its speed and from 2 s brakes at `brake` for `brake_time` seconds, then keeps the speed it has.
  """
  def __init__(self, planner, v=12.0, gap=28.0, brake=1.4, brake_time=3.0):
    self.p, self.v, self.a, self.x = planner, v, 0.0, 0.0
    self.lead_v, self.lead_x, self.brake, self.brake_time = v, gap, brake, brake_time
    self.rows = []

  def drive(self, seconds=20.0, **kw):
    for k in range(int(seconds / DT)):
      now = k * DT
      lead_a = -self.brake if 2.0 <= now < 2.0 + self.brake_time and self.lead_v > 0.0 else 0.0
      self.p.update(scene(self.v, self.a, lead=(self.lead_x - self.x, self.lead_v, lead_a), **kw))
      plan = self.p.stop_plan
      self.rows.append((now, self.v, float(self.p.output_a_target), self.lead_x - self.x, self.lead_v, plan.trajectory is not None,
                        plan.target.position if plan.target is not None else np.nan, bool(self.p.output_should_stop)))
      self.a += (float(self.p.output_a_target) - self.a) * DT / 0.3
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


def test_only_the_tucson_has_it():
  assert isinstance(tucson().tucson_replay.lead_room, LeadRoom)
  assert civic().tucson_replay is None


def test_the_stop_target_the_planner_uses_is_moved_by_exactly_the_room():
  with_room, without = tucson(12.0), tucson(12.0, with_room=False)
  gap, v_lead = 30.0, 10.0
  for _ in range(8):                                   # braking long enough for the stop planner to take the car as stopping
    sm = scene(12.0, 0.0, lead=(gap, v_lead, -1.5))
    with_room.update(sm)
    without.update(scene(12.0, 0.0, lead=(gap, v_lead, -1.5)))
  assert without.stop_plan.target is not None and without.stop_plan.target.source == 'lead0'
  moved = with_room.stop_plan.target.position - without.stop_plan.target.position
  assert moved == pytest.approx(room(v_lead, gap, 12.0)) == pytest.approx(GIVE)
  assert with_room.tucson_replay.lead_room.last == pytest.approx(GIVE) and with_room.tucson_replay.lead_room.errors == 0


def test_the_second_car_ahead_is_treated_the_same():
  with_room, without = tucson(12.0), tucson(12.0, with_room=False)
  for _ in range(8):
    with_room.update(scene(12.0, 0.0, lead2=(40.0, 2.5, -1.0)))
    without.update(scene(12.0, 0.0, lead2=(40.0, 2.5, -1.0)))
  assert without.stop_plan.target is not None and without.stop_plan.target.source == 'lead1'
  assert with_room.stop_plan.target.position - without.stop_plan.target.position == pytest.approx(2.3)


def test_behind_a_car_that_brakes_for_longer_the_tucson_is_not_harder():
  stock, with_room = Behind(tucson(12.0, with_room=False)).drive(), Behind(tucson(12.0)).drive()          # 1.4 for 3 s
  assert with_room.hardest <= stock.hardest + 0.02
  assert with_room.p.tucson_replay.lead_room.errors == 0


def test_behind_a_car_that_slows_and_drives_on_the_tucson_brakes_softer():
  stock = Behind(tucson(12.0, with_room=False), brake=2.0, brake_time=1.5).drive()                         # a dab on its brakes
  with_room = Behind(tucson(12.0), brake=2.0, brake_time=1.5).drive()
  assert any(r[5] for r in stock.rows) and any(r[5] for r in with_room.rows)
  assert with_room.hardest < stock.hardest - 0.05
  assert 0.0 < stock.closest - with_room.closest < GIVE
  assert with_room.p.tucson_replay.lead_room.errors == 0


def test_behind_a_car_that_stops_the_tucson_comes_to_rest_at_the_same_distance():
  stock = Behind(tucson(12.0, with_room=False), brake=1.5, brake_time=60.0).drive(35.0)
  with_room = Behind(tucson(12.0), brake=1.5, brake_time=60.0).drive(35.0)
  assert stock.v < 0.3 and with_room.v < 0.3
  assert with_room.rows[-1][3] == pytest.approx(stock.rows[-1][3], abs=0.3)
  assert with_room.rows[-1][3] > 2.5
  assert with_room.hardest < stock.hardest + 0.25


def test_close_behind_the_tucsons_plan_is_the_same_with_and_without_it():
  stock, with_room = Behind(tucson(12.0, with_room=False), gap=10.0).drive(), Behind(tucson(12.0), gap=10.0).drive()
  assert [r[:6] for r in stock.rows] == [r[:6] for r in with_room.rows]


def test_with_no_car_ahead_nothing_is_different():
  with_room, without = tucson(12.0), tucson(12.0, with_room=False)
  for _ in range(40):
    with_room.update(scene(12.0, 0.0))
    without.update(scene(12.0, 0.0))
    assert float(with_room.output_a_target) == float(without.output_a_target)
  assert with_room.stop_plan.target is None and with_room.tucson_replay.lead_room.last == 0.0


def test_the_accelerator_and_cruise_off_leave_it_out_of_play():
  planner = tucson(12.0)
  for _ in range(8):
    planner.update(scene(12.0, 0.0, lead=(30.0, 10.0, -1.5), gas=True))
  assert planner.stop_plan.target is None
  for _ in range(8):
    planner.update(scene(12.0, 0.0, lead=(30.0, 10.0, -1.5), cruise_in_control=False))
  assert planner.stop_plan.target is None
  assert planner.tucson_replay.lead_room.errors == 0


def test_another_car_follows_the_same_code_as_before():
  # the Civic has no room object; its stop target is the stop planner's own
  planner = civic(12.0)
  for _ in range(8):
    planner.update(scene(12.0, 0.0, lead=(30.0, 10.0, -1.5)))
  target = planner.stop_plan.target
  assert target is not None
  # lead position + half its speed times the time to its stop - IQ's 3 m, with nothing added
  expected = planner.stop_position + 30.0 + 0.5 * 10.0 * (10.0 / 1.5) - 3.0
  assert target.position == pytest.approx(expected, abs=0.01)
