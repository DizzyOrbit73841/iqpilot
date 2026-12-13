"""The Tucson's let-go rule inside the real planner: a car that was leaving our lane when it was lost is no longer stopped for, on the Tucson only."""
import numpy as np

from iqdbc.car.honda.interface import CarInterface as HondaInterface
from iqdbc.car.honda.values import CAR as HONDA
from iqdbc.car.hyundai.interface import CarInterface as HyundaiInterface
from iqdbc.car.hyundai.values import CAR as HYUNDAI
from iqpilot.cereal import car, log
import iqpilot.cereal.messaging as messaging
from iqpilot.common.constants import CV
from iqpilot.selfdrive.controls.lib.lead_left import LeadLeft
from iqpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from iqpilot.selfdrive.controls.lib.tucson_replay import TucsonProfile
from iqpilot.selfdrive.iqmodeld.config import ModelConstants

DT = 0.05
TIMES = np.array(ModelConstants.T_IDXS)
LongState = car.CarControl.Actuators.LongControlState
V = 15.0


def tucson(with_left=True):
  cp = HyundaiInterface.get_non_essential_params(HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  cp.openpilotLongitudinalControl = True
  cp.flags = 8206
  cp_iq = HyundaiInterface.get_non_essential_params_iq(cp, HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  planner = LongitudinalPlanner(cp, cp_iq, tucson_profile=TucsonProfile.TUNE5, init_v=V)
  if not with_left:
    planner.tucson_replay.lead_left = None
  return planner


def civic():
  cp = HondaInterface.get_non_essential_params(HONDA.HONDA_CIVIC)
  cp.openpilotLongitudinalControl = True
  return LongitudinalPlanner(cp, HondaInterface.get_non_essential_params_iq(cp, HONDA.HONDA_CIVIC), init_v=V)


def scene(v_ego, a_ego, lead=None, lead2=None, gas=False, cruise_in_control=True, pilot=True, wheel=1.0, blinker=False):
  """One planner step behind a car: lead = (gap m, its speed m/s, its acceleration m/s^2, its place m to the right of our path) or None."""
  radar = messaging.new_message('radarState')
  control = messaging.new_message('controlsState')
  ss = messaging.new_message('selfdriveState')
  cs = messaging.new_message('carState')
  cc = messaging.new_message('carControl')
  model = messaging.new_message('modelV2')

  position, velocity, acceleration = log.XYZTData.new_message(), log.XYZTData.new_message(), log.XYZTData.new_message()
  position.x = [float(x) for x in v_ego * TIMES]
  position.y = [0.0] * len(TIMES)
  velocity.x = [float(v_ego)] * len(TIMES)
  acceleration.x = [0.0] * len(TIMES)
  model.modelV2.position, model.modelV2.velocity, model.modelV2.acceleration = position, velocity, acceleration
  model.modelV2.action.desiredAcceleration = 0.0
  model.modelV2.meta.disengagePredictions.gasPressProbs = [1.0] * 6

  for reader, spec, track in ((radar.radarState.leadOne, lead, 7), (radar.radarState.leadTwo, lead2, 9)):
    if spec is not None:
      gap, v_lead, a_lead, side = spec
      reader.yRel = float(-side)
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
  cs.carState.steeringAngleDeg = float(wheel)
  cs.carState.leftBlinker = bool(blinker)
  cs.carState.standstill = v_ego < 0.02
  cc.carControl.longActive = cruise_in_control
  cc.carControl.orientationNED = [0.0, 0.0, 0.0]
  return {'radarState': radar.radarState, 'controlsState': control.controlsState, 'selfdriveState': ss.selfdriveState, 'carState': cs.carState,
          'carControl': cc.carControl, 'vehicleParameters': messaging.new_message('vehicleParameters').vehicleParameters, 'modelV2': model.modelV2,
          'iqCarState': messaging.new_message('iqCarState').iqCarState, 'iqNavState': messaging.new_message('iqNavState').iqNavState,
          'iqLiveData': messaging.new_message('iqLiveData').iqLiveData, 'iqLiveLocation': messaging.new_message('iqLiveLocation').iqLiveLocation,
          'iqConstructionZone': messaging.new_message('iqConstructionZone').iqConstructionZone,
          'gpsLocation': messaging.new_message('gpsLocation').gpsLocation, 'gpsLocationExternal': messaging.new_message('gpsLocation').gpsLocation}


def drive(planner, slide=0.9, seen=3.0, total=6.0, lead_speed=12.0, **kw):
  """We hold 15 m/s. A car 32 m ahead brakes at 1.5 from the start; from 1.5 s it slides sideways to `slide` m off our
  path by `seen` s, when it is lost for good. Returns per step (time, stop planned for a car, what the planner asks)."""
  rows, gap, v_lead = [], 32.0, lead_speed
  for k in range(int(total / DT)):
    now = k * DT
    lead = None
    if now < seen:
      side = slide * min(1.0, max(0.0, (now - 1.5) / (seen - 1.5 - DT)))
      lead = (gap, v_lead, -1.5, side)
    planner.update(scene(V, 0.0, lead=lead, **kw))
    plan = planner.stop_plan
    rows.append((now, plan.trajectory is not None, float(planner.output_a_target), plan.state))
    v_lead = max(0.0, v_lead - 1.5 * DT)
    gap += (v_lead - V) * DT
  return rows


def test_only_the_tucson_has_it():
  assert isinstance(tucson().tucson_replay.lead_left, LeadLeft)
  assert civic().tucson_replay is None


def test_a_car_that_slid_off_our_path_and_was_lost_is_no_longer_stopped_for():
  with_left, without = tucson(), tucson(with_left=False)
  a, b = drive(with_left), drive(without)
  k_lost = int(3.0 / DT)
  assert a[:k_lost] == b[:k_lost]                              # while the car is tracked the planner is the same to the last digit
  assert b[k_lost - 1][1] and a[k_lost - 1][1]                  # both were stopping for it when it was lost
  assert all(r[1] for r in b[k_lost:]) and b[-1][3] == 'degraded' and min(r[2] for r in b[k_lost:]) < -1.0   # as before: it brakes on
  k_free = next(k for k in range(k_lost, len(a)) if not a[k][1])
  assert 7 <= k_free - k_lost <= 9                              # let go 0.40 s after the loss (the first cycle past the grace time)
  assert not any(r[1] for r in a[k_free:])
  assert a[-1][2] > b[-1][2] + 0.5 and a[-1][2] > -0.3          # and the hard braking is gone
  assert with_left.tucson_replay.lead_left.fired == 1 and with_left.tucson_replay.lead_left.errors == 0


def test_a_car_lost_dead_ahead_is_stopped_for_exactly_as_before():
  with_left, without = tucson(), tucson(with_left=False)
  assert drive(with_left, slide=0.0) == drive(without, slide=0.0)
  assert with_left.tucson_replay.lead_left.fired == 0 and with_left.tucson_replay.lead_left.errors == 0
  assert with_left.stop_plan.trajectory is not None


def test_our_own_blinker_or_a_turned_wheel_changes_nothing():
  for kw in (dict(blinker=True), dict(wheel=30.0)):
    with_left, without = tucson(), tucson(with_left=False)
    assert drive(with_left, **kw) == drive(without, **kw)
    assert with_left.tucson_replay.lead_left.fired == 0 and with_left.tucson_replay.lead_left.errors == 0


def test_the_accelerator_empties_its_memory():
  planner = tucson()
  drive(planner, total=2.5)
  assert planner.tucson_replay.lead_left.slots
  planner.update(scene(V, 0.0, lead=(20.0, 10.0, -1.5, 0.5), gas=True))
  assert planner.tucson_replay.lead_left.slots == {} and planner.tucson_replay.lead_left.errors == 0


def test_it_is_handed_the_path_the_wheel_and_the_blinkers():
  planner = tucson()
  seen = []

  class Spy(LeadLeft):
    def watch(self, frame, leads, position, wheel_deg, blinker, targets):
      seen.append((len(position.x), len(position.y), float(leads[0].yRel), wheel_deg, blinker, len(targets)))
      return super().watch(frame, leads, position, wheel_deg, blinker, targets)
  planner.tucson_replay.lead_left = Spy()
  planner.update(scene(V, 0.0, lead=(30.0, 10.0, -1.5, 0.75), wheel=-12.5, blinker=True))
  planner.update(scene(V, 0.0, lead=(30.0, 10.0, -1.5, 0.7), wheel=3.0))
  assert seen[0][:5] == (33, 33, -0.75, -12.5, True) and seen[1][3:5] == (3.0, False)
