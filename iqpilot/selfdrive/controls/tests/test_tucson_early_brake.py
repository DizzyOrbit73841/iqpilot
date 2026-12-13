"""The Tucson's early, even braking inside the real planner: a slow-down the driving model's plan shows is started early."""
import numpy as np
import pytest

from iqdbc.car.honda.interface import CarInterface as HondaInterface
from iqdbc.car.honda.values import CAR as HONDA
from iqdbc.car.hyundai.interface import CarInterface as HyundaiInterface
from iqdbc.car.hyundai.values import CAR as HYUNDAI
from iqpilot.cereal import car, log
import iqpilot.cereal.messaging as messaging
from iqpilot.common.constants import CV
from iqpilot.selfdrive.controls.lib.early_brake import CAP, EarlyBrake
from iqpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from iqpilot.selfdrive.controls.lib.tucson_replay import TucsonProfile
from iqpilot.selfdrive.iqmodeld.config import ModelConstants

DT = 0.05
TIMES = np.array(ModelConstants.T_IDXS)
LongState = car.CarControl.Actuators.LongControlState


def tucson(init_v=0.0, with_it=True):
  cp = HyundaiInterface.get_non_essential_params(HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  cp.openpilotLongitudinalControl = True
  cp.flags = 8206
  cp_iq = HyundaiInterface.get_non_essential_params_iq(cp, HYUNDAI.HYUNDAI_TUCSON_4TH_GEN)
  planner = LongitudinalPlanner(cp, cp_iq, tucson_profile=TucsonProfile.TUNE5, init_v=init_v)
  if not with_it:
    planner.tucson_replay.early_brake = None
  return planner


def civic(init_v=0.0):
  cp = HondaInterface.get_non_essential_params(HONDA.HONDA_CIVIC)
  cp.openpilotLongitudinalControl = True
  return LongitudinalPlanner(cp, HondaInterface.get_non_essential_params_iq(cp, HONDA.HONDA_CIVIC), init_v=init_v)


def stop_plan(v, room):
  a = v * v / (2.0 * room)
  t = np.minimum(TIMES, v / a)
  return (v * t - 0.5 * a * t * t), np.maximum(v - a * TIMES, 0.0)


def flat_plan(v):
  return v * TIMES, np.full(len(TIMES), float(v))


def scene(v_ego, a_ego, plan, model_accel, pilot=True, gas=False, lead=None, cruise_in_control=True):
  """One planner step: the model's plan is `plan` (distances, speeds) and it asks `model_accel` now."""
  radar = messaging.new_message('radarState')
  control = messaging.new_message('controlsState')
  ss = messaging.new_message('selfdriveState')
  cs = messaging.new_message('carState')
  cc = messaging.new_message('carControl')
  model = messaging.new_message('modelV2')
  position, velocity, acceleration = log.XYZTData.new_message(), log.XYZTData.new_message(), log.XYZTData.new_message()
  position.x = [float(x) for x in plan[0]]
  velocity.x = [float(v) for v in plan[1]]
  acceleration.x = [0.0] * len(TIMES)
  model.modelV2.position, model.modelV2.velocity, model.modelV2.acceleration = position, velocity, acceleration
  model.modelV2.action.desiredAcceleration = float(model_accel)
  model.modelV2.meta.disengagePredictions.gasPressProbs = [1.0] * 6
  if lead is not None:
    radar.radarState.leadOne.status = True
    radar.radarState.leadOne.radarTrackId = 7
    radar.radarState.leadOne.dRel = float(lead)
    radar.radarState.leadOne.vLead = radar.radarState.leadOne.vLeadK = float(v_ego)
    radar.radarState.leadOne.modelProb = 1.0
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


def steady(planner, n, v=13.0, room=90.0, model_accel=-0.1, **kw):
  """n planner steps at a held speed with the model's plan stopping `room` metres on (None: a flat plan)."""
  out = []
  for _ in range(n):
    planner.update(scene(v, 0.0, flat_plan(v) if room is None else stop_plan(v, room), model_accel, **kw))
    out.append(float(planner.output_a_target))
  return out


def test_only_the_tucson_has_it():
  assert isinstance(tucson().tucson_replay.early_brake, EarlyBrake)
  assert civic().tucson_replay is None


def test_a_stop_in_the_models_plan_is_braked_for_early_on_the_tucson():
  with_it, without = tucson(13.0), tucson(13.0, with_it=False)
  assert steady(with_it, 30, room=None) == steady(without, 30, room=None)     # cruising, nothing planned: the same plan
  a, b = steady(with_it, 60), steady(without, 60)                      # now the model's plan shows a stop 90 m on
  assert b[-1] == pytest.approx(-0.1, abs=0.02)                        # as it is today: only what the model asks, 0.1
  assert a[-1] == pytest.approx(-(13.0 ** 2) / 180.0, abs=0.03)        # the even rate to the stop, 0.94
  assert a[:9] == b[:9]                                                # nothing in the first 0.45 s
  assert min(np.diff(a)) >= -1.0 * DT - 1e-6                           # and it builds up no faster than 1 m/s^3
  assert with_it.tucson_replay.early_brake.errors == 0


def test_a_near_stop_is_asked_at_no_more_than_the_cap():
  with_it = tucson(15.0)
  out = steady(with_it, 80, v=15.0, room=40.0, model_accel=0.0)        # an even stop would take 2.8
  assert min(out) == pytest.approx(-CAP, abs=0.01)


@pytest.mark.parametrize('kw', (dict(room=None), dict(lead=30.0), dict(lead=38.0), dict(pilot=False), dict(gas=True), dict(cruise_in_control=False)))
def test_where_it_must_not_act_the_tucson_plans_exactly_as_without_it(kw):
  with_it, without = tucson(13.0), tucson(13.0, with_it=False)
  assert steady(with_it, 50, **kw) == steady(without, 50, **kw)
  assert with_it.tucson_replay.early_brake.floor == 0.0 and with_it.tucson_replay.early_brake.errors == 0


def test_a_car_far_ahead_no_longer_switches_it_off():
  """Tune-up 3: a car 4.6 s ahead doing our speed, a stop 90 m on in the model's plan. Before, any tracked car switched
  the early braking off; now only a car less than 3 s ahead does."""
  with_it, without = tucson(13.0), tucson(13.0, with_it=False)
  assert steady(with_it, 30, room=None, lead=60.0) == steady(without, 30, room=None, lead=60.0)   # following it, nothing planned: the same plan
  a, b = steady(with_it, 60, lead=60.0), steady(without, 60, lead=60.0)       # now the model's plan shows a stop 90 m on
  assert b[-1] > -0.3                                                  # without it: nothing much is asked for that car
  assert a[-1] == pytest.approx(-(13.0 ** 2) / 180.0, abs=0.03)        # with it: the even rate to the planned stop
  assert a[:9] == b[:9] and min(np.diff(a)) >= -1.0 * DT - 1e-6
  assert with_it.tucson_replay.early_brake.errors == 0


def test_the_planner_passes_both_tracked_cars():
  """The hook hands near() both radar slots: a far first car and a near second car keep the rule out."""
  with_it = tucson(13.0)
  seen = []
  real = with_it.tucson_replay.early_brake.near
  with_it.tucson_replay.early_brake.near = lambda v, leads: seen.append((v, len(leads), [bool(l.status) for l in leads])) or real(v, leads)
  steady(with_it, 5, lead=60.0)
  assert seen and all(n == 2 for _, n, _ in seen) and seen[-1][0] == pytest.approx(13.0) and seen[-1][2] == [True, False]


def test_a_harder_request_from_the_model_goes_through_unchanged():
  with_it, without = tucson(13.0), tucson(13.0, with_it=False)
  steady(with_it, 40)
  steady(without, 40)
  assert steady(with_it, 20, model_accel=-2.2)[-1] == pytest.approx(steady(without, 20, model_accel=-2.2)[-1], abs=1e-9)


def test_another_car_plans_as_before():
  planner = civic(13.0)
  out = steady(planner, 60)
  assert out[-1] == pytest.approx(-0.1, abs=0.02)


class Approach:
  """The real planner on the way to a stop line, with a model that shows the stop in its plan from 110 m out but asks
  for little until the braking needed has grown past 2.0, as the logged one does."""
  def __init__(self, planner, v=15.0, line=140.0):
    self.p, self.v, self.a, self.x, self.line = planner, v, 0.0, 0.0, line
    self.asked = []

  def run(self, until=15.0):
    for _ in range(int(40 / DT)):
      room = self.line - self.x
      if room <= until or self.v <= 0.5:
        break
      need = self.v ** 2 / (2.0 * room)
      a_model = -need if need > 2.0 else -0.15 * need
      plan = stop_plan(self.v, room) if room < 110.0 else flat_plan(self.v)
      self.p.update(scene(self.v, self.a, plan, a_model))
      a = float(self.p.output_a_target)
      self.asked.append(a)
      self.a += (a - self.a) * DT / 0.3
      self.v = max(0.0, self.v + self.a * DT)
      self.x += self.v * DT
    return self


def test_a_whole_approach_through_the_planner_is_evened_out():
  late, early = Approach(tucson(15.0, with_it=False)).run(), Approach(tucson(15.0)).run()
  assert -min(late.asked) > 1.9
  assert -min(early.asked) < 1.4
  assert early.v < late.v                                              # and it arrives at the last 15 m slower
  assert early.p.tucson_replay.early_brake.errors == 0
