"""Synthetic planner scenarios. Use trace.py to set up the host substitutes first."""
import random

import numpy as np

from iqdbc.car.hyundai.interface import CarInterface
from iqdbc.car.hyundai.values import CAR
from iqpilot.cereal import car, log
import iqpilot.cereal.messaging as messaging
from iqpilot.common.constants import CV
from iqpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from iqpilot.selfdrive.iqmodeld.config import ModelConstants

DT = 0.05
TIMES = np.array(ModelConstants.T_IDXS)
LongState = car.CarControl.Actuators.LongControlState


def tucson(init_v, profile):
  cp = CarInterface.get_non_essential_params(CAR.HYUNDAI_TUCSON_4TH_GEN)
  cp.flags = 8206
  cp.openpilotLongitudinalControl = True
  cp_iq = CarInterface.get_non_essential_params_iq(cp, CAR.HYUNDAI_TUCSON_4TH_GEN)
  planner = LongitudinalPlanner(cp, cp_iq, init_v=init_v, tucson_profile=profile)
  planner.iq_dynamic._read_bool = lambda key, default: True if key == "IQForceStops" else default
  return planner


def scene(v_ego, a_ego, *, set_speed, model_accel, room=None, in_control=True, steer_deg=0.0, nav=None, force_decel=False, gas=False, lead=None):
  radar, control, ss = messaging.new_message('radarState'), messaging.new_message('controlsState'), messaging.new_message('selfdriveState')
  cs, cc, model, nav_state = (messaging.new_message('carState'), messaging.new_message('carControl'), messaging.new_message('modelV2'),
                              messaging.new_message('iqNavState'))
  if room is None:
    v_plan, x_plan = np.full(len(TIMES), float(v_ego)), v_ego * TIMES
  else:
    decel = v_ego ** 2 / (2.0 * max(room, 0.1))
    t = np.minimum(TIMES, v_ego / decel if decel > 0.0 else 0.0)
    v_plan, x_plan = np.maximum(v_ego - decel * t, 0.0), v_ego * t - 0.5 * decel * t ** 2
  position, velocity, acceleration = log.XYZTData.new_message(), log.XYZTData.new_message(), log.XYZTData.new_message()
  position.x, velocity.x, acceleration.x = [float(x) for x in x_plan], [float(v) for v in v_plan], [0.0] * len(TIMES)
  model.modelV2.position, model.modelV2.velocity, model.modelV2.acceleration = position, velocity, acceleration
  model.modelV2.action.desiredAcceleration = float(model_accel)
  model.modelV2.meta.disengagePredictions.gasPressProbs = [1.0] * 6
  if lead is not None:
    radar.radarState.leadOne.status = True
    radar.radarState.leadOne.dRel = float(lead)
  control.controlsState.longControlState = LongState.pid if in_control else LongState.off
  control.controlsState.forceDecel = force_decel
  ss.selfdriveState.enabled = True
  ss.selfdriveState.experimentalMode = True
  cs.carState.vEgo, cs.carState.aEgo = float(v_ego), float(a_ego)
  cs.carState.vCruise = cs.carState.vCruiseCluster = float(set_speed * CV.MS_TO_KPH)
  cs.carState.steeringAngleDeg = float(steer_deg)
  cs.carState.gasPressed = gas
  cs.carState.standstill = v_ego < 0.02
  cc.carControl.longActive = in_control
  cc.carControl.orientationNED = [0.0, 0.0, 0.0]
  if nav is not None:
    nav_state.iqNavState.longitudinalEngaged = True
    nav_state.iqNavState.valid = True
    nav_state.iqNavState.speedTarget = float(nav[0])
    nav_state.iqNavState.longitudinalProvider = nav[1]
  return {'radarState': radar.radarState, 'controlsState': control.controlsState, 'selfdriveState': ss.selfdriveState, 'carState': cs.carState,
          'carControl': cc.carControl, 'vehicleParameters': messaging.new_message('vehicleParameters').vehicleParameters, 'modelV2': model.modelV2,
          'iqCarState': messaging.new_message('iqCarState').iqCarState, 'iqNavState': nav_state.iqNavState,
          'iqLiveData': messaging.new_message('iqLiveData').iqLiveData, 'iqLiveLocation': messaging.new_message('iqLiveLocation').iqLiveLocation,
          'iqConstructionZone': messaging.new_message('iqConstructionZone').iqConstructionZone,
          'gpsLocation': messaging.new_message('gpsLocation').gpsLocation, 'gpsLocationExternal': messaging.new_message('gpsLocation').gpsLocation}


def drive(seed, profile):
  rng = random.Random(seed)
  kind = seed % 3                                   # 0 cruising with take-overs and bends, 1 a stop at a line, 2 a camera bend target
  v = rng.uniform(0.0, 4.0) if kind == 1 and rng.random() < 0.2 else rng.uniform(4.0, 30.0)
  p = tucson(v, profile)
  a = x = 0.0
  set_speed = rng.uniform(8.0, 32.0)
  line = rng.uniform(25.0, 120.0)
  pause = rng.uniform(0.3, 1.2)                     # the drivetrain's pause before it picks the drive up
  asked_for = 0.0
  off_until = steer = 0.0
  nav = None
  rows = []
  for k in range(rng.randint(250, 700)):
    t = k * DT
    if rng.random() < 0.006:
      set_speed = max(3.0, set_speed + rng.uniform(-8.0, 8.0))
    if rng.random() < 0.006:
      off_until = t + rng.uniform(0.2, 3.0)         # the driver's foot or a brake press: cruise not in control for a while
    if rng.random() < 0.02:
      steer = rng.choice([0.0, 0.0, rng.uniform(-200.0, 200.0), rng.uniform(-30.0, 30.0)])
    if kind == 2 and rng.random() < 0.01:
      nav = None if nav is not None and rng.random() < 0.5 else (rng.uniform(5.0, 20.0), rng.choice(["vision", "vision", "route", "mapbox"]))
    in_control = t >= off_until
    room = None
    model_accel = rng.choice([2.0, 2.0, 1.0, 0.3, -0.5])
    if kind == 1:
      room = max(line - x, 1.0 if v < 2.5 else 0.5)
      model_accel = -0.2 if v < 2.5 else -min(v * v / (2.0 * room), 2.5)
      if rng.random() < 0.002:
        line += rng.uniform(20.0, 60.0)             # the light changes: the model's point jumps ahead
    gas = rng.random() < 0.003
    lead = rng.uniform(2.0, 40.0) if rng.random() < 0.004 else None
    p.update(scene(v, a, set_speed=set_speed, model_accel=model_accel, room=room, in_control=in_control, steer_deg=steer, nav=nav,
                   force_decel=rng.random() < 0.002, gas=gas, lead=lead))
    out, stop = float(p.output_a_target), bool(p.output_should_stop)
    rows.append((seed, k, v, out, float(stop), float(p.v_desired_filter.x), float(in_control), float(kind)))
    # the car: answers a positive request only after the pause, brakes at once, brakes less than asked at walking pace
    asked_for = asked_for + DT if out > 0.15 and in_control else 0.0
    cmd = out if in_control else rng.uniform(-0.3, 1.5)
    if stop and v <= 3.0:
      cmd = min(cmd, -(0.25 + 0.55 * min(v, 1.0)))
    elif v < 1.0:
      cmd += 0.5
    follow = cmd if (cmd <= 0.0 or asked_for >= pause or not in_control) else min(cmd, -0.1)
    a += (follow - a) * DT / 0.2
    v = max(0.0, v + a * DT)
    x += v * DT
  return rows
