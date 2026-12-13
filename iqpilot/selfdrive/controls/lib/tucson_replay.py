"""Cumulative Tucson braking profiles for offline planner comparisons."""
from enum import Enum

from iqpilot.selfdrive.controls.lib.early_brake import EarlyBrake
from iqpilot.selfdrive.controls.lib.lead_left import LeadLeft
from iqpilot.selfdrive.controls.lib.lead_room import LeadRoom


class TucsonProfile(Enum):
  BASE = 'base'
  TUNE2 = 'lights-room'
  TUNE3 = 'distant'
  TUNE4 = 'left'
  TUNE5 = 'hold'


class TucsonReplay:
  @classmethod
  def for_profile(cls, cp, dt, profile):
    if not isinstance(profile, TucsonProfile):
      raise ValueError("Expected a TucsonProfile")
    if profile is TucsonProfile.BASE:
      return None
    from iqdbc.car.hyundai.tucson_longitudinal import supports_tucson_tune
    return cls(dt, profile) if supports_tucson_tune(cp) else None

  def __init__(self, dt, profile):
    self.early_brake = EarlyBrake(dt, distant=profile is not TucsonProfile.TUNE2, hold=profile is TucsonProfile.TUNE5)
    self.lead_room = LeadRoom()
    self.lead_left = LeadLeft() if profile in (TucsonProfile.TUNE4, TucsonProfile.TUNE5) else None
    self.ready = False

  def reset(self):
    self.ready = False
    for component in (self.early_brake, self.lead_room, self.lead_left):
      if component is not None:
        component.reset()

  def prepare(self, sm, elapsed):
    # Plain synthetic frames advance by the planner timestep. Timestamped replays must also agree across streams.
    # Repeated nanosecond stamps can differ from an accumulated synthetic clock by rounding error.
    self.ready = 1e-9 < elapsed <= 0.2 and not sm['carState'].brakePressed
    if self.ready and hasattr(sm, 'logMonoTime'):
      streams = ('carState', 'modelV2', 'radarState')
      times = [sm.logMonoTime[s] for s in streams]
      self.ready = min(times) > 0 and max(times) - min(times) <= 200_000_000 and all(sm.valid[s] and sm.alive[s] for s in streams)
    if not self.ready:
      self.reset()

  def adjust_targets(self, frame, sm, targets, active):
    if not self.ready or not active:
      self.reset()
      return targets
    rs, cs = sm['radarState'], sm['carState']
    leads = (rs.leadOne, rs.leadTwo)
    if self.lead_room is not None:
      targets = self.lead_room.adjust(frame, leads, targets)
    if self.lead_left is not None:
      targets = self.lead_left.watch(frame, leads, sm['modelV2'].position, cs.steeringAngleDeg,
                                     bool(cs.leftBlinker or cs.rightBlinker), targets)
    return targets

  def adjust_model(self, sm, request, active):
    if self.early_brake is None or not self.ready:
      return request
    rs, cs, model = sm['radarState'], sm['carState'], sm['modelV2']
    return self.early_brake.update(request, cs.vEgo, model.position.x, model.velocity.x, active=active and not cs.standstill,
                                   lead=self.early_brake.near(cs.vEgo, (rs.leadOne, rs.leadTwo)))
