"""Host-only stand-ins for one test or synthetic replay process.

Enter offline() before importing the planner. No live messages or active model
bundle are available. The flat, no-lead MPC cannot validate following behavior.
"""

import os
import sys
import time
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace

import numpy as np


def _noop(*args, **kwargs):
  pass


class _NoLog(ModuleType):
  def __getattr__(self, name):
    if name.startswith("__"):
      raise AttributeError(name)
    return _noop


class _SubMaster:
  def __init__(self, *args, **kwargs):
    self.alive = {}
    self.valid = {}
    self.updated = {}

  update = _noop

  def __getitem__(self, key):
    return SimpleNamespace()


class _PubMaster:
  __init__ = _noop
  send = _noop


def new_message(service=None, size=None, **kwargs):
  from iqpilot.cereal import log

  msg = log.Event.new_message(**kwargs)
  msg.logMonoTime = int(time.monotonic() * 1e9)
  msg.valid = True
  if service is not None:
    if size is None:
      msg.init(service)
    else:
      msg.init(service, size)
  return msg


N = 12


class _FlatMpc:
  def __init__(self, dt=0.05):
    from iqpilot.cereal import log

    self.dt = dt
    self.v_solution = np.zeros(N + 1)
    self.a_solution = np.zeros(N + 1)
    self.j_solution = np.zeros(N)
    self.x_sol = np.zeros((N + 1, 3))
    self.lead_xv_0 = np.zeros((N + 1, 2))
    self.lead_xv_1 = np.zeros((N + 1, 2))
    self.crash_cnt = 0
    self.status = False
    self.source = log.LongitudinalPlan.LongitudinalPlanSource.lead0
    self.solve_time = 0.0
    self.new_lead_mpc = False

  set_weights = _noop
  update = _noop

  def set_cur_state(self, v, a):
    self.v_solution = np.full(N + 1, float(v))
    self.a_solution = np.zeros(N + 1)


def _check_sources():
  if Path("/TICI").exists() or Path("/AGNOS").exists():
    raise RuntimeError("Offline checks require a development host")
  cwd = Path.cwd()
  if cwd.parts[-3:] != ("artifacts", "package_sources", "iqdbc"):
    raise RuntimeError("Run from the target tree's artifacts/package_sources/iqdbc directory")
  for name, root in (("iqpilot", cwd.parents[2]), ("iqdbc", cwd)):
    spec = find_spec(name)
    if not spec or not spec.origin or Path(spec.origin).resolve() != root / name / "__init__.py":
      raise RuntimeError(f"Set PYTHONPATH={cwd.parents[2]}:{cwd} to load {name} from the target tree")


def _modules():
  from iqpilot.cereal import log

  logging = ModuleType("iqpilot.common.swaglog")
  logging.cloudlog = _NoLog("cloudlog")
  slc_log = ModuleType("iqpilot.common.k3_slc_log")
  slc_log.k3_slc_log = _noop
  messaging = ModuleType("iqpilot.cereal.messaging")
  messaging.SubMaster = _SubMaster
  messaging.PubMaster = _PubMaster
  messaging.new_message = new_message
  messaging.log_from_bytes = lambda dat, struct=log.Event: struct.from_bytes(dat)

  mpc = ModuleType("iqpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc")
  mpc.LongitudinalMpc = _FlatMpc
  mpc.LongitudinalPlanSource = log.LongitudinalPlan.LongitudinalPlanSource
  mpc.T_IDXS = np.array([10.0 * (i / N) ** 2 for i in range(N + 1)])
  mpc.STOP_DISTANCE = 3.0
  mpc.COMFORT_BRAKE = 2.5
  mpc.get_T_FOLLOW = lambda personality=None: 1.45
  mpc.get_safe_obstacle_distance = lambda v_ego, t_follow: v_ego ** 2 / 5.0 + t_follow * v_ego + 3.0
  mpc.get_stopped_equivalence_factor = lambda v_lead: v_lead ** 2 / 5.0
  mpc.LEAD_PULLAWAY_VREL = 0.5
  mpc.LEAD_PULLAWAY_ABRAKE = -0.5

  helpers = ModuleType("iqpilot.selfdrive.iqmodeld.models.helpers")
  helpers.get_active_bundle = _noop
  return logging, slc_log, messaging, mpc, helpers, _NoLog("iqpilot.system.sentry")


@contextmanager
def offline():
  """Use a disposable parameter store and process-local stand-ins."""
  _check_sources()
  with TemporaryDirectory(prefix="iq-offline-") as tmp:
    env = {"HOME": tmp, "PARAMS_ROOT": f"{tmp}/params", "OPENPILOT_PREFIX": "d", "LOG_ROOT": f"{tmp}/logs", "COMMA_CACHE": f"{tmp}/cache"}
    original = {key: os.environ.get(key) for key in env}
    os.environ.update(env)
    try:
      import iqpilot.cereal

      modules = {mod.__name__: mod for mod in _modules()}
      if modules.keys() & sys.modules.keys():
        raise RuntimeError("Enter offline() in a fresh process before importing IQ modules")
      sys.modules.update(modules)
      iqpilot.cereal.messaging = modules["iqpilot.cereal.messaging"]
      try:
        from iqpilot.common.params import Params

        # The host Python backend ignores return_default. Match params_keys.h
        # for the one default SLC reads with int() before tests set a value.
        params = Params()
        if params.get("IQSpeedAssistMode", return_default=True) is None:
          params.put("IQSpeedAssistMode", 1)
        yield
      finally:
        del iqpilot.cereal.messaging
        for name in modules:
          sys.modules.pop(name, None)
    finally:
      for key, value in original.items():
        if value is None:
          os.environ.pop(key, None)
        else:
          os.environ[key] = value
