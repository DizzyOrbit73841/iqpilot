"""Compare the same seeded drives across Tucson profiles or revisions."""
import argparse
from contextlib import redirect_stdout
import io
from pathlib import Path

import numpy as np

from stubs import offline


def main():
  with offline():
    from iqpilot.selfdrive.controls.lib.tucson_replay import TucsonProfile
    from scenarios import drive

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=[p.name.lower() for p in TucsonProfile])
    parser.add_argument('--drives', type=int, default=240)
    parser.add_argument('--save', type=Path, help='new .npy file')
    parser.add_argument('--compare', type=Path, help='fail on changed outputs beyond 1e-9')
    args = parser.parse_args()
    if args.drives < 1:
      parser.error('use a positive number of drives')
    profile = TucsonProfile[args.profile.upper()]
    with redirect_stdout(io.StringIO()):
      rows = np.asarray([row for i in range(args.drives) for row in drive(i, profile)], dtype=float)
    if not np.isfinite(rows).all():
      raise ValueError('non-finite output')
    stops, braking = int(rows[:, 4].sum()), int((rows[:, 3] < -0.05).sum())
    print(f"{args.profile} | {args.drives} drives | {len(rows)} frames | {stops} stop frames | {braking} braking frames")
    if args.save:
      with args.save.open('xb') as output:
        np.save(output, rows, allow_pickle=False)
    if args.compare:
      expected = np.load(args.compare, allow_pickle=False)
      np.testing.assert_allclose(rows, expected, atol=1e-9, rtol=0, equal_nan=False)
      print('Reference trace matched.')


if __name__ == '__main__':
  main()
