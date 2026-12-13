"""Check branch history, run the offline suites, or inspect an upstream source revision."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
DBC = ROOT / 'artifacts/package_sources/iqdbc'
CONTROLS = ROOT / 'iqpilot/selfdrive/controls'
BASE = 'e31a657998fbcc081facda5ffbb9c0a55703ced0'
MERGE = 'efe10262ede821ecb9182c937c16598e93911a28'
ARCHIVED_TREE = 'edf0104a1736ab5857b0f4998d3c9c2c851da47d'
REVIEWS = {
  11: '0ee18364c1f9ac210416f7fbfa74f78125d70dc2',
  12: '3cf6ca88e1dad9d0e7259e4ebde1f5d6199c8ba0',
  13: 'e2689cb3e7ee2849e4e3a26721d438434eff92b7',
  14: '591f3bb6ceb084ed6b9ffb41845cdd10c7f327d3',
  15: '8d2ae45b29bb4ccf24d7c2a4826444821fc9bd26',
  16: '3d9ea43ecc0904ddbdb0cac15f1c33f054c1fe58',
  17: '4bd0454b7efa8dacf401bd3ae013f527a68f0bfe',
  18: 'dcc7fe9d619e1a3d88011dd4b200c778973256ff',
}
LIB_TESTS = ('curve_feedforward', 'speed_comfort', 'stop_point', 'early_brake', 'lead_left', 'lead_room', 'lane_change_signal')
PYTEST = ['-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-o', 'addopts=']


def git(*args):
  return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()


def history():
  git('merge-base', '--is-ancestor', BASE, MERGE)
  for ref in REVIEWS.values():
    git('merge-base', '--is-ancestor', ref, MERGE)
  if git('rev-parse', MERGE + '^{tree}') != ARCHIVED_TREE:
    raise SystemExit('Unexpected review merge tree')
  git('merge-base', '--is-ancestor', MERGE, 'HEAD')
  git('diff', '--exit-code', BASE, '--', 'LICENSE', 'artifacts/package_sources/iqdbc/LICENSE')
  git('diff', '--exit-code', MERGE, '--', 'artifacts/package_sources/iqdbc/iqdbc/safety')
  git('diff', '--check', BASE)
  print(f"Verified IQ {BASE[:10]}, {len(REVIEWS)} reviews, merge tree, licenses and safety sources at {git('rev-parse', '--short', 'HEAD')}", flush=True)


def inspect_update(ref):
  revision = git('rev-parse', '--verify', '--end-of-options', ref + '^{commit}')
  if git('ls-tree', '--name-only', revision, '--', 'prebuilt') or not git('ls-tree', revision, '--', 'artifacts/package_sources/iqdbc'):
    raise SystemExit('Select an IQ source commit with vendored IQDBC. Prebuilt trees are unsuitable for this comparison.')

  def changed(target):
    return set(git('diff', '--no-renames', '--name-only', BASE, target).splitlines())

  upstream = changed(revision)
  touched = {path for path in changed('HEAD') if path.startswith(('artifacts/', 'iqpilot/'))}
  overlap = sorted(upstream & touched)
  print(f"{revision} | {len(upstream)} upstream changes | {len(overlap)} overlapping paths")
  for path in overlap:
    print(path)
  print('Review dependencies and tests even if there is no overlap. No merge performed.')


def checks(suite):
  if Path('/TICI').exists() or Path('/AGNOS').exists():
    raise SystemExit('Run on a development host.')
  with TemporaryDirectory(prefix='tucson-check-') as tmp:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, [ROOT, DBC])), PYTHONDONTWRITEBYTECODE='1',
               PARAMS_ROOT=f'{tmp}/params', HYPOTHESIS_STORAGE_DIRECTORY=f'{tmp}/hypothesis', PYTEST_ADDOPTS='')

    def run(*args, cwd=DBC):
      print('+', *args, flush=True)
      subprocess.run([sys.executable, *args], cwd=cwd, env=env, check=True)

    tests = [CONTROLS / f'lib/tests/test_{name}.py' for name in LIB_TESTS]
    run(*PYTEST, ROOT / 'tucson/test_compare_controls.py', *tests, cwd=ROOT)
    if suite == 'unit':
      return
    run('iqdbc/dbc/generator/generator.py')
    run('-m', 'SCons', '-j4', 'iqdbc/safety/tests/libsafety/libsafety.so')
    run(*PYTEST, 'iqdbc/car/hyundai/tests')
    run(*PYTEST, 'iqdbc/safety/tests', '--ignore=iqdbc/safety/tests/misra')
    paths = [*tests, CONTROLS / 'lib/tests/test_lane_change_signal_car.py', *sorted((CONTROLS / 'tests').glob('test_tucson_*.py'))]
    if suite == 'host':
      run(ROOT / 'tucson/offline/run_tests.py', *paths)
    else:
      run(*PYTEST, *paths)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  option = parser.add_mutually_exclusive_group()
  option.add_argument('--suite', choices=['unit', 'host', 'native'], help='the native suite requires a built IQ environment')
  option.add_argument('--upstream', metavar='REF', help='inspect a fetched IQ source revision against the pinned baseline')
  args = parser.parse_args()
  history()
  if args.upstream:
    inspect_update(args.upstream)
  if args.suite:
    checks(args.suite)


if __name__ == '__main__':
  try:
    main()
  except subprocess.CalledProcessError as exc:
    sys.exit(f"Check failed ({exc.returncode}): {' '.join(map(str, exc.cmd))}")
