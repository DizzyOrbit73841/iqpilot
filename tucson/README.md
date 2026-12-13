# Tucson development branch

This personal, non-commercial IQ.Pilot fork targets the fourth-generation gasoline Tucson with camera-based cruise. Its purpose is to keep vehicle changes reviewable and compare them against a fixed IQ source tree. This is an offline development build. No installer, firmware image or on-road validation is included.

## What runs by default

The starting point is IQ source commit [e31a657](https://github.com/DizzyOrbit73841/iqpilot/commit/e31a657998fbcc081facda5ffbb9c0a55703ced0), labeled `4e10e08`. It is the source revision used by these review branches. The archived November port used the `9ee5d6e` prebuilt. The branch uses the source packaging and APIs. Its eight-review merge has the same Git tree as the archived integration, `edf0104a1736ab5857b0f4998d3c9c2c851da47d`.

| IQ review | Commit | Scope |
| --- | --- | --- |
| [11](https://github.com/IQLvbs/iqpilot/pull/11) | `0ee1836` | In-curve steering feedforward |
| [12](https://github.com/IQLvbs/iqpilot/pull/12) | `3cf6ca8` | Low-speed turn exit and friction compensation |
| [13](https://github.com/IQLvbs/iqpilot/pull/13) | `e2689cb` | Gentler speed reduction above the cruise target |
| [14](https://github.com/IQLvbs/iqpilot/pull/14) | `591f3bb` | Smoother pickup when control resumes |
| [15](https://github.com/IQLvbs/iqpilot/pull/15) | `8d2ae45` | Finish a model-planned stop closer to the chosen point |
| [16](https://github.com/IQLvbs/iqpilot/pull/16) | `3d9ea43` | Launch v4 and jerk shaping, followed by launch v5 here |
| [17](https://github.com/IQLvbs/iqpilot/pull/17) | `4bd0454` | Startup message readiness and steering state synchronization |
| [18](https://github.com/IQLvbs/iqpilot/pull/18) | `dcc7fe9` | Optional signal hold including its IQDBC safety change, off by default |

**Tune 1 is launch v5** in `d11dc9d`. It keeps the acceleration cap through the second upshift. Launch and the additional replay profiles require the Tucson fingerprint, openpilot longitudinal control and exactly the recorded CAN-FD flags (8206, optionally with the SPAS2 blinker flag). The older review changes retain their original gates. Some use only the model fingerprint shared across trims. No generalization to hybrid or HDA2 layouts has been validated.

## Braking profiles

[Profile selection](../iqpilot/selfdrive/controls/lib/tucson_replay.py) is a planner constructor argument used by offline tests. The normal planner constructs `BASE`. No settings, startup scripts or remote switches activate the experiments. Each replay profile builds on the preceding row.

| Trace argument | Added behavior | What to examine |
| --- | --- | --- |
| `base` | Eight reviews plus launch v5 | Reference for further changes |
| `tune2` | Earlier model-based slowing and temporary extra room in a moving lead's stop target | Unnecessary slowdowns and minimum gap. Moving the target forward can reduce clearance. |
| `tune3` | Distant leads no longer cancel early slowing immediately | Releasing and then braking again as a queue comes into view |
| `tune4` | Allow release of a lost stop target after a moving lead appears to leave the planned path | Mistaken releases during dropouts. No qualifying road example was confirmed. |
| `tune5` | Keep confirmed slowing active through a less pronounced slowdown | Double braking on turn approaches and false slowdowns. The archived install lacks post-restart confirmation. |

The replay adapter discards history on interruptions, overrides, invalid configuration or stale timestamped inputs. A signal, excessive wheel angle or another tracked lead during the loss window cancels the candidate release. These guards are deliberate differences from the archive. The separate flicker experiment, longer signal wait and local warning mask are excluded. No new sign or light recognition is provided.

## Reproduce the checks

Use a development host with Git, Python 3.12, uv and Clang. Clone the full branch history. Scripts resolve IQDBC from this checkout. They build a host test library and generate DBCs locally.

```sh
git clone --branch tucson --single-branch https://github.com/DizzyOrbit73841/iqpilot.git
cd iqpilot
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r tucson/requirements.txt
source .venv/bin/activate
python tucson/check.py --suite host
bash tucson/compare.sh
```

- `python tucson/check.py` checks pinned ancestry, the integrated tree, license preservation, whitespace and unchanged IQDBC safety sources since review 18.
- `--suite unit` adds the smaller standalone test selection. `--suite host` includes that selection, Hyundai, IQDBC safety and focused controls. `--suite native` requires a separately built IQ host environment and uses its real planner dependencies for the focused tests.
- `bash tucson/compare.sh /path/to/new-log-directory` keeps both full controls logs. Without a directory it removes temporary results on exit. The [comparator](compare_controls.py) rejects incomplete logs, missing tests and new failures. Unchanged baseline failures still appear in the report.
- The host runner substitutes logging, messaging, model-bundle lookup and a flat, no-lead solver. It cannot establish following-distance performance, correct native integration or vehicle safety. No MISRA analysis, native device build, hardware-in-the-loop testing or road testing was performed for this branch.

## Compare repeatable synthetic drives

Run from the checkout root after the host checks. This example saves a reference outside the checkout. After a change, use the same profile, seed count and interpreter to check for unexpected differences. Use a new filename to save a different profile.

```sh
root="$PWD"
results=$(mktemp -d)
cd artifacts/package_sources/iqdbc
export PYTHONPATH="$root:$PWD"
python "$root/tucson/offline/trace.py" tune5 --save "$results/hold.npy"
python "$root/tucson/offline/trace.py" tune5 --compare "$results/hold.npy"
cd "$root"
unset PYTHONPATH
```

Each row contains seed, frame, speed, acceleration request, stop request, filtered speed, control state and scenario type. The scenarios cover cruising, takeovers, model-planned stops and bend speed targets. They do not simulate a reliable tracked car. Use the dedicated lead tests for target behavior. The trace fails for nonfinite values or differences over an absolute tolerance of 1e-9. Use `--drives 12` on both commands for a short check.

## Initial verification on macOS

| Check | Result |
| --- | --- |
| Standalone checks | 213 passed, including 13 comparator tests |
| Hyundai | 1,244 passed and 399 subtests passed |
| IQDBC safety, excluding MISRA | 4,243 passed and 31,433 subtests passed |
| Focused controls with host substitutes | 309 passed |
| Full controls on IQ / Tucson | 950 / 1,259 passed. Both had the same 56 failures and six collection errors. No lost tests or new failures. |

Selections overlap. The full controls comparison includes failures involving following distance and solver behavior. Missing native messaging, MPC and private runtime dependencies also limit collection.

Against the archived Tune 5 source, the seeded planner trace matched all 115,764 frames across 240 synthetic drives, including 3,183 stop frames. The reference NumPy file had SHA-256 `e811839815ad5142c601b1178e56189c2c04d4fb7631802dbd58ea6e4353118d`. A separate launch comparison covered 280,000 synthetic controller frames and differed only by floating-point rounding (maximum absolute difference below 3e-15). Archived sources and personal logs are outside the repository.

## Review IQ updates

Keep the personal branch independent of moving release names. Configure the second remote once in a new clone.

```sh
git remote add upstream https://github.com/IQLvbs/iqpilot.git
git fetch --no-tags upstream beta:refs/remotes/upstream/beta
python tucson/check.py --upstream upstream/beta
```

The report compares tree paths against the pinned source, even across rewritten histories. It rejects prebuilt revisions and performs no merge. For `592524a`, 133 paths changed upstream and the only shared code path was `iqpilot/common/params_keys.h`, in different sections. Inspect the actual source and dependencies before taking changes.

Evaluate each update on a separate local branch. Retain the eight review commits and the original comparison point. Record any replacement reference, run both suites and compare traces before promoting the update. Keep binaries, vehicle identifiers, private logs and generated traces out of commits. Preserve the [IQ.Lvbs license and upstream notices](../LICENSE).
