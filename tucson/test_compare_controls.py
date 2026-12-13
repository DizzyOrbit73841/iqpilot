import pytest

from tucson.compare_controls import compare, parse

HEADER = "====== short test summary info ======\n"
PASS = "PASSED tests/test_case.py::test_ok\n"
END = "1 passed in 0.10s\n"


def test_normalizes_paths_and_trims_reasons():
  log = HEADER + "FAILED ../../../iqpilot/selfdrive/controls/tests/test_a.py::TestA::test_plan[a - b] - assert False\n"
  log += "ERROR ./tests/test_b.py - ImportError\n=== 1 failed, 3 warnings, 1 error in 61.01s (0:01:01) ==="
  expected = {"iqpilot/selfdrive/controls/tests/test_a.py::TestA::test_plan[a - b]": "FAILED", "tests/test_b.py": "ERROR"}
  assert parse(log) == parse(log.replace("../../../", "/tmp/fork/")) == expected


def test_only_unchanged_outcomes_and_passes_are_allowed():
  base = {"a": "FAILED", "b": "ERROR", "c": "PASSED"}
  assert not compare(base, {**base, "b": "PASSED", "d": "PASSED"})
  assert compare(base, {"a": "ERROR", "c": "FAILED", "d": "ERROR"}) == [
    "FAILED -> ERROR a", "ERROR -> MISSING b", "PASSED -> FAILED c", "NEW -> ERROR d",
  ]


@pytest.mark.parametrize("log", [
  "", HEADER, PASS + END, HEADER + PASS, HEADER + END, (HEADER + PASS + END) * 2,
  HEADER + PASS * 2 + "2 passed in 0.1s", HEADER + PASS + "2 passed in 0.1s",
  HEADER + PASS + "1 passed, 1 skipped in 0.1s", HEADER + PASS.replace("test_ok", "test_...") + END,
  HEADER + PASS + "garbage\n" + END,
])
def test_rejects_invalid_or_ambiguous_summary(log):
  with pytest.raises(ValueError):
    parse(log)
