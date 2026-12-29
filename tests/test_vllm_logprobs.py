import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
FOLDER = Path(__file__).parents[1] / "systems/vllm_logprobs"
sys.path.insert(0, str(FOLDER))
import analyze  # noqa: E402
import faults  # noqa: E402


def test_recorded_scores_give_reported_numbers():
    data = analyze.load()
    n80 = analyze.evaluate(data["transformers"], "logprob", faults.BENIGN)["n80"]
    assert [n80[c] for c in ("rope-1", "stale-1L", "eps-0.0001", "eps-1e-05")] == [2, 32, 2, float("inf")]
    assert [round(x, 2) for x in analyze.shift(data["settings"], "eager", "base")] == [0.73, 0.52, 0.94]
    assert analyze.identical(data["settings"], "base-rerun", "base") == 316


def test_recorded_outputs_give_repeat_counts():
    assert list(analyze.repeat_test().values()) == [(200, 0), (129, 5), (93, 7), (96, 10)]
