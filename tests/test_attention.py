import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[1] / "systems/attention/analyze.py"
spec = importlib.util.spec_from_file_location("attention_analyze", PATH)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_recorded_timings_give_reported_ratios():
    cells = analyze.read("variants")
    severe = ("b8-l1024-severe", "bf16", "full")
    assert [round(x, 3) for x in analyze.ratio(cells, severe, "varlen", "exact")] == [1.738, 1.680, 1.753]
    assert [round(x, 3) for x in analyze.ratio(cells, severe, "varlen", "dense")] == [0.353, 0.316, 0.381]
