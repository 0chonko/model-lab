import importlib.util
from pathlib import Path

PATH = Path(__file__).parents[1] / "adaptation/peft_knockout/analyze.py"
spec = importlib.util.spec_from_file_location("peft_analyze", PATH)
analyze = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze)


def test_recorded_results_give_reported_numbers():
    runs, final = analyze.read("knockout"), analyze.read("final")
    lora = [round(analyze.best_at(runs, step)["lora"][0], 3) for step in (100, 500, 1500, 5000)]
    assert lora == [0.790, 0.631, 0.561, 0.469]
    assert [round(x, 3) for x in analyze.paired(final, "shira")] == [0.011, -0.003, 0.025]
    assert [round(x, 3) for x in analyze.paired(final, "lora_mlp")] == [-0.007, -0.017, 0.002]
