import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_baselines", Path(__file__).resolve().parents[1] / "scripts/run_baselines.py")
rb = importlib.util.module_from_spec(spec); spec.loader.exec_module(rb)


def test_resume_drops_a_cut_off_last_line(tmp_path):
    out = tmp_path / "m.tsv"
    assert rb.load_done(out) == set()
    out.write_text("a\tក ខ\nb\t\nc\tpart", encoding="utf-8")
    assert rb.load_done(out) == {"a", "b"}
    assert out.read_text(encoding="utf-8") == "a\tក ខ\nb\t\n"


def test_prediction_stays_on_one_line():
    assert rb.one_line(" ក\tខ\n\x0c") == "ក ខ"
