import io

from jev_eval.cli import main
from jev_eval.io import save_items
from jev_eval.predictors import Uniform
from jev_eval.progress import stderr_progress, track
from jev_eval.runner import evaluate
from jev_eval.schema import Item, Kind


def items(n: int = 5) -> list[Item]:
    return [Item(f"i{k}", Kind.NOUL, "s", "q", ("yes", "no"), (1, 0)) for k in range(n)]


def test_track_reports_every_item_in_order() -> None:
    calls: list[tuple[str, int, int]] = []
    assert list(track("abc", 3, "s", lambda *a: calls.append(a))) == ["a", "b", "c"]
    assert calls == [("s", 1, 3), ("s", 2, 3), ("s", 3, 3)]


def test_evaluate_reports_predict_and_perm_stages() -> None:
    calls: list[tuple[str, int, int]] = []
    evaluate(items(), Uniform(), perm_probes=2, progress=lambda *a: calls.append(a))
    assert [c for c in calls if c[0] == "predict"][-1] == ("predict", 5, 5)
    assert [c for c in calls if c[0] == "perm"][-1] == ("perm", 2, 2)


def test_printer_throttles_but_always_prints_last() -> None:
    out = io.StringIO()
    report = stderr_progress(min_interval_s=3600, out=out)
    for k in range(1, 101):
        report("predict", k, 100)
    lines = out.getvalue().splitlines()
    assert len(lines) == 2  # first call, then the final one
    assert lines[-1].startswith("[predict] 100/100 (100%)")


def test_cli_progress_flag(tmp_path, capsys) -> None:
    path = tmp_path / "x.jsonl"
    save_items(path, items())
    assert main([str(path), "--progress", "--progress-every", "0"]) == 0
    assert "[predict] 5/5" in capsys.readouterr().err
