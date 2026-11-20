import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from jev_eval import readout as r  # noqa: E402
from jev_eval.runner import evaluate  # noqa: E402
from jev_eval.schema import Item, Kind  # noqa: E402

VOCAB = {w: i + 1 for i, w in enumerate("we decided because the server runs on port answer type decision fact".split())}


def tokenize(states: list[str], texts: list[str]) -> dict[str, "torch.Tensor"]:
    """Bag-of-words ids, padded: enough for a model to learn word/option co-occurrence."""
    rows = [[VOCAB.get(w.strip(":?.").lower(), 0) for w in f"{s} {t}".split()] for s, t in zip(states, texts)]
    width = max(map(len, rows))
    ids = torch.tensor([row + [0] * (width - len(row)) for row in rows])
    return {"input_ids": ids, "attention_mask": (ids > 0).long()}


class TinyEncoder(torch.nn.Module):
    """Embedding plus one pairwise-interaction layer, standing in for a transformer."""

    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.emb = torch.nn.Embedding(len(VOCAB) + 1, dim)
        self.mix = torch.nn.Linear(dim, dim)

    def forward(self, input_ids: "torch.Tensor", attention_mask: "torch.Tensor") -> SimpleNamespace:
        h = self.emb(input_ids)
        ctx = (h * attention_mask.unsqueeze(-1)).sum(1, keepdim=True)
        return SimpleNamespace(last_hidden_state=torch.tanh(self.mix(h * ctx)))


OPTS = ("decision", "fact", "type")


def item(n: int, state: str, label: int, options: tuple[str, ...] = OPTS) -> Item:
    return Item(f"i{n}", Kind.CHOICE, state, "type?", options, tuple(1.0 if k == label else 0.0 for k in range(3)))


def data() -> list[Item]:
    return [item(n, "we decided because", 0) for n in range(12)] + [
        item(n + 12, "the server runs on port", 1) for n in range(12)
    ]


def model() -> "r.Readout":
    torch.manual_seed(0)
    return r.Readout(TinyEncoder(), 16)


def test_output_is_exactly_permutation_equivariant() -> None:
    m = model()
    base = item(0, "we decided because the server", 0)
    p = r.predict_raw(m, tokenize, base)
    assert p.sum() == pytest.approx(1.0)
    for order in itertools.permutations(range(3)):
        q = r.predict_raw(m, tokenize, base.permuted(order))
        assert q == pytest.approx(p[list(order)], abs=1e-6)


def test_predictor_is_bit_identical_under_any_option_order() -> None:
    pred = r.ReadoutPredictor(model(), tokenize, 1.3, "tiny")
    base = item(0, "we decided because the server", 0)
    p = pred.predict(base)
    for order in itertools.permutations(range(3)):
        assert np.array_equal(pred.predict(base.permuted(order)), p[list(order)])


def test_training_lowers_loss_and_learns() -> None:
    m = model()
    cfg = r.TrainConfig(epochs=30, batch_items=6, lr_encoder=1e-2, lr_head=1e-2)
    calls: list[tuple[str, int, int]] = []
    history = r.train(m, tokenize, data(), cfg, progress=lambda *a: calls.append(a))
    assert history[-1] < history[0]
    assert calls[-1] == ("train e30", 4, 4)
    report = evaluate(data(), r.ReadoutPredictor(m, tokenize, 1.0, "tiny"), perm_probes=6)
    assert report.overall["accuracy"] == 1.0
    assert report.perm_drift == 0.0


def test_proper_loss_minimised_at_target() -> None:
    it = [item(0, "x", 1)]
    good = r.proper_loss([torch.tensor([-9.0, 9.0, -9.0])], it, 1.0)
    bad = r.proper_loss([torch.tensor([9.0, -9.0, -9.0])], it, 1.0)
    assert float(good) < 1e-3 < float(bad)


def test_temperature_fit_on_val_and_default() -> None:
    m = model()
    assert r.fit_readout_temperature(m, tokenize, []) == 1.0
    t = r.fit_readout_temperature(m, tokenize, data())
    assert t > 0
    pred = r.ReadoutPredictor(m, tokenize, t, "tiny")
    assert pred.name == f"readout:tiny+T={t:.2f}"
    assert np.isclose(pred.predict(data()[0]).sum(), 1.0)


def test_hf_round_trip(tmp_path) -> None:
    """Save and reload through transformers with a tiny public model; skipped offline."""
    name = "hf-internal-testing/tiny-random-BertModel"
    try:
        m = r.hf_readout(name)
        tok = r.hf_tokenizer(name, 32)
    except OSError as e:  # no network or hub unavailable
        pytest.skip(f"hub unavailable: {e}")
    cfg = r.TrainConfig(model=name, max_len=32, epochs=1, batch_items=4)
    history = r.train(m, tok, data()[:8], cfg)
    r.save(m, tmp_path / "ro", cfg, 1.5, history)
    loaded = r.load_predictor(tmp_path / "ro", threads=1)
    assert loaded.temperature == 1.5
    expected = r.ReadoutPredictor(m, tok, 1.5, "x").predict(data()[0])
    assert loaded.predict(data()[0]) == pytest.approx(expected, abs=1e-5)


class Crash(Exception):
    pass


def test_resume_from_checkpoint_matches_uninterrupted_run(tmp_path) -> None:
    cfg = r.TrainConfig(epochs=3, batch_items=5, lr_encoder=1e-2, lr_head=1e-2)
    full = model()
    full_history = r.train(full, tokenize, data(), cfg)

    def crash_after_first(state: dict) -> None:
        r.save_checkpoint(state, tmp_path)
        raise Crash

    with pytest.raises(Crash):
        r.train(model(), tokenize, data(), cfg, on_epoch=crash_after_first)
    state = r.load_checkpoint(tmp_path)
    assert state is not None and len(state["history"]) == 1
    assert not (tmp_path / (r.CHECKPOINT_FILE + ".tmp")).exists()

    resumed = model()
    history = r.train(resumed, tokenize, data(), cfg, resume=state)
    assert history == pytest.approx(full_history)
    for a, b in zip(full.state_dict().values(), resumed.state_dict().values(), strict=True):
        assert torch.allclose(a, b)


def test_resume_refuses_different_settings(tmp_path) -> None:
    cfg = r.TrainConfig(epochs=1, batch_items=6)
    r.train(model(), tokenize, data(), cfg, on_epoch=lambda s: r.save_checkpoint(s, tmp_path))
    state = r.load_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="different training settings"):
        r.train(model(), tokenize, data(), r.TrainConfig(epochs=2, batch_items=6), resume=state)


def test_load_checkpoint_is_none_when_absent(tmp_path) -> None:
    assert r.load_checkpoint(tmp_path) is None


def test_validate_scores_tempered_nll() -> None:
    m = model()
    nll_score, t = r.validate(m, tokenize, data())
    assert t > 0 and 0 < nll_score <= np.log(3) + 1e-6  # temperature fit can only beat uniform-ish raw
    assert r.validate(m, tokenize, []) == (pytest.approx(float("nan"), nan_ok=True), 1.0)


def test_best_epoch_keeps_lowest_val_nll_and_survives_resume(tmp_path, monkeypatch) -> None:
    saved: list[dict] = []
    monkeypatch.setattr(r, "save", lambda m, out, cfg, t, hist, extra=None: saved.append(extra))
    scores = iter([(1.0, 1.0), (0.8, 1.2), (0.9, 1.5), (0.7, 2.0)])
    monkeypatch.setattr(r, "validate", lambda *a: next(scores))
    cfg = r.TrainConfig(epochs=3, batch_items=6)
    hook = r.BestEpoch(model(), tokenize, data(), tmp_path, cfg)
    for epoch in range(3):
        hook({"history": [1.0] * (epoch + 1)})
    assert [e["best_epoch"] for e in saved] == [1, 2]  # epoch 3 (0.9) is worse than epoch 2
    assert "kept epoch 2" in hook.summary()

    resumed = r.BestEpoch(model(), tokenize, data(), tmp_path, cfg, resume=r.load_checkpoint(tmp_path))
    assert resumed.val_nll == [1.0, 0.8, 0.9]
    resumed({"history": [1.0] * 4})
    assert saved[-1] == {"best_epoch": 4, "val_nll_history": [1.0, 0.8, 0.9, 0.7]}


def test_best_epoch_without_val_only_checkpoints(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(r, "save", lambda *a, **k: pytest.fail("no val set: nothing to select"))
    hook = r.BestEpoch(model(), tokenize, [], tmp_path, r.TrainConfig())
    hook({"history": [1.0]})
    assert r.load_checkpoint(tmp_path)["val_nll"] == []
    assert hook.summary().startswith("no val set")


def test_resume_refuses_a_different_val_set(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(r, "save", lambda *a, **k: None)
    monkeypatch.setattr(r, "validate", lambda *a: (0.5, 1.0))
    cfg = r.TrainConfig(epochs=2)
    r.BestEpoch(model(), tokenize, data(), tmp_path, cfg)({"history": [1.0]})
    state = r.load_checkpoint(tmp_path)
    assert r.BestEpoch(model(), tokenize, data(), tmp_path, cfg, resume=state).val_nll == [0.5]
    with pytest.raises(ValueError, match="different val set"):
        r.BestEpoch(model(), tokenize, data()[:-1], tmp_path, cfg, resume=state)


def test_resume_refuses_checkpoint_without_val_scores() -> None:
    legacy = {"history": [1.0, 0.9]}  # written before per-epoch validation existed
    with pytest.raises(ValueError, match="lacks per-epoch val scores"):
        r.BestEpoch(model(), tokenize, data(), Path("."), r.TrainConfig(), resume=legacy)


def test_tokenizer_must_truncate_and_pad_on_the_right() -> None:
    r.check_tokenizer_sides("right", "right")
    with pytest.raises(ValueError, match="truncation_side is 'left'"):
        r.check_tokenizer_sides("left", "right")
    with pytest.raises(ValueError, match="padding_side is 'left'"):
        r.check_tokenizer_sides("right", "left")
