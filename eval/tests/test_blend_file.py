from pathlib import Path

import pytest

from jev_eval.blend_file import APPROVED_SERVER, check_server, main, order_table, server_config, server_section
from jev_eval.orders import orderings
from jev_eval.server import ServerConfig


def approved(orders: str = "all", order_cap: int = 24, order_seed: int = 0) -> ServerConfig:
    url, model = APPROVED_SERVER
    return ServerConfig(base_url=url, model=model, orders=orders, order_cap=order_cap, order_seed=order_seed)


def test_order_table_covers_every_letter_count() -> None:
    table = order_table(24, 0)
    assert sorted(int(k) for k in table) == list(range(2, 27))
    assert table["3"] == [list(p) for p in orderings(3, 24, 0)]
    assert len(table["4"]) == 24 and len(table["5"]) == 24 and len(table["26"]) == 26


def test_server_section_round_trips() -> None:
    cfg = approved(orders="all", order_cap=24, order_seed=0)
    assert server_config(server_section(cfg)) == cfg


def test_rotations_are_not_a_blend_artifact() -> None:
    with pytest.raises(ValueError, match="--orders all"):
        server_section(approved(orders="rotations"))


def test_tampered_order_table_is_refused() -> None:
    section = server_section(approved(orders="all"))
    section["orderings"]["2"] = [[1, 0]]
    with pytest.raises(ValueError, match="do not match"):
        server_config(section)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("timeout_s", 0.0, "timeout_s"),
        ("timeout_s", 601.0, "timeout_s"),
        ("top_logprobs", 0, "top_logprobs"),
        ("top_logprobs", 21, "top_logprobs"),
        ("max_state_chars", 0, "max_state_chars"),
        ("floor", 0.0, "floor"),
        ("floor", 0.5, "floor"),
        ("order_cap", 25, "order_cap"),
    ],
)
def test_out_of_range_server_settings_are_refused(field: str, value: float, match: str) -> None:
    section = server_section(approved(orders="all"))
    section[field] = value
    with pytest.raises(ValueError, match=match):
        server_config(section)


@pytest.mark.parametrize(
    ("base_url", "model"),
    [
        ("http://192.168.10.104:8080/v1/", APPROVED_SERVER[1]),
        ("https://192.168.10.104:8080/v1", APPROVED_SERVER[1]),
        ("http://192.168.10.104:9000/v1", APPROVED_SERVER[1]),
        ("http://localhost:8080/v1", APPROVED_SERVER[1]),
        (APPROVED_SERVER[0], "qwen3.6-35b-a3b-other"),
    ],
)
def test_only_the_approved_server_is_accepted(base_url: str, model: str) -> None:
    """Same cases as `only_the_approved_server_and_model_are_accepted` in blend_file.rs."""
    check_server(*APPROVED_SERVER)
    section = server_section(approved(orders="all"))
    section["base_url"], section["model"] = base_url, model
    with pytest.raises(ValueError, match="only .* is approved"):
        server_config(section)


def test_fitting_refuses_another_server_before_loading_anything(tmp_path: Path) -> None:
    args = ["--readout", str(tmp_path / "missing"), "--items", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "b.json")]
    with pytest.raises(ValueError, match="is approved"):
        main([*args, "--base-url", "http://example.com/v1"])


def test_oversized_blend_files_are_refused_before_parsing(tmp_path: Path) -> None:
    from jev_eval.blend_file import MAX_BLEND_BYTES, load_blend

    with pytest.raises(ValueError, match="at most"):
        load_blend(b" " * (MAX_BLEND_BYTES + 1), tmp_path)


def test_order_cap_past_the_bound_is_refused_before_fitting(tmp_path: Path) -> None:
    args = ["--readout", str(tmp_path / "missing"), "--items", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "b.json")]
    with pytest.raises(ValueError, match="--order-cap"):
        main([*args, "--order-cap", "25"])
