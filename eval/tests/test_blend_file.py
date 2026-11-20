import pytest

from jev_eval.blend_file import order_table, server_config, server_section
from jev_eval.orders import orderings
from jev_eval.server import ServerConfig


def test_order_table_covers_every_letter_count() -> None:
    table = order_table(24, 0)
    assert sorted(int(k) for k in table) == list(range(2, 27))
    assert table["3"] == [list(p) for p in orderings(3, 24, 0)]
    assert len(table["4"]) == 24 and len(table["5"]) == 24 and len(table["26"]) == 26


def test_server_section_round_trips() -> None:
    cfg = ServerConfig(base_url="http://h:1/v1", model="m", orders="all", order_cap=24, order_seed=0)
    assert server_config(server_section(cfg)) == cfg


def test_rotations_are_not_a_blend_artifact() -> None:
    with pytest.raises(ValueError, match="--orders all"):
        server_section(ServerConfig(orders="rotations"))


def test_tampered_order_table_is_refused() -> None:
    section = server_section(ServerConfig(orders="all"))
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
    ],
)
def test_out_of_range_server_settings_are_refused(field: str, value: float, match: str) -> None:
    section = server_section(ServerConfig(orders="all"))
    section[field] = value
    with pytest.raises(ValueError, match=match):
        server_config(section)
