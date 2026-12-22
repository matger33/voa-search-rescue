"""The GUI's logic (the window itself is checked by looking at it: python3 -m voa.gui --screens <folder>)."""

import copy

import pytest
import yaml

from voa import gui
from voa.benchmark import experiment as ex


def test_every_parameter_has_a_section_and_an_explanation():
    docs = gui.config_docs()
    missing = {f for f in ex.CONFIG_FIELDS - ex.NOT_SETTABLE if not f.endswith("_sensors")} - set(docs)
    assert not missing
    assert all(section for section, _ in docs.values())
    assert "μ" in docs["voa_mu_default"][1]


def test_values_are_typed():
    assert gui.parse_value("help_n0", "3") == 3
    assert gui.parse_value("help_d0", "1") == 1.0
    assert gui.parse_value("car_homing", "yes") is True
    assert gui.parse_value("voa_mu_default", "none") is None
    for f, v in (("help_n0", "2.5"), ("help_d0", "abc"), ("help_d0", ""), ("car_homing", "maybe")):
        with pytest.raises(ValueError):
            gui.parse_value(f, v)


def test_a_saved_test_loads_back_the_same(tmp_path):
    e = gui.new_test()
    e["models"]["voa"]["voa_sample_amount"] = 30
    e["worlds"]["tiles"] = [1, 2]
    p = tmp_path / "t.yaml"
    p.write_text(gui.to_yaml(gui.clean(e)))
    full = copy.deepcopy(e)
    ex.validate(full)
    assert ex.tasks(ex.load(str(p))) == ex.tasks(full)
    assert "ticks" not in yaml.safe_load(p.read_text())["worlds"]


def test_bad_names_are_refused():
    with pytest.raises(ex.ExperimentError):
        gui.clean({**gui.new_test(), "name": "a/b"})


def test_defaults_say_where_they_come_from():
    e = gui.new_test()
    assert gui.default_of(e, "voa_sample_amount", "voa") == (20, "(budget)")
    e["config"]["r_comm"] = 6.0
    assert gui.default_of(e, "r_comm", "voa") == (6.0, "(shared)")
    assert not gui.used_by("voa_sampler", "threshold") and gui.used_by("voa_sampler", "voa")


def test_the_biggest_difference_first():
    r = lambda w, m, j: {"level": 3, "tiles": 1, "drone_far": False, "world": w, "model": m, "J": j}
    rec = [r(0, "a", 10), r(0, "b", 12), r(1, "a", 10), r(1, "b", 50)]
    assert [w for w, _ in gui.worlds_of(rec, (3, 1, False), True)] == [1, 0]
