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


def test_a_live_run_has_the_benchmarks_world_and_settings(tmp_path):
    import json

    from voa import make_world as mw
    from voa.benchmark.worlds import make_config
    from voa.config import Config
    e = gui.new_test()
    e["worlds"].update(tiles=[1, 2], victims=7, ticks=150)
    e["config"] = {"help_d0": 0.75, "voa_mu_default": None}
    e["models"]["voa"]["voa_value_method"] = "full_information"
    e["truth"] = {"sigma_odo": 0.4}
    cmd = gui.live_command(e, (3, 2, False), 12, "voa")
    value = lambda name: cmd[cmd.index(name) + 1]
    assert (value("--level"), value("--tiles"), value("--seed"), value("--n-victims")) == ("3", "2", "12", "7")
    assert value("--help-policy") == "voa" and value("--truth-sigma") == "0.4" and "--rviz" in cmd and "--headless" not in cmd
    changes = {k: json.loads(v) for k, v in (cmd[i + 1].split("=", 1) for i, c in enumerate(cmd) if c == "--set")}
    layout = tmp_path / "layout.json"
    layout.write_text(json.dumps(mw.layout_dict(mw.generate_world(3, 12, 7, 2))))
    live = Config.from_layout(str(layout), **changes)
    assert live == make_config(2, "fast", 7, t_max=300, help_d0=0.75, voa_mu_default=None, voa_value_method="full_information")
    # worlds that aren't in the test are fine too
    cmd = gui.live_command(e, (0, 5, True), 99, "never", rviz=False)
    assert (value("--level"), value("--tiles"), value("--seed"), value("--help-policy")) == ("0", "5", "99", "never")
    assert "--drone-far" in cmd and "--rviz" not in cmd
    e["config"]["cell_size"] = 0.25
    with pytest.raises(ex.ExperimentError):
        gui.live_command(e, (3, 1, False), 1, "voa")


@pytest.mark.parametrize("level,tiles,far", [(0, 1, False), (0, 2, True), (1, 1, True), (3, 2, False)])
def test_gazebo_gets_the_benchmarks_world(level, tiles, far):
    import numpy as np

    from voa import make_world as mw
    from voa.benchmark.worlds import gazebo_world, make_world, to_cells
    g, b = gazebo_world(level, tiles, 5, 6, far), make_world(level, tiles, 5, 6, far)
    assert np.array_equal(g.victims, b.victims) and not any(g.blocked[tuple(v)] for v in g.victims)
    assert np.allclose(to_cells(g.drone_spawn), b.drone_start) and np.allclose(to_cells(g.car_spawn), b.car_start)
    assert mw.world_sdf(g).count("disc_") >= 6 and mw.layout_dict(g)["level"] == level
