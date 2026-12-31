# VOA search and rescue

An MSc research project: a drone searches for victims and decides when it is worth interrupting its search to help a rescue car that is losing track of its position. The decision uses the value of assistance (VOA). Overview: `README.md`. Design: `voa/DESIGN.md`.

## Commands

Run everything from the repo's root folder, with Python 3.10.

- Install: `python3 -m pip install -r requirements.txt`
- Fast tests: `python3 -m pytest voa/tests`
- All tests, as in CI: `python3 -m pytest voa/tests -m "slow or not slow"`
- One file: `python3 -m pytest voa/tests/test_voa.py`
- One test: `python3 -m pytest voa/tests/test_voa.py::test_cooldown`
- Linter: `python3 -m ruff check .`
- Small benchmark, about a minute: `python3 -m voa.benchmark.run voa/experiments/example.yaml`
- Gazebo, needs ROS 2 Humble (setup in `README.md`): `python3 run_fleet.py --help-policy voa --rviz`

## Boundaries

- Before changing, deleting or weakening an existing test, ask the person you are working with.
- Don't upgrade the pinned versions in `requirements.txt`: newer ones can change the results (`docs/adr/0001-pin-library-versions.md`).
- Don't edit `src/m-explore-ros2/`: it isn't our code.
- Don't edit or delete saved results in `voa/results/`.
- Never touch `.env` files or secrets.
- Point out clearly when a change touches tests, dependencies, CI, or the message formats between the ROS nodes (`INTERFACES.md`).
- Only one Gazebo run at a time on a machine: all runs share `/tmp/voa_fleet`.

## Branches

- Each ticket gets a short branch and a pull request into `Ido_dev`.
- CI runs on every push to `Ido_dev` and every pull request into it. Never merge a red pull request. If `Ido_dev` is red, fix it before running any benchmark.
- Merge `main` into `Ido_dev` often, but never in the middle of a comparison.
- Merge `Ido_dev` into `main` at least at the end of each sprint. Direct pushes to `main` are allowed, and CI doesn't run there.
- GitHub closes issues automatically only for pull requests into `main`, so close the issue by hand when its pull request into `Ido_dev` is merged.

## Testing

How we write and approve tests: `docs/TESTING.md`.

## Mistakes log

One line for each mistake an agent made, so it isn't repeated. Remove lines that are no longer useful.
