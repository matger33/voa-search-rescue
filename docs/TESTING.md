# Testing

How we write and approve tests. The commands are in `AGENTS.md`.

## What runs where

| Check | When |
|---|---|
| Linter | CI |
| All tests in `voa/tests/`, including the slow ones | CI |
| Fast tests | On your machine, all the time while working |
| Scenario: a benchmark run, or a Gazebo run | By hand, when a change can affect behaviour or results |

Tests marked `slow` run a whole episode. The everyday command skips them.

**Green tests don't mean the results are the same.** The tests don't compare J with saved values. If a change shouldn't affect the results, run the same experiment before and after it and compare J in every episode.

## Acceptance tests: did we build the right thing?

- Each acceptance criterion of a ticket gets at least one test, written before the code, from a concrete example in plain language. If a test makes no sense for it (docs, CI), the pull request shows a real run instead.
- The person responsible for the ticket reads and approves them before the implementation starts.
- They go in `voa/tests/acceptance/`. The first ticket that needs the folder creates it. Existing tests stay where they are.
- They describe what should happen, not how the code does it, so they change only when the required behaviour changes.

## Unit tests: does each piece work?

- One test at a time: write it, say why it should fail, see it fail for that reason, then write the code.
- Test through the functions other code uses, not internal details.
- Cover the edge cases too: empty input, limits, invalid input.
- A bug fix starts with a test that reproduces the bug.
- Keep them fast and repeatable: fixed seeds, no waiting, no Gazebo.

## Rules

- Don't change, delete, skip or loosen an existing test without asking the person you are working with.
- A test that sometimes fails is a bug. Fix it or report it, don't rerun it until it passes.
- Show proof that a change works: test output, a real run, or a screenshot for anything visual.
