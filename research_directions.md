# Research directions

Ideas for improving VOA, as of 2026-12-31. None of them is built yet. The numbers are only labels, not a ranking.

- **Part A:** worked-out directions, each with a check to do before building it.
- **Part B:** ideas already written in `Project_Plan.md` and `voa/voa_core.py`.
- **Part C:** gaps in today's VOA that came up while reading the code.

For how VOA works today and the results so far, see `HANDOFF_research.md`.

---

## Part A: worked-out directions

### 1. Help now, or wait?

**Question:** when VOA says to help, would the same help be worth more a bit later?

**Why:** VOA only values the earliest possible meeting. In big worlds each flight is expensive, so helping too early could waste it.

**Idea:** only when the drone is about to help, also value that help at 2 later times. If later is clearly better, keep searching. Costs about 1.5 times today's VOA at those decisions.

**Check first:** at saved decisions, simulate helping now and helping later. If later is rarely better, drop this.

### 2. Share where victims are not

**Question:** when is "nothing here" worth a flight?

**Why:** the drone only sends cells above θ, so the car never learns which areas were searched and found empty. In big worlds it may waste a lot of time sweeping them.

**Idea:** send the empty areas too. The drone then has something useful to share before it finds anyone, and large empty areas should be less sensitive to the car's drift than single POIs.

**Check first:** compare free sharing of the whole map with free sharing of POIs only, both with LOC. If J is about the same, drop this.

### 3. Choose the message by its effect

**Question:** which cells should the drone send, instead of everything above θ?

**Why:** a 0.5 cell on the car's path may help more than a 0.9 cell that pulls it away from other victims.

**Idea:** send the set of cells that lowers the car's expected J the most. Close to OCBC (Marcotte et al.), so read it first.

**Check first:** do direction 2's test. This one only matters if bandwidth is limited, or if sending everything makes the car plan worse.

---

## Part B: ideas already in the project files

### 4. Multi-step (rollout) VOA

Let the imagined future continue with the drone's own policy, so later helps are counted too. Today's VOA assumes this help is the only one. Direction 1 is a smaller step the same way: it looks at later times, but still at a single help.

### 5. Learned (RL) VOA

Learn when, where and what to share from many offline episodes, with the benchmark as the training environment. It could replace the VOA computation.

### 6. State abstraction

Reduce the problem to a simpler one that is solved offline, and use that solution online.

### 7. VOA requests

The car decides when it wants help. Today it never asks.

### 8. Intercept meeting point

Fly to where the car *will* be, not where it is now. There is a TODO for this in `voa/single_step_voa_drone.py`, above `decide()`.

### 9. Reward shaping

Change the drone's search reward so that its numbers line up with J. Related to directions 12 and 13.

### 10. Tuning

The cooldown, coarser time steps inside VOA, the confidence factor z and the decision margin δ. Possibly tuned automatically.

### 11. Longer term

- The drone estimates the car's belief instead of knowing it.
- More help types: sending a path, scanning an area, clearing movable obstacles, help in caves or in low visibility.
- A downward camera and real robots in the lab.

---

## Part C: gaps noticed in today's VOA

These are observations, not tested ideas. The third gap we discussed, that VOA compares helping now with never helping, is covered by directions 1 and 4.

### 12. The value of searching ignores delivery

The drone's search value counts a victim as soon as it is found. The car benefits only once the drone delivers that information, which takes longer in big worlds.

### 13. The two sides of the decision use different units

VOA is in waiting time (J), while the drone's search loss is in discounted victims found. μ converts between them. It is a running average of VOA(POI) per POI sent, which is a heuristic.
