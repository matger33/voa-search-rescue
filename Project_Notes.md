Current situation:

## Small issues in need of fixing 
drone gravity off and altitude set to 0.3 meters at the start of the simulation - later we might want to turn it into a pid controlled system.

Interia hack in drone.xacro

the planar plugin keeps the last `cmd_vel`

odometry is perfect - might want to add noise

static TF `map - > drone_map = 0`

the BOOTSTRAP arc is a workaround (SLAM needs some movement to start and NAV2 needs a map) 


TF timing warnings for the car - might want to fix

Still not sure what drone and car we would actually use in the lab might be handy to know and work with them in the simulator


## Roadmap 

1) create a general high level decision module that integrates seamlessly with the current motion planner and SLAM (for both car and drone)
2) decide on a rough research question (we need to know what we assume when designing the system)
3) create an enviorment with rewards (such as disks you need to get to)
4) add noise to the system 
5) allow communication between the drone and car maybe give the drone a downward camera (should check if possible in lab)
6) integrate VOA into the system 
7) Integrate higher level algorithms (such as online mcts for pomdps) and see how the work with VOA.
### This is the end of the system design!
8) Resreach ways to improve on VOA
9) test them in the system
10) repeat until decent results
11)  compare to benchmarks and current models
12)  keep repeating if neccesary
    