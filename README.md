# Lunar Lander with PPO

## Goal: what counts as success

The agent count the program as success if, over 100 test games with seeds it never trained on, at most 5% of games end in a crash, flying away or a hovering until the time limit, and the average score is at least 200 (the official "solved" threshold).
The main idea is safety first: in a game, a crash means game over, and in real life it would mean losing the ship and the crew.
So landing reliably matters more than landing perfectly: a bumby landing is better than no landing at all.
The 200 point average makes sure the landings are also good, and keeps my results comparable with others.

### Results from 1st training phase
Around 150k-300k steps the agent hovered and then crashed (a local optimum). Longer hovering results however in worse score. I confirmed it by game lengths and by watching the 200k checkpoint.