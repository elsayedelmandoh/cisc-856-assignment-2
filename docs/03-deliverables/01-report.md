Elsayed Elmandouh - 20596379 - CISC 856 - Reinforcement Learning,
Queen's University

# Objective

Apply four Monte Carlo methods to a 3x4 gridworld environment and
compare how they converge, what policies they learn, and how well each
explores.

# Environment

The agent moves around a 3x4 grid with 12 states (0-11):

     0   1   2   3(g)     <- goal (green, +1, terminal)
     4   5(w) 6   7(d)    <- wall (blocked), danger (red, -1, non-terminal)
     8(s) 9  10  11       <- start (bottom-left)

  Parameter          Value
  ------------------ -------------------------------------
  Actions            Up, Right, Left, Down
  Start              State 8 (bottom-left)
  Wall               State 5 (bounce back, cannot enter)
  Goal               State 3 (+1 reward, ends episode)
  Danger             State 7 (-1 reward, keeps going)
  Step reward        $-0.1$
  Max steps          30
  Discount (gamma)   0.95

  : Environment parameters.

If the agent hits a wall or the edge of the grid it stays in place. The
danger cell gives a penalty but does not end the episode --- the agent
has to learn to deal with it.

# Methodology

## How Monte Carlo Works

Monte Carlo methods learn by finishing whole episodes first, then
looking back at what happened. After each episode we calculate the
discounted return (sum of future rewards) for every state-action pair
and average them to estimate $Q(s,a)$. The policy improves by picking
the action with the highest $Q$-value.

All four algorithms use **first-visit MC** --- only the first time a
(state, action) pair shows up in an episode counts. This keeps variance
lower than every-visit.

## Algorithm I - On-Policy MC with Exploring Starts

**How it works.** Every episode starts with a random (state, action)
pair --- any state that is not the goal or wall, any random action.
After that first step the agent follows its current greedy policy. This
guarantees every pair gets explored eventually without needing any
epsilon parameter.

**Update rule.** After the episode ends, we compute returns backwards
($G_t = R_t + \gamma G_{t+1}$). For each first visit to $(s,a)$,
$Q(s,a)$ becomes the running average of all observed returns. Then the
policy is updated greedily: $\pi(s) = \arg\max_a Q(s,a)$.

## Algorithm II - On-Policy MC with Epsilon-Greedy

**How it works.** Instead of random starts, the agent always starts at
state 8 and picks actions with epsilon-greedy: 10% of the time it acts
randomly, 90% of the time it picks the best known action. The same
policy collects data and gets improved --- truly on-policy.

**Update rule.** Same first-visit update for $Q$. The policy is
maintained as a proper epsilon-soft distribution:

    pi(s, a) = 1 - eps + eps/|A|   if a is the best action
            = eps/|A|              otherwise

## Algorithm III - Off-Policy MC Prediction

**How it works.** Here we separate behaviour from learning. A uniform
random policy collects episodes, but we use those episodes to evaluate a
*different* target policy (the greedy policy from Algorithm I). This is
useful when you cannot or do not want to execute the target policy, but
still want to know how good it is.

**Importance sampling.** The returns from the behaviour policy are
reweighted using:

    rho_t = prod pi_target(a_k|s_k) / pi_behaviour(a_k|s_k)

Since the target policy is deterministic, rho becomes zero at the first
mismatch. We use **weighted importance sampling** --- instead of a
simple average we do:

    C(s) += w
    V(s) += (w / C(s)) * (G - V(s))

Weighted IS beats ordinary IS because it has much lower variance (the
denominator grows with experience), at the cost of a tiny bias that
disappears with enough data.

## Algorithm IV - Off-Policy MC Control

**How it works.** The most flexible setup: a uniform random behaviour
policy collects data while the agent learns a greedy target policy. This
means full exploration (behaviour is always random) while still
converging to the optimal policy.

**Update rule.** The $Q$-function is updated incrementally with weighted
importance sampling:

    C(s,a) += w
    Q(s,a) += (w / C(s,a)) * (G - Q(s,a))
    pi(s)   = argmax_a Q(s,a)

The importance weight $w$ starts at 1 and accumulates backward. When the
behaviour action differs from what the greedy target would pick, $w$
drops to zero for all earlier steps and we stop. The target policy gets
updated after each step of the backward pass.

# Implementation

The code lives in three files:

- **`src/config/settings.py`** --- Grid dimensions, rewards, action
  mappings. Loads from `.env` so you can tweak without touching code.

- **`src/utils/helpers.py`** --- The environment dynamics (`step`,
  `generate_episode`, `compute_returns`), all four MC algorithms, and
  the plotting functions.

- **`main.py`** --- Runs all four algorithms, saves three figures,
  prints Q-tables and V-values to the terminal.

**Hyperparameters.** Algorithms I and II run for 8,000 episodes.
Algorithms III and IV (the off-policy ones) run for 16,000 episodes
because importance sampling introduces more variance that needs more
data to average out.

# Results

## Learned Q-Values (On-Policy Exploring Starts)

  State            Up       Right        Left    Down Best
  ------- ----------- ----------- ----------- ------- -------
  0             0.468   **0.616**       0.476   0.343 Right
  1             0.607   **0.755**       0.486   0.617 Right
  2             0.743   **0.900**       0.617   0.617 Right
  Goal          0.000       0.000       0.000   0.000 ---
  4         **0.484**       0.352       0.343   0.187 Up
  6         **0.754**    $-0.245$       0.601   0.472 Up
  Fire      **0.900**    $-0.245$       0.608   0.327 Up
  Start     **0.356**       0.342       0.165   0.216 Up
  9             0.340   **0.482**       0.219   0.353 Right
  10        **0.612**       0.346       0.353   0.458 Up
  11         $-0.245$       0.350   **0.483**   0.346 Left

  : Learned $Q$-values and greedy policy for on-policy MC with exploring
  starts.

The learned policy makes intuitive sense:

- Top row (states 0-2) $\rightarrow$ move right toward the goal at state
  3.

- Middle row (states 4, 6) $\rightarrow$ move up toward the top row.

- Bottom row $\rightarrow$ states 8 and 10 go up; state 9 goes right to
  10 then up.

- State 11 (bottom-right corner) $\rightarrow$ moves left to 10 then up.

- The danger cell (7) $\rightarrow$ moves up (away from danger, toward
  goal).

- State 6 $\rightarrow$ moves up (toward goal) --- the agent correctly
  ignores the $-0.1$ step penalty to get closer.

## State-Value Estimates (Off-Policy Prediction)

  State     $V(s)$
  ------- --------
  0          0.578
  1          0.726
  2          0.900
  Goal       0.000
  4          0.444
  6          0.726
  Fire       0.900
  Start      0.331
  9          0.448
  10         0.574
  11         0.402

  : State-value estimates from off-policy weighted importance sampling.

The value estimates follow a clear gradient: states closer to the goal
have higher values. State 2 (right next to goal) hits $V = 0.900$. The
start state is at $V = 0.331$ --- lower because it takes more steps to
reach the goal.

## Learned Policies

<figure id="fig:policies" data-latex-placement="ht!">
<img src="../../docs/02-results/fig01_mc_policies.png" style="width:95.0%" />
<figcaption>Policy comparison — all three control methods.</figcaption>
</figure>

Figure [1](#fig:policies){reference-type="ref" reference="fig:policies"}
compares the $Q$-value heatmaps and policy arrows for all three control
methods. All three discover essentially the same optimal path: Start (8)
$\rightarrow$ Up $\rightarrow$ 4 $\rightarrow$ Up $\rightarrow$ 0
$\rightarrow$ Right $\rightarrow$ 1 $\rightarrow$ Right $\rightarrow$ 2
$\rightarrow$ Right $\rightarrow$ Goal (3). The off-policy control
method has noisier $Q$-values at less-visited states but the policy
stays correct.

## Off-Policy Prediction Heatmap

<figure id="fig:prediction" data-latex-placement="ht!">
<img src="../../docs/02-results/fig02_mc_prediction.png" style="width:70.0%" />
<figcaption>State-value function from weighted importance
sampling.</figcaption>
</figure>

Figure [2](#fig:prediction){reference-type="ref"
reference="fig:prediction"} shows the state-value function $V(s)$
estimated by off-policy weighted importance sampling. The target policy
is the greedy policy learned by Algorithm I. The heatmap clearly shows
higher values near the goal, with the wall cell blanked out.

## Learning Curves

<figure id="fig:curves" data-latex-placement="ht!">
<img src="../../docs/02-results/fig03_mc_learning_curves.png" style="width:85.0%" />
<figcaption>Episode reward curves (window=200).</figcaption>
</figure>

Figure [3](#fig:curves){reference-type="ref" reference="fig:curves"}
plots total reward per episode smoothed over 200 episodes. All three
methods converge to stable positive reward:

- **Exploring starts** --- converges fastest, reaching positive reward
  within $\sim$`<!-- -->`{=html}500 episodes.

- **Epsilon-greedy** --- slightly slower start because the 10% random
  actions add noise, but converges to the same level.

- **Off-policy control** --- takes the longest and has the most variance
  (needs 2$\times$ episodes), because the uniform behaviour policy
  generates many irrelevant trajectories.

# Exploration Strategy Breakdown

  Method                           How It Explores                     Efficiency                                    Coverage
  -------------------------------- ----------------------------------- --------------------------------------------- ----------------------------
  Exploring starts                 Random $(s,a)$ at episode start     High --- every pair visited directly          Guaranteed from episode 1
  Epsilon-greedy                   10% random actions during episode   Medium --- 10% of steps are wasteful          Asymptotic
  Off-policy (uniform behaviour)   Fully random policy                 Low --- most trajectories useless to target   Guaranteed by construction

  : Exploration strategy comparison.

**Exploring starts** is the most efficient for a small grid like this
--- every (state, action) gets sampled immediately. The downside is that
real environments rarely let you start in any state you want.

**Epsilon-greedy** is the most practical general-purpose method. One
hyperparameter controls the exploration-exploitation tradeoff, and it
works without any special environment access. The 10% random noise is
visible in the learning curves but does not hurt the final policy.

**Off-policy methods** are the most flexible --- they can learn from any
source of data, even data collected by a different agent. The tradeoff
is efficiency: the uniform behaviour policy generates many episodes that
do not follow the target policy, so it needs roughly 2$\times$ more
episodes. Weighted importance sampling is essential here --- ordinary
importance sampling would have infinite variance for this problem.

# What Went Wrong and What We Learned

## Importance Sampling Variance

The off-policy algorithms struggled with high variance because the
importance sampling ratio multiplies across time steps. Weighted
importance sampling helped a lot, but even then the off-policy control
method needed twice as many episodes to stabilize.

## The Danger Cell Is Tricky

The danger cell (state 7) gives $-1$ reward but does not end the
episode. This makes the problem more realistic --- the agent needs to
learn when it is worth taking a hit versus when to avoid it. The learned
solution routes through danger only when it is the best path (moving up
from state 7 toward the goal).

## The Wall Creates a Bottleneck

State 5 is a wall that the agent bounces off, staying in place and
getting the step penalty. This blocks the direct path up the middle of
the grid, forcing the agent to go around the left or right side.

## Off-Policy Control Stability

In the first few episodes the target policy is basically random, so it
almost never matches the behaviour policy. This means the importance
weight drops to zero early in the backward pass and very little learning
happens. Randomizing the initial target policy helped avoid an initial
bias toward action 0 (up) that made this worse.

# References {#references .unnumbered}

1.  Precup, D., Sutton, R. S., & Singh, S. (2000). Eligibility Traces
    for Off-Policy Policy Evaluation. *ICML 2000*.
    <https://www.researchgate.net/publication/2397560_Eligibility_Traces_for_Off-Policy_Policy_Evaluation>
