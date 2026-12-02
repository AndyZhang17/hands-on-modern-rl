# From Q-Learning to DQN
* to replace tabular Q-Learning with value functions, approximated by a neural network
* policy gradients, actor-critic, TRPO, PPO and continuous control
* why experience replay and the target network are not optional engineering tricks, but the key reasons DQN is trainable

## DQN Key formulas
* function approximation of value function:
$$ Q(s, a; \theta) \approx Q^*(s, a)$$
* DQN TD target, just subsituting Q in:
$$ V^*(s) = y = r + \gamma\max_{a'}Q(s', a'; \theta^-)$$
* Loss function is the MSE TD-error loss 
$$\begin{aligned}L(\theta) 
&= \mathbb{E}\big[(y - Q(s, a; \theta))^2\big] \\
&=\mathbb{E}_{(s, a, r, s')}
\Big[
    \big(
        r + \gamma\max_{a'}Q(s', a'; \theta^-) - Q(s, a; \theta)
    \big)^2
\Big]
\end{aligned}$$ 
the expectation is approximated in practice by sampling minibatches from the replay buffer (experience replay)

## Issues
* *correlated samples* along trajectories, the gradients computed from recent samples is dominated by the most recent experience. Stabilization 01: train on random samples drawn from past experience.
* in a table, updating $Q(s, a)$ changes one entry. But in NN, all Q-values are changed in one update. This is *moving targets* issue. Same network producing both predictions ($Q(s, a;\theta)$) and target ($\max_{a'}Q(s', a';\theta^-)$) leads to a feedback cycle, which can cause oscillation or divergence. 

To put together with the solutions:
* correlated training data along trajectories: *experience replay*, to break sample corr and improves data reuse.
* bootstrapped targets that move with the network: *target network* $Q(\dots;\theta^-)$, to slow down target drift by using a delayed copy for the TD target.


***summary**: both the correlated samples and the moving target issues are direct consequences of global function approximation (shared weights), which tabular Q-learning completely bypasses.
Tabular Q-learning is naturally immune to both problems precisely because its state-action space is fully decoupled.*

# More to improve
## Double DQN: how to select and evaluate, more
Recall the target function
$$
y = r + \gamma (1-d) \max_{a'}Q(s', a'; \theta^-)
$$
the $\max$ plays two roles at once: select the best next action and evaluate the action using the same noisy estimates. 

Even if each estimate is unbiased on average, the max of noisy estimates becomes positively biased: $\mathbb{E}[\max_{a}\hat{Q}(s, a)] \ge \max_{a}\mathbb{E}[\hat{Q}(s, a)]$. **Double DQN** separates "selection" from "evaluation":
$$\begin{aligned}
a^* &= \argmax_{a'}Q(s', a'; \theta) & \text{current (online) network selects}\\
y_{double} &= r + \gamma (1-d) Q(s', a^*; \theta^-) & \text{target (stale) network evaluates}
\end{aligned}$$
***What if** you swapped them? (Target selects, Online evaluates)*: 
Poor action choices (outdated stale policy, $a^*\sim\theta^-$), unstable loss targets ($y\sim \theta_{\text{online}}$)

### Dueling DQN: decouple state and action values
In many environments, choice of action doesn't matter at every single step. We design the network to learn decoupled (with a centering constraint) $Q(s, a) = V(s) + A(s, a) - \frac{1}{|A|}\underset{a'\in A}{\sum}A(s, a')$

Implementation:
```
feature_layer   : Sequential, state_dim > hidden(a.k.a. feature)
value_stream    : feature > 1 
advantage_stream: feature > action_dim
q_values[action_dim]: values + advantages - advantages.mean(dim = -1, keepdim=True)
```

### Prioritized Experience Replay (PER): better sampling buffer

#### Non-Uniform Sampling
* **TD Error Formulation:** $\delta_i = y_i - Q(s_i, a_i; \theta) $
* **Priority Metric:** $p_i = |\delta_i| + \epsilon$
* **Sampling Probability Distribution:** $P(i) = p_i^\alpha / \sum_k p_k^\alpha$<br>
  where $\alpha$ interpolates between pure prioritization ($\alpha = 1$) and uniform ($\alpha = 0$).

#### Implementation: Lazy Updates
* Problem: *Intractability of Global Updates:* Computing $\delta_i$ for all $i \in N$ replay buffer transitions per gradient step incurs $\mathcal{O}(N)$ forward passes
* *Lazy Update Mechanics:* Priorities are updated strictly for *sampled* indices $i \in \mathcal{B}_t$ (where $\mathcal{B}_t$ is mini-batch at step $t$):
  $p_i \leftarrow |\delta_i| + \epsilon \quad \forall i \in \mathcal{B}_t$
* **Stale Prioritization Lag:** Un-sampled transitions retain stale priorities. Non-zero baseline ($\epsilon > 0$) guarantees $P(i) > 0$, bounding the maximum latency before re-evaluation via stochastic sampling.

---

#### Implementation: Importance Sampling (IS) Bias Correction
* **Objective Distortion Mitigation:** Non-uniform sampling skews the expected gradient (large $\delta_i$ samples are over-represented in samples, hence their gradient). To preserve convergence, gradient updates are weighted by $w_i$:
  $$
  \begin{aligned}
  & w_i = \left( \frac{1}{N} \cdot \frac{1}{P(i)} \right)^{\beta} \\
  & L(\theta) = \mathbb{E}_{i}[w_i\delta^2_i]
  \end{aligned}
  $$
* *Annealing Schedule ($\beta$):* To prevent destabilizing variance early in training, $\beta_t$ anneals from $\beta_0 < 1$ to $\beta = 1.0$:
  $$\beta_t = \min\left(1.0, \, \beta_0 + t \cdot \frac{1 - \beta_0}{T_{\max}}\right)$$
  Ensuring full asymptotic unbiasedness ($\mathbb{E}[\nabla L] = \nabla L_{\text{true}}$) as $\beta \to 1.0$.

---

#### Implementation: Variance Bounding & Normalization
* *Unnormalized Variance Risk:* Extreme values of $P(i) \ll 1$ yield unbounded $w_i \to \infty$, causing catastrophic gradient explosion.
* **Batch Normalization Scaling:**
  $\tilde{w}_i = {w_i}/{\max_{j \in \mathcal{B}_t} w_j}, \quad \tilde{w}_i \in (0, 1]$ <br>
  Bounds the scaling factor across all mini-batches, converting upward gradient scaling into a stable contraction mapping compatible with adaptive optimizers (e.g., Adam).

# Practices
TODOs
* [ ] `5.4` LunarLander and Atari
* [ ] `5.5` Visual Game Projects