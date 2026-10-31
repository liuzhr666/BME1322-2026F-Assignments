"""Empirical model and synchronous value iteration (assignment protocol 3.1)."""


class ModelBasedAgent:
    def __init__(self, states, actions, gamma: float = 0.9, seed=None):
        self.states = list(states)
        order = {action: i for i, action in enumerate(("w", "g", "i1", "i2"))}
        self.actions = sorted(actions, key=lambda action: order.get(action, 4))
        if not self.states or not self.actions:
            raise ValueError("states and actions must be non-empty")
        if not 0 <= gamma < 1:
            raise ValueError("gamma must be in [0, 1)")
        self.gamma = gamma
        self.learn_model([])

    def learn_model(self, episodes: list):
        """Fit from scratch using only the supplied transition observations."""
        self.counts = {s: {a: 0 for a in self.actions} for s in self.states}
        totals = {s: {a: 0.0 for a in self.actions} for s in self.states}
        counts = {
            s: {a: {ns: 0 for ns in self.states} for a in self.actions}
            for s in self.states
        }
        for episode in episodes:
            for state, action, reward, next_state, _done in episode:
                self.counts[state][action] += 1
                counts[state][action][next_state] += 1
                totals[state][action] += reward

        self.transitions = {s: {} for s in self.states}
        self.rewards = {s: {} for s in self.states}
        for state in self.states:
            for action in self.actions:
                n = self.counts[state][action]
                self.transitions[state][action] = {
                    ns: counts[state][action][ns] / n if n else 1.0 / len(self.states)
                    for ns in self.states
                }
                self.rewards[state][action] = float(totals[state][action] / n if n else 0.0)
        self.values = {s: 0.0 for s in self.states}
        self.iterations = 0
        self.deltas = []

    def _action_value(self, state, action, values):
        # Use the equation specified in section 3.1, including its B1 term.
        # No terminal mask or true simulator reward/transition table is added.
        return self.rewards[state][action] + self.gamma * sum(
            prob * values[ns] for ns, prob in self.transitions[state][action].items()
        )

    def run_value_iteration(self, theta: float = 1e-4, max_iterations: int = 1000):
        """Synchronous sweeps; subsequent calls continue from the current values."""
        if theta < 0 or max_iterations < 0:
            raise ValueError("theta and max_iterations must be non-negative")
        self.iterations = 0
        self.deltas = []
        for _ in range(max_iterations):
            old_values = self.values
            new_values = {
                s: max(self._action_value(s, a, old_values) for a in self.actions)
                for s in self.states
            }
            delta = max(abs(new_values[s] - old_values[s]) for s in self.states)
            self.values = new_values
            self.iterations += 1
            self.deltas.append(delta)
            if delta < theta:
                break

    def get_transition(self, state, action) -> dict:
        return self.transitions[state][action].copy()

    def get_reward(self, state, action) -> float:
        return float(self.rewards[state][action])

    def get_value(self, state) -> float:
        return float(self.values[state])

    def get_policy(self, state):
        return max(self.actions, key=lambda a: self._action_value(state, a, self.values))
