"""Tabular Q-learning; offline learning never samples actions."""

import random


class QLearningAgent:
    def __init__(self, states, actions, gamma: float = 0.9, alpha: float = 0.5,
                 epsilon: float = 0.3, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.05, seed=None):
        self.states = list(states)
        order = {action: i for i, action in enumerate(("w", "g", "i1", "i2"))}
        self.actions = sorted(actions, key=lambda action: order.get(action, 4))
        if not self.states or not self.actions:
            raise ValueError("states and actions must be non-empty")
        if not 0 <= gamma < 1 or not 0 < alpha <= 1:
            raise ValueError("require gamma in [0, 1) and alpha in (0, 1]")
        if not 0 <= epsilon_min <= epsilon <= 1 or not 0 < epsilon_decay <= 1:
            raise ValueError("invalid epsilon schedule")
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.rng = random.Random(seed)
        self.q = {s: {a: 0.0 for a in self.actions} for s in self.states}

    def learn(self, episodes: list, mode: str = "fixed"):
        """One ordered pass, without shuffling, replay, exploration or decay.

        ``mode`` is retained for the required interface and has no offline effect.
        Repeated calls continue updating the existing Q table.
        """
        for episode in episodes:
            for state, action, reward, next_state, done in episode:
                self.update(state, action, reward, next_state, done)

    def update(self, state, action, reward, next_state, done: bool):
        target = float(reward)
        if not done:
            target += self.gamma * max(self.q[next_state].values())
        old = self.q[state][action]
        self.q[state][action] = float((1.0 - self.alpha) * old + self.alpha * target)

    def get_q_value(self, state, action) -> float:
        return float(self.q[state][action])

    def get_policy(self, state):
        return max(self.actions, key=self.q[state].get)

    def select_action(self, state):
        """Epsilon-greedy action selection, used only by the online experiment."""
        if self.rng.random() < self.epsilon:
            return self.rng.choice(self.actions)
        return self.get_policy(state)
