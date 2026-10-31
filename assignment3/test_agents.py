"""Independent small examples for algorithm semantics; no course grader used."""

import unittest
from unittest.mock import patch

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


class ModelBasedTests(unittest.TestCase):
    def test_counts_means_and_unseen_pairs(self):
        agent = ModelBasedAgent(["x", "y"], ["w", "g"])
        agent.learn_model([[('x', 'w', 2, 'y', False),
                            ('x', 'w', -1, 'x', True),
                            ('x', 'w', 5, 'y', False)]])
        self.assertEqual(agent.get_transition('x', 'w'), {'x': 1/3, 'y': 2/3})
        self.assertEqual(agent.get_reward('x', 'w'), 2.0)
        self.assertEqual(agent.get_transition('y', 'g'), {'x': .5, 'y': .5})
        self.assertEqual(agent.get_reward('y', 'g'), 0.0)
        dist = agent.get_transition('x', 'w')
        dist['x'] = 100
        self.assertAlmostEqual(agent.get_transition('x', 'w')['x'], 1/3)

    def test_synchronous_sweep(self):
        agent = ModelBasedAgent(['x', 'y'], ['w'], gamma=.5)
        agent.learn_model([[('x', 'w', 2, 'y', False), ('y', 'w', 1, 'x', False)]])
        agent.run_value_iteration(max_iterations=1)
        self.assertEqual([agent.get_value(s) for s in ['x', 'y']], [2.0, 1.0])
        agent.run_value_iteration(max_iterations=1)
        self.assertEqual([agent.get_value(s) for s in ['x', 'y']], [2.5, 2.0])

    def test_known_fixed_point_and_stopping(self):
        agent = ModelBasedAgent(['x'], ['w'], gamma=.9)
        agent.learn_model([[('x', 'w', 2, 'x', False)]])
        agent.run_value_iteration(theta=1e-10)
        self.assertAlmostEqual(agent.get_value('x'), 20.0, places=8)
        self.assertLess(agent.iterations, 1000)
        self.assertLess(agent.deltas[-1], 1e-10)

    def test_refit_resets_counts_and_values(self):
        agent = ModelBasedAgent(['x'], ['w'])
        agent.learn_model([[('x', 'w', 5, 'x', False)]])
        agent.run_value_iteration()
        agent.learn_model([])
        self.assertEqual(agent.counts['x']['w'], 0)
        self.assertEqual(agent.get_reward('x', 'w'), 0.0)
        self.assertEqual(agent.get_value('x'), 0.0)

    def test_literal_model_protocol_does_not_mask_done(self):
        agent = ModelBasedAgent(['x'], ['w'], gamma=.5)
        agent.learn_model([[('x', 'w', 2, 'x', True)]])
        agent.run_value_iteration(theta=1e-10)
        self.assertAlmostEqual(agent.get_value('x'), 4.0, places=8)

    def test_model_tie_order(self):
        agent = ModelBasedAgent(['x'], ['i2', 'i1', 'g', 'w'])
        self.assertEqual(agent.get_policy('x'), 'w')


class QLearningTests(unittest.TestCase):
    def test_initialization_and_tie_order(self):
        agent = QLearningAgent(['x'], ['i2', 'i1', 'g', 'w'])
        self.assertEqual(agent.get_policy('x'), 'w')
        self.assertTrue(all(agent.get_q_value('x', a) == 0 for a in agent.actions))

    def test_hand_calculated_bootstrap_and_terminal(self):
        agent = QLearningAgent(['x', 'y'], ['w', 'g'], gamma=.9, alpha=.5)
        agent.update('y', 'g', 8, 'y', True)  # Q(y,g) = 4
        agent.update('x', 'w', 2, 'y', False)  # Q(x,w) = .5*(2+.9*4)=2.8
        self.assertAlmostEqual(agent.get_q_value('x', 'w'), 2.8)
        agent.update('x', 'w', -2, 'y', True)  # terminal: .5*2.8+.5*(-2)=.4
        self.assertAlmostEqual(agent.get_q_value('x', 'w'), .4)

    def test_offline_order_mode_and_no_randomness(self):
        data = [[('x', 'w', 2, 'x', True)], [('x', 'w', 6, 'x', True)]]
        agent = QLearningAgent(['x'], ['w'], seed=7)
        rng_before = agent.rng.getstate()
        with patch.object(agent, 'update', wraps=agent.update) as update:
            agent.learn(data, mode='decay')
            self.assertEqual([c.args for c in update.call_args_list], [*data[0], *data[1]])
        self.assertEqual(agent.get_q_value('x', 'w'), 3.5)
        self.assertEqual(agent.rng.getstate(), rng_before)
        self.assertEqual(agent.epsilon, .3)
        fixed = QLearningAgent(['x'], ['w'], seed=19)
        fixed.learn(data, mode='fixed')
        self.assertEqual(agent.q, fixed.q)

    def test_empty_data_and_sequential_calls(self):
        agent = QLearningAgent(['x'], ['w'])
        agent.learn([])
        data = [[('x', 'w', 2, 'x', True)]]
        agent.learn(data)
        agent.learn(data)
        self.assertEqual(agent.get_q_value('x', 'w'), 1.5)

    def test_online_exploration_is_seeded(self):
        agents = [QLearningAgent(['x'], ['w', 'g'], epsilon=1, seed=12) for _ in range(2)]
        draws = [[a.select_action('x') for _ in range(100)] for a in agents]
        self.assertEqual(draws[0], draws[1])
        self.assertEqual(set(draws[0]), {'w', 'g'})


class EvaluationTests(unittest.TestCase):
    def test_reset_b1_and_timeout_metric_denominators(self):
        from main import evaluate

        class ScriptedEnv:
            def __init__(self, seed):
                self.first = seed == 100000
                self.index = 0

            def reset(self):
                return 'B1' if self.first else 'B2'

            def step(self, action):
                trajectory = ([('B3', 1, False, {}), ('B1', -10, True, {})]
                              if self.first else [('B3', 1, True, {})])
                result = trajectory[self.index]
                self.index += 1
                return result

        agent = QLearningAgent(['B1', 'B2', 'B3'], ['g'])
        stats = evaluate(agent, ScriptedEnv, n_episodes=2)
        self.assertEqual(stats['mean_return'], -4.0)
        self.assertEqual(stats['total_steps'], 3)
        self.assertEqual(stats['b3_fraction'], 2/3)
        self.assertEqual(stats['b1_terminal_rate'], .5)

    def test_terminal_update_does_not_access_next_state(self):
        agent = QLearningAgent(['x'], ['w'])
        agent.update('x', 'w', -10, 'outside_table', True)
        self.assertEqual(agent.get_q_value('x', 'w'), -5.0)


if __name__ == '__main__':
    unittest.main()
