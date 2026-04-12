import random
from collections import defaultdict


class TabularRLAgent:
    """
    General tabular reinforcement learning agent.

    The problem object must provide:
        - reset() -> state
        - get_actions(state) -> list of valid actions
        - step(action) -> (next_state, reward, done)
        - state_to_key(state) -> hashable key for the Q-table
    """

    def __init__(
        self,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.2,
        epsilon_decay=0.995,
        min_epsilon=0.01
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Q-table structure:
        # q_table[state_key][action] = value
        self.q_table = defaultdict(lambda: defaultdict(float))

    def _ensure_state_exists(self, problem, state):
        """
        Make sure the state and all valid actions exist in the Q-table.
        """
        state_key = problem.state_to_key(state)
        actions = problem.get_actions(state)

        for action in actions:
            _ = self.q_table[state_key][action]

        return state_key

    def choose_action(self, problem, state):
        """
        Epsilon-greedy action selection.
        """
        state_key = self._ensure_state_exists(problem, state)
        actions = problem.get_actions(state)

        # Explore
        if random.random() < self.epsilon:
            return random.choice(actions)

        # Exploit
        best_value = max(self.q_table[state_key][action] for action in actions)
        best_actions = [
            action for action in actions
            if self.q_table[state_key][action] == best_value
        ]
        return random.choice(best_actions)

    def best_action(self, problem, state):
        """
        Choose the best known action without exploration.
        """
        state_key = self._ensure_state_exists(problem, state)
        actions = problem.get_actions(state)

        best_value = max(self.q_table[state_key][action] for action in actions)
        best_actions = [
            action for action in actions
            if self.q_table[state_key][action] == best_value
        ]
        return random.choice(best_actions)

    def train_q_learning(self, problem, episodes=500, max_steps=100, verbose=False):
        """
        Train with Q-learning.

        Update:
            Q(s,a) <- Q(s,a) + alpha * [reward + gamma * max_a'Q(s',a') - Q(s,a)]
        """
        episode_rewards = []

        for episode in range(episodes):
            state = problem.reset()
            total_reward = 0.0

            for _ in range(max_steps):
                state_key = self._ensure_state_exists(problem, state)

                action = self.choose_action(problem, state)
                next_state, reward, done = problem.step(action)
                total_reward += reward

                if done:
                    td_target = reward
                else:
                    next_key = self._ensure_state_exists(problem, next_state)
                    next_actions = problem.get_actions(next_state)
                    best_next_q = max(self.q_table[next_key][a] for a in next_actions)
                    td_target = reward + self.gamma * best_next_q

                old_value = self.q_table[state_key][action]
                self.q_table[state_key][action] = old_value + self.alpha * (td_target - old_value)

                state = next_state

                if done:
                    break

            episode_rewards.append(total_reward)
            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

            if verbose and (episode + 1) % max(1, episodes // 10) == 0:
                print(
                    f"[Q-learning] Episode {episode + 1}/{episodes} | "
                    f"reward={total_reward:.3f} | epsilon={self.epsilon:.4f}"
                )

        return episode_rewards

    def _generate_episode(self, problem, max_steps=100):
        """
        Generate a full episode for Monte Carlo training.
        Returns a list of (state, action, reward).
        """
        episode = []
        state = problem.reset()

        for _ in range(max_steps):
            action = self.choose_action(problem, state)
            next_state, reward, done = problem.step(action)

            episode.append((state, action, reward))
            state = next_state

            if done:
                break

        return episode

    def train_monte_carlo(self, problem, episodes=500, max_steps=100, first_visit=True, verbose=False):
        """
        Train with Monte Carlo control.
        """
        returns_count = defaultdict(int)
        episode_rewards = []

        for episode_index in range(episodes):
            episode = self._generate_episode(problem, max_steps=max_steps)
            total_reward = sum(reward for _, _, reward in episode)
            episode_rewards.append(total_reward)

            G = 0.0
            seen_pairs = set()

            for state, action, reward in reversed(episode):
                state_key = problem.state_to_key(state)
                G = reward + self.gamma * G
                pair = (state_key, action)

                if first_visit and pair in seen_pairs:
                    continue

                seen_pairs.add(pair)
                returns_count[pair] += 1
                count = returns_count[pair]

                old_value = self.q_table[state_key][action]
                self.q_table[state_key][action] = old_value + (G - old_value) / count

            self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

            if verbose and (episode_index + 1) % max(1, episodes // 10) == 0:
                print(
                    f"[Monte Carlo] Episode {episode_index + 1}/{episodes} | "
                    f"reward={total_reward:.3f} | epsilon={self.epsilon:.4f}"
                )

        return episode_rewards

    def run_greedy_episode(self, problem, max_steps=100):
        """
        Run one episode using only the learned policy.
        """
        state = problem.reset()
        total_reward = 0.0
        history = []

        for _ in range(max_steps):
            action = self.best_action(problem, state)
            next_state, reward, done = problem.step(action)

            history.append({
                "state": state,
                "action": action,
                "reward": reward,
                "next_state": next_state,
                "done": done,
            })

            total_reward += reward
            state = next_state

            if done:
                break

        return history, total_reward

    def print_q_table(self):
        """
        Print the learned Q-table.
        """
        print("\nQ-table:")
        for state_key in self.q_table:
            print(f"State {state_key}:")
            for action, value in self.q_table[state_key].items():
                print(f"    {action} -> {value:.4f}")