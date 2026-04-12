from General_PS_Agent.Agent.agent import TabularRLAgent
from General_PS_Agent.GeneralProblem.general_problem import GeneralProblem
from LinearProblem import LineWorldProblem
from GridWorldProblem import GridWorldProblem


class ExampleRun:
    @staticmethod
    def print_history(history):
        print("\nGreedy episode history:")
        for i, step in enumerate(history, start=1):
            print(
                f"Step {i}: "
                f"state={step['state']} | "
                f"action={step['action']} | "
                f"reward={step['reward']} | "
                f"next_state={step['next_state']} | "
                f"done={step['done']}"
            )

    @staticmethod
    def main():
        # Create the problem
        problem = LineWorldProblem(
            size=7,
            start_state=3,
            goal_state=6,
            bad_state=0,
            step_penalty=-0.01
        )

        problem2 = GridWorldProblem(
            rows=4,
            cols=4,
            start_state=(0, 0),
            goal_state=(3, 3),
            trap_states=[(1, 1), (2, 1)]
        )

        # Create the AI agent
        agent = TabularRLAgent(
            alpha=0.1,
            gamma=0.9,
            epsilon=0.3,
            epsilon_decay=0.995,
            min_epsilon=0.01
        )

        # Train with Q-learning
        rewardsLinear = agent.train_q_learning(
            problem=problem,
            episodes=1000,
            max_steps=30,
            verbose=True
        )

        rewardsGrid = agent.train_q_learning(
            problem=problem2,
            episodes=1000,
            max_steps=50,
            verbose=True
        )

        # For Monte Carlo instead, comment the Q-learning block above
        # and use this:
        #
        # rewards = agent.train_monte_carlo(
        #     problem=problem,
        #     episodes=1000,
        #     max_steps=30,
        #     first_visit=True,
        #     verbose=True
        # )

        # Run the learned policy with no exploration
        history, total_reward = agent.run_greedy_episode(problem2, max_steps=30)

        # Print results
        ExampleRun.print_history(history)
        print("\nTotal greedy reward:", round(total_reward, 3))
        print("Last 10 training rewards:", rewardsGrid[-10:])
        agent.print_q_table()

# def RunEpisodesa(agent ,numberOfEpisdoe , problem , max_steps):
#     for i in range(numberOfEpisdoe):
#         history, total_reward = agent.run_greedy_episode(problem, max_steps=30)
#         print(f"Run {i + 1}: total_reward={total_reward}")
#         print(history)

if __name__ == "__main__":
    ExampleRun.main()