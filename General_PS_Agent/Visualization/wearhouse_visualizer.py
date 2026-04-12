import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.colors import ListedColormap

from General_PS_Agent.Agent.agent import TabularRLAgent
from General_PS_Agent.Problem.wearhouse_delivery_problem import WarehouseDeliveryProblem


class WarehouseVisualizer:
    """
    Small visualization helper for the warehouse problem.

    It can:
        - plot training rewards
        - animate one greedy run after training
    """

    # Grid cell codes
    EMPTY = 0
    OBSTACLE = 1
    UNSAFE = 2
    PICKUP = 3
    DROPOFF = 4
    AGENT = 5

    @staticmethod
    def moving_average(values, window=25):
        if not values:
            return []

        result = []
        for i in range(len(values)):
            left = max(0, i - window + 1)
            chunk = values[left:i + 1]
            result.append(sum(chunk) / len(chunk))
        return result

    @staticmethod
    def build_grid(problem, state):
        """
        Build a numeric grid that matplotlib can display.
        """
        grid = [[WarehouseVisualizer.EMPTY for _ in range(problem.cols)] for _ in range(problem.rows)]

        for r, c in problem.obstacle_states:
            grid[r][c] = WarehouseVisualizer.OBSTACLE

        for r, c in problem.unsafe_states:
            grid[r][c] = WarehouseVisualizer.UNSAFE

        pr, pc = problem.pickup_state
        dr, dc = problem.dropoff_state

        grid[pr][pc] = WarehouseVisualizer.PICKUP
        grid[dr][dc] = WarehouseVisualizer.DROPOFF

        ar, ac = state["position"]
        grid[ar][ac] = WarehouseVisualizer.AGENT

        return grid

    @staticmethod
    def plot_training_rewards(rewards, title="Training Rewards", window=25):
        """
        Plot raw rewards and moving average.
        """
        smoothed = WarehouseVisualizer.moving_average(rewards, window=window)

        plt.figure(figsize=(10, 5))
        plt.plot(rewards, alpha=0.35, label="Episode reward")
        plt.plot(smoothed, linewidth=2, label=f"Moving average ({window})")
        plt.title(title)
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    @staticmethod
    def animate_greedy_run(problem, agent, max_steps=60, interval_ms=700):
        """
        Animate the greedy policy after training.
        """
        history, total_reward = agent.run_greedy_episode(problem, max_steps=max_steps)

        if not history:
            print("No history to animate.")
            return

        frames = [history[0]["state"]] + [step["next_state"] for step in history]

        cmap = ListedColormap([
            "white",      # EMPTY
            "black",      # OBSTACLE
            "red",        # UNSAFE
            "gold",       # PICKUP
            "limegreen",  # DROPOFF
            "royalblue"   # AGENT
        ])

        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xticks(range(problem.cols))
        ax.set_yticks(range(problem.rows))
        ax.set_xticklabels(range(problem.cols))
        ax.set_yticklabels(range(problem.rows))
        ax.grid(True)

        first_grid = WarehouseVisualizer.build_grid(problem, frames[0])
        image = ax.imshow(first_grid, cmap=cmap, vmin=0, vmax=5)

        def update(frame_index):
            state = frames[frame_index]
            grid = WarehouseVisualizer.build_grid(problem, state)
            image.set_data(grid)

            carrying_text = "YES" if state["has_package"] else "NO"
            ax.set_title(
                f"Warehouse Delivery - Step {frame_index}/{len(frames) - 1}\n"
                f"Position={state['position']} | Carrying package={carrying_text}"
            )

            return [image]

        anim = FuncAnimation(
            fig,
            update,
            frames=len(frames),
            interval=interval_ms,
            blit=False,
            repeat=False
        )

        print("\nGreedy run summary")
        print("------------------")
        print(f"Steps taken: {len(history)}")
        print(f"Total reward: {total_reward:.3f}")
        print(f"Final state: {history[-1]['next_state']}")

        plt.tight_layout()
        plt.show()

        return anim


if __name__ == "__main__":
    # Train one agent and visualize it
    problem = WarehouseDeliveryProblem(use_reward_shaping=True)

    agent = TabularRLAgent(
        alpha=0.1,
        gamma=0.9,
        epsilon=0.35,
        epsilon_decay=0.995,
        min_epsilon=0.02
    )

    rewards = agent.train_q_learning(
        problem=problem,
        episodes=1500,
        max_steps=60,
        verbose=True
    )

    WarehouseVisualizer.plot_training_rewards(
        rewards,
        title="Q-learning on WarehouseDeliveryProblem (with reward shaping)",
        window=40
    )

    WarehouseVisualizer.animate_greedy_run(
        problem=problem,
        agent=agent,
        max_steps=60,
        interval_ms=700
    )