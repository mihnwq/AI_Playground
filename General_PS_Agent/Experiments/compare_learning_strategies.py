import random
import matplotlib.pyplot as plt

from General_PS_Agent.Agent.agent import TabularRLAgent
from General_PS_Agent.Problem.wearhouse_delivery_problem import WarehouseDeliveryProblem


def moving_average(values, window=40):
    if not values:
        return []

    result = []
    for i in range(len(values)):
        left = max(0, i - window + 1)
        chunk = values[left:i + 1]
        result.append(sum(chunk) / len(chunk))
    return result


def build_problem(use_reward_shaping):
    """
    Create a fresh problem instance.
    """
    return WarehouseDeliveryProblem(
        rows=6,
        cols=6,
        start_state=(0, 0),
        pickup_state=(0, 5),
        dropoff_state=(5, 5),
        obstacle_states={(1, 1), (1, 2), (1, 3), (3, 2), (4, 2)},
        unsafe_states={(2, 4)},
        step_penalty=-0.02,
        wall_penalty=-0.10,
        pickup_bonus=0.50,
        delivery_reward=2.00,
        unsafe_penalty=-1.50,
        use_reward_shaping=use_reward_shaping,
        shaping_scale=0.15,
        shaping_gamma=0.90
    )


def evaluate_agent(agent, use_reward_shaping, eval_runs=30, max_steps=60):
    """
    Evaluate the learned policy.

    Returns:
        success_rate
        average_reward
    """
    successes = 0
    total_rewards = []

    for _ in range(eval_runs):
        problem = build_problem(use_reward_shaping=use_reward_shaping)
        history, total_reward = agent.run_greedy_episode(problem, max_steps=max_steps)
        total_rewards.append(total_reward)

        if history:
            final_state = history[-1]["next_state"]
            if final_state["position"] == problem.dropoff_state and final_state["has_package"]:
                successes += 1

    success_rate = successes / eval_runs
    average_reward = sum(total_rewards) / len(total_rewards) if total_rewards else 0.0
    return success_rate, average_reward


def run_experiment(name, algorithm, use_reward_shaping, episodes=1500, max_steps=60, seed=42):
    """
    Train one configuration and return its results.
    """
    random.seed(seed)

    problem = build_problem(use_reward_shaping=use_reward_shaping)

    agent = TabularRLAgent(
        alpha=0.1,
        gamma=0.9,
        epsilon=0.35,
        epsilon_decay=0.995,
        min_epsilon=0.02
    )

    if algorithm == "q_learning":
        rewards = agent.train_q_learning(
            problem=problem,
            episodes=episodes,
            max_steps=max_steps,
            verbose=True
        )
    elif algorithm == "monte_carlo":
        rewards = agent.train_monte_carlo(
            problem=problem,
            episodes=episodes,
            max_steps=max_steps,
            first_visit=True,
            verbose=True
        )
    else:
        raise ValueError("algorithm must be 'q_learning' or 'monte_carlo'")

    success_rate, average_reward = evaluate_agent(
        agent=agent,
        use_reward_shaping=use_reward_shaping,
        eval_runs=30,
        max_steps=max_steps
    )

    return {
        "name": name,
        "algorithm": algorithm,
        "use_reward_shaping": use_reward_shaping,
        "agent": agent,
        "rewards": rewards,
        "success_rate": success_rate,
        "average_reward": average_reward,
    }


def plot_reward_curves(results):
    """
    Plot learning curves for all experiment settings.
    """
    plt.figure(figsize=(11, 6))

    for item in results:
        smoothed = moving_average(item["rewards"], window=40)
        plt.plot(smoothed, linewidth=2, label=item["name"])

    plt.title("Learning Curves Comparison")
    plt.xlabel("Episode")
    plt.ylabel("Smoothed Reward")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_summary_bars(results):
    """
    Plot success rate and average reward as bars.
    """
    names = [item["name"] for item in results]
    success_rates = [item["success_rate"] for item in results]
    avg_rewards = [item["average_reward"] for item in results]

    plt.figure(figsize=(11, 5))
    plt.bar(names, success_rates)
    plt.title("Success Rate Comparison")
    plt.ylabel("Success Rate")
    plt.ylim(0, 1.0)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(11, 5))
    plt.bar(names, avg_rewards)
    plt.title("Average Greedy Reward Comparison")
    plt.ylabel("Average Reward")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()


def print_summary(results):
    """
    Print a clean text summary.
    """
    print("\nExperiment Summary")
    print("==================")

    for item in results:
        print(f"\nName: {item['name']}")
        print(f"Algorithm: {item['algorithm']}")
        print(f"Reward shaping: {item['use_reward_shaping']}")
        print(f"Success rate: {item['success_rate']:.2%}")
        print(f"Average greedy reward: {item['average_reward']:.3f}")


if __name__ == "__main__":
    experiments = [
        {
            "name": "Q-learning | no shaping",
            "algorithm": "q_learning",
            "use_reward_shaping": False,
            "seed": 101
        },
        {
            "name": "Q-learning | shaping",
            "algorithm": "q_learning",
            "use_reward_shaping": True,
            "seed": 102
        },
        {
            "name": "Monte Carlo | no shaping",
            "algorithm": "monte_carlo",
            "use_reward_shaping": False,
            "seed": 103
        },
        {
            "name": "Monte Carlo | shaping",
            "algorithm": "monte_carlo",
            "use_reward_shaping": True,
            "seed": 104
        },
    ]

    results = []

    for exp in experiments:
        print("\n" + "=" * 70)
        print(f"Running: {exp['name']}")
        print("=" * 70)

        result = run_experiment(
            name=exp["name"],
            algorithm=exp["algorithm"],
            use_reward_shaping=exp["use_reward_shaping"],
            episodes=1500,
            max_steps=60,
            seed=exp["seed"]
        )
        results.append(result)

    print_summary(results)
    plot_reward_curves(results)
    plot_summary_bars(results)