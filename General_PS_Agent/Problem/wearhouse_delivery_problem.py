from General_PS_Agent.GeneralProblem.general_problem import GeneralProblem


class WarehouseDeliveryProblem(GeneralProblem):
    """
    A more hackathon-worthy example problem.

    Story:
        A warehouse robot must:
        1) move to the pickup point
        2) pick up a package
        3) deliver it to the dropoff point
        while avoiding blocked cells and unsafe cells

    State:
        {
            "position": (row, col),
            "has_package": bool
        }

    Actions:
        "UP", "DOWN", "LEFT", "RIGHT"

    Rewards:
        - step_penalty for normal movement
        - wall_penalty for trying to move into a wall or obstacle
        - pickup_bonus when the robot reaches the pickup point
        - delivery_reward when the robot reaches the dropoff point with the package
        - unsafe_penalty if the robot steps on an unsafe cell (episode ends)

    Optional:
        reward shaping based on a heuristic (distance to current target)
        This makes learning faster and is useful for comparison experiments.
    """

    def __init__(
        self,
        rows=6,
        cols=6,
        start_state=(0, 0),
        pickup_state=(0, 5),
        dropoff_state=(4, 1),
        obstacle_states=None,
        unsafe_states=None,
        step_penalty=-0.02,
        wall_penalty=-0.10,
        pickup_bonus=0.50,
        delivery_reward=2.00,
        unsafe_penalty=-1.50,
        use_reward_shaping=True,
        shaping_scale=0.15,
        shaping_gamma=0.90
    ):
        self.rows = rows
        self.cols = cols

        self.start_state = start_state
        self.pickup_state = pickup_state
        self.dropoff_state = dropoff_state

        self.obstacle_states = set(obstacle_states or {
            (1, 1), (1, 2), (1, 3),
            (3, 2), (4, 2)
        })

        self.unsafe_states = set(unsafe_states or {
            (2, 4)
        })

        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty
        self.pickup_bonus = pickup_bonus
        self.delivery_reward = delivery_reward
        self.unsafe_penalty = unsafe_penalty

        self.use_reward_shaping = use_reward_shaping
        self.shaping_scale = shaping_scale
        self.shaping_gamma = shaping_gamma

        super().__init__(
            initial_state={
                "position": self.start_state,
                "has_package": False
            },
            actions_fn=self._actions_fn,
            step_fn=self._step_fn,
            reset_fn=self._reset_fn
        )

    def _reset_fn(self):
        return {
            "position": self.start_state,
            "has_package": False
        }

    def _actions_fn(self, state):
        return ["UP", "DOWN", "LEFT", "RIGHT"]

    def _is_inside_grid(self, position):
        row, col = position
        return 0 <= row < self.rows and 0 <= col < self.cols

    def _heuristic(self, state):
        """
        Heuristic:
            distance to the current target

        If the robot does not have the package yet:
            target = pickup_state
        Otherwise:
            target = dropoff_state

        We use Manhattan distance:
            |r1-r2| + |c1-c2|
        """
        row, col = state["position"]

        if state["has_package"]:
            target_row, target_col = self.dropoff_state
        else:
            target_row, target_col = self.pickup_state

        return abs(row - target_row) + abs(col - target_col)

    def _potential(self, state):
        """
        Potential for reward shaping.

        Lower heuristic distance should look better,
        so we use negative distance as potential.
        """
        return -self._heuristic(state)

    def _step_fn(self, state, action):
        row, col = state["position"]
        has_package = state["has_package"]

        next_row, next_col = row, col

        if action == "UP":
            next_row -= 1
        elif action == "DOWN":
            next_row += 1
        elif action == "LEFT":
            next_col -= 1
        elif action == "RIGHT":
            next_col += 1
        else:
            raise ValueError("Action must be 'UP', 'DOWN', 'LEFT', or 'RIGHT'")

        proposed_position = (next_row, next_col)

        # If the robot tries to leave the grid or enter an obstacle,
        # it stays in place and gets a penalty.
        if (not self._is_inside_grid(proposed_position)) or (proposed_position in self.obstacle_states):
            next_state = {
                "position": (row, col),
                "has_package": has_package
            }
            reward = self.wall_penalty
            done = False

            if self.use_reward_shaping:
                reward += self.shaping_scale * (
                    self.shaping_gamma * self._potential(next_state) - self._potential(state)
                )

            return next_state, reward, done

        # Valid movement
        next_position = proposed_position
        reward = self.step_penalty
        done = False

        # Unsafe cell: fail immediately
        if next_position in self.unsafe_states:
            next_state = {
                "position": next_position,
                "has_package": has_package
            }
            reward += self.unsafe_penalty
            done = True

            if self.use_reward_shaping:
                reward += self.shaping_scale * (
                    self.shaping_gamma * self._potential(next_state) - self._potential(state)
                )

            return next_state, reward, done

        # Pick up package
        if next_position == self.pickup_state and not has_package:
            has_package = True
            reward += self.pickup_bonus

        # Deliver package
        if next_position == self.dropoff_state and has_package:
            next_state = {
                "position": next_position,
                "has_package": has_package
            }
            reward += self.delivery_reward
            done = True

            if self.use_reward_shaping:
                reward += self.shaping_scale * (
                    self.shaping_gamma * self._potential(next_state) - self._potential(state)
                )

            return next_state, reward, done

        # Normal transition
        next_state = {
            "position": next_position,
            "has_package": has_package
        }

        if self.use_reward_shaping:
            reward += self.shaping_scale * (
                self.shaping_gamma * self._potential(next_state) - self._potential(state)
            )

        return next_state, reward, done