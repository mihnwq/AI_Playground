from General_PS_Agent.GeneralProblem.general_problem import GeneralProblem


class GridWorldProblem(GeneralProblem):
    """
    Example problem using GeneralProblem.

    World:
        a 2D grid of size rows x cols

    State:
        (row, col)

    Actions:
        "UP", "DOWN", "LEFT", "RIGHT"

    Goal:
        reach goal_state  -> reward +1
        reach a trap      -> reward -1
        normal move       -> step_penalty
        hit wall/outside  -> wall_penalty and stay in place
    """

    def __init__(
        self,
        rows=4,
        cols=4,
        start_state=(0, 0),
        goal_state=(3, 3),
        trap_states=None,
        step_penalty=-0.01,
        wall_penalty=-0.05
    ):
        self.rows = rows
        self.cols = cols
        self.start_state = start_state
        self.goal_state = goal_state
        self.trap_states = trap_states if trap_states is not None else [(1, 1), (2, 1)]
        self.step_penalty = step_penalty
        self.wall_penalty = wall_penalty

        super().__init__(
            initial_state=start_state,
            actions_fn=self._actions_fn,
            step_fn=self._step_fn,
            reset_fn=self._reset_fn
        )

    def _reset_fn(self):
        return self.start_state

    def _actions_fn(self, state):
        return ["UP", "DOWN", "LEFT", "RIGHT"]

    def _step_fn(self, state, action):
        row, col = state
        goal_row, goal_col = self.goal_state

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

        # If outside grid, stay in place and apply wall penalty
        if not (0 <= next_row < self.rows and 0 <= next_col < self.cols):
            return (row, col), self.wall_penalty, False

        next_state = (next_row, next_col)

        if next_state == self.goal_state:
            return next_state, 1.0, True

        if next_state in self.trap_states:
            return next_state, -1.0, True

        # Manhattan distance = |r1-r2| + |c1-c2|
        old_distance = abs(row - goal_row) + abs(col - goal_col)
        new_distance = abs(next_row - goal_row) + abs(next_col - goal_col)

        # If we got closer, reward is positive.
        # If we got farther, reward is negative.
        reward = (old_distance - new_distance) * 0.1

        # Optional small step penalty so the agent still prefers shorter paths.
        reward += self.step_penalty

        return next_state, reward, False