from General_PS_Agent.GeneralProblem.general_problem import GeneralProblem

class LineWorldProblem(GeneralProblem):
    """
    Example problem using GeneralProblem.

    World:
        positions 0 ... size-1

    Actions:
        "LEFT", "RIGHT"

    Goal:
        reach goal_state -> reward +1
        reach bad_state  -> reward -1
        each normal move -> step_penalty
    """

    def __init__(self, size=7, start_state=3, goal_state=6, bad_state=0, step_penalty=-0.01):
        self.size = size
        self.start_state = start_state
        self.goal_state = goal_state
        self.bad_state = bad_state
        self.step_penalty = step_penalty

        super().__init__(
            initial_state=start_state,
            actions_fn=self._actions_fn,
            step_fn=self._step_fn,
            reset_fn=self._reset_fn
        )

    def _reset_fn(self):
        return self.start_state

    def _actions_fn(self, state):
        return ["LEFT", "RIGHT"]

    def _step_fn(self, state, action):
        if action == "LEFT":
            next_state = max(0, state - 1)
        elif action == "RIGHT":
            next_state = min(self.size - 1, state + 1)
        else:
            raise ValueError("Action must be 'LEFT' or 'RIGHT'")

        if next_state == self.goal_state:
            return next_state, 1.0, True

        if next_state == self.bad_state:
            return next_state, -1.0, True

        return next_state, self.step_penalty, False
