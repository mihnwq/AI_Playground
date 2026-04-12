import copy


class GeneralProblem:
    """
    General reusable problem wrapper.

    You create a problem by passing:
        - initial_state
        - actions_fn(state) -> list of valid actions
        - step_fn(state, action) -> (next_state, reward, done)

    Optional:
        - reset_fn() -> initial state for a new episode
        - state_key_fn(state) -> custom state-to-key converter
    """

    def __init__(
        self,
        initial_state,
        actions_fn,
        step_fn,
        reset_fn=None,
        state_key_fn=None
    ):
        self.initial_state = copy.deepcopy(initial_state)
        self.actions_fn = actions_fn
        self.step_fn = step_fn
        self.reset_fn = reset_fn
        self.state_key_fn = state_key_fn
        self.state = None

    @staticmethod
    def freeze_state(value):
        """
        Convert a state into a hashable form so it can be used as a dictionary key.
        """
        if isinstance(value, dict):
            return tuple(sorted((k, GeneralProblem.freeze_state(v)) for k, v in value.items()))
        if isinstance(value, list):
            return tuple(GeneralProblem.freeze_state(v) for v in value)
        if isinstance(value, tuple):
            return tuple(GeneralProblem.freeze_state(v) for v in value)
        return value

    def state_to_key(self, state):
        """
        Convert state into a Q-table key.
        """
        if self.state_key_fn is not None:
            return self.state_key_fn(state)
        return self.freeze_state(state)

    def reset(self):
        """
        Start a new episode and return the initial state.
        """
        if self.reset_fn is not None:
            self.state = self.reset_fn()
        else:
            self.state = copy.deepcopy(self.initial_state)

        return copy.deepcopy(self.state)

    def get_actions(self, state):
        """
        Return valid actions for the given state.
        """
        return self.actions_fn(copy.deepcopy(state))

    def step(self, action):
        """
        Apply one action and update the problem state.
        Returns (next_state, reward, done).
        """
        next_state, reward, done = self.step_fn(copy.deepcopy(self.state), action)
        self.state = copy.deepcopy(next_state)
        return copy.deepcopy(next_state), reward, done