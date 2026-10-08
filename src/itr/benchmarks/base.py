class StepResult(dict):
    pass


class BaseEnv:
    name = "base"
    step_limit = 50

    def reset(self, episode_id):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError

    def admissible_actions(self):
        raise NotImplementedError

    def ground_truth_facts(self):
        return {}

    def action_type(self, action):
        return "other"

    def close(self):
        pass
