def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    return [
        float(
            max(
                reward + gamma * sum(p * v for p, v in zip(action_probs, values))
                for action_probs, reward in zip(state_transitions, state_rewards)
            )
        )
        for state_transitions, state_rewards in zip(transitions, rewards)
    ]