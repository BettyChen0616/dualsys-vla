"""Sparse terminal reward, matching the strict evaluation contract."""


def trajectory_reward(result):
    if result.get("valid") is not True:
        raise ValueError("infrastructure failures are not policy failures")
    return float(result.get("success_at_stop") is True)


def group_statistics(results, n=4):
    if len(results) != n or any(r.get("valid") is not True for r in results):
        return {"category": "incomplete", "successes": None, "pass_at_k": None}
    successes = sum(trajectory_reward(r) for r in results)
    return {"category": "mixed" if 0 < successes < n else "all_success" if successes == n else "all_failure",
            "successes": int(successes), "success_fraction": successes / n,
            "pass_at_k": int(successes > 0)}


def group_advantages(rewards, epsilon=1e-6):
    """Population-normalized episode advantage, then broadcast to its decisions."""
    if len(rewards) < 2:
        raise ValueError("GRPO needs at least two trajectories per group")
    mean = sum(rewards) / len(rewards)
    variance = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return [(r - mean) / (variance ** .5 + epsilon) for r in rewards]
