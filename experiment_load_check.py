
import numpy as np
from pathlib import Path

for path in sorted(Path("./results").rglob("*.npz")):
    with np.load(path, allow_pickle=True) as data:

        config = (
            data["config"].item()
            if "config" in data.files
            else {}
        )

        print(f"\n{path.name}")

        # Determine method
        if path.name.startswith("double_dqn"):
            method = "Vanilla DDQN"
        elif config.get("disable_adaptive_beta"):
            method = "CHAIN (Auto)"
        else:
            method = "Adaptive CHAIN"

        print("  Method:", method)
        print("  Seed:", config.get("seed"))

        if "eval_return" not in data.files:
            print("  Available keys:", data.files)
            continue

        returns = data["eval_return"]

        # Handle different evaluation schemas
        if "evaluation_steps" in data.files:
            steps = data["evaluation_steps"]
        else:
            interval = config.get("eval_interval")

            if interval is not None:
                steps = np.arange(len(returns)) * interval
                print("  Evaluation steps inferred")
            else:
                steps = None

        print("  Configured max steps:", config.get("max_step"))
        print("  Evaluations:", len(returns))

        if steps is not None and len(steps):
            print("  Final step:", steps[-1])

        print("  Beta LR:", config.get("beta_lr"))
        print("  Churn target:", config.get("churn_target"))

        if len(returns):
            print("  Final return:", returns[-1])
            print("  Last 10 mean:", returns[-10:].mean())

        if "beta" in data.files:
            beta = data["beta"]
            if beta.size:
                print("  Beta min:", beta.min())
                print("  Beta max:", beta.max())
                print("  Final beta:", beta[-1])

        if "churn" in data.files:
            print("  Mean churn:", np.mean(data["churn"]))
