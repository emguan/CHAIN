
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

RESULTS_DIR = Path("./results")
FIGURES_DIR = Path("./figures")
FIGURES_DIR.mkdir(exist_ok=True)

MAIN_STEPS = 300_000
SWEEP_STEPS = 100_000
BASE_LR = 0.01

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.figsize": (7, 4.5),
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
})

COLORS = {
    "Vanilla DDQN": "#777777",
    "CHAIN (Auto)": "#377eb8",
    "Adaptive CHAIN": "#e66101",
}

METHODS = list(COLORS.keys())

main_runs = {method: {} for method in METHODS}
target_runs = {}
lr_runs = {}


# ============================================================
# Load and classify experiments
# ============================================================

def load_run(path):
    with np.load(path, allow_pickle=True) as data:
        return {key: data[key] for key in data.files}


def insert_run(group, key, run, path):
    if key in group:
        raise ValueError(
            f"Duplicate experiment: {key}\n"
            f"Check file: {path}"
        )
    group[key] = run


for path in sorted(RESULTS_DIR.rglob("*.npz")):

    run = load_run(path)

    if "config" not in run:
        continue

    if "evaluation_steps" not in run:
        # Exclude original scalar-only DDQN archives.
        continue

    config = run["config"].item()

    if config.get("env") != "breakout":
        continue

    steps = run["evaluation_steps"]

    if len(steps) == 0:
        continue

    final_step = int(steps[-1])
    seed = config.get("seed")
    beta_lr = config.get("beta_lr")
    target = config.get("churn_target")

    if (
        path.name.startswith("vanilla_ddqn")
        or path.name.startswith("double_dqn")
    ):
        method = "Vanilla DDQN"

    elif config.get("disable_adaptive_beta"):
        method = "CHAIN (Auto)"

    else:
        method = "Adaptive CHAIN"

    run["source_file"] = str(path)

    # Main experiments: 300k steps
    if final_step == MAIN_STEPS:

        if seed not in (1, 2, 3):
            continue

        if method == "Adaptive CHAIN":
            if target is not None or beta_lr != BASE_LR:
                continue

        insert_run(main_runs[method], seed, run, path)

    # Sensitivity experiments: 100k steps
    elif (
        final_step == SWEEP_STEPS
        and method == "Adaptive CHAIN"
        and seed == 1
    ):

        if target is not None and beta_lr == BASE_LR:
            insert_run(target_runs, target, run, path)

        elif target is None:
            insert_run(lr_runs, beta_lr, run, path)


# ============================================================
# Verify loaded experiments
# ============================================================

print("\nMAIN EXPERIMENTS")

for method, runs in main_runs.items():
    print(f"{method}: seeds {sorted(runs)}")

    if set(runs) != {1, 2, 3}:
        raise ValueError(f"Missing seeds for {method}")

print("\nCHURN TARGET SWEEP:", sorted(target_runs))
print("BETA LR SWEEP:", sorted(lr_runs))

if set(target_runs) != {0.005, 0.01, 0.02, 0.05}:
    raise ValueError("Missing churn target experiments")

if set(lr_runs) != {0.001, 0.005, 0.01, 0.05}:
    raise ValueError("Missing beta LR experiments")


# ============================================================
# Plotting utilities
# ============================================================

def save_figure(fig, name):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{name}.png",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    plt.close(fig)
    print(f"Saved: {name}")


def moving_average(y, window=20):

    y = np.asarray(y, dtype=float)

    if window <= 1 or len(y) < window:
        return y

    # Trailing moving average, preserving array length.
    result = np.empty_like(y)

    for i in range(len(y)):
        result[i] = np.mean(
            y[max(0, i - window + 1):i + 1]
        )

    return result


def plot_mean_std(
    ax,
    runs,
    x_key,
    y_key,
    label,
    color,
    smooth=1,
    scale=1.0
):

    ordered_runs = [
        runs[seed] for seed in sorted(runs)
    ]

    x = ordered_runs[0][x_key]

    for run in ordered_runs:
        if not np.array_equal(x, run[x_key]):
            raise ValueError(
                f"Different step grids for {label}"
            )

    values = np.stack([
        moving_average(run[y_key], smooth) * scale
        for run in ordered_runs
    ])

    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1)

    ax.plot(
        x / 1000,
        mean,
        label=label,
        color=color,
        linewidth=1.8
    )

    ax.fill_between(
        x / 1000,
        mean - std,
        mean + std,
        color=color,
        alpha=0.16
    )


def post_warmup_mask(run):

    config = run["config"].item()
    warmup = config.get("beta_warmup", 0)

    # Beta warmup is assumed to count gradient updates.
    return run["regularization_updates"] > warmup


# ============================================================
# Figure 1: Main learning curves
# ============================================================

fig, ax = plt.subplots()

for method in METHODS:

    plot_mean_std(
        ax,
        main_runs[method],
        "evaluation_steps",
        "eval_return",
        method,
        COLORS[method]
    )

ax.set_xlabel("Environment Steps (Thousands)")
ax.set_ylabel("Mean Evaluation Return")
ax.set_title("Learning Performance on MinAtar Breakout")
ax.legend()
ax.set_xlim(0, 300)

save_figure(fig, "01_learning_curves")


# ============================================================
# Figure 2: Late-training performance
# ============================================================

fig, ax = plt.subplots()

means = []
stds = []

for method in METHODS:

    scores = [
        run["eval_return"][-10:].mean()
        for run in main_runs[method].values()
    ]

    means.append(np.mean(scores))
    stds.append(np.std(scores, ddof=1))

x = np.arange(len(METHODS))

ax.bar(
    x,
    means,
    yerr=stds,
    capsize=5,
    color=[COLORS[m] for m in METHODS],
    alpha=0.8,
    width=0.6
)

# Show individual seeds.
for i, method in enumerate(METHODS):

    scores = [
        main_runs[method][seed]["eval_return"][-10:].mean()
        for seed in (1, 2, 3)
    ]

    ax.scatter(
        i + np.array([-0.12, 0, 0.12]),
        scores,
        color="black",
        s=25,
        zorder=5
    )

ax.set_xticks(x)
ax.set_xticklabels(METHODS)
ax.set_ylabel("Mean Return (Last 10 Evaluations)")
ax.set_title("Late-Training Performance")

save_figure(fig, "02_late_training_performance")


# ============================================================
# Figure 3: Policy churn
# ============================================================

fig, ax = plt.subplots()

for method in ["CHAIN (Auto)", "Adaptive CHAIN"]:

    plot_mean_std(
        ax,
        main_runs[method],
        "regularization_steps",
        "churn",
        method,
        COLORS[method],
        smooth=20,
        scale=100
    )

ax.set_xlabel("Environment Steps (Thousands)")
ax.set_ylabel("Policy Churn (%)")
ax.set_title("Policy Churn During Training")
ax.legend()

save_figure(fig, "03_policy_churn")


# ============================================================
# Figure 4: Beta evolution
# ============================================================

fig, ax = plt.subplots()

for method in ["CHAIN (Auto)", "Adaptive CHAIN"]:

    plot_mean_std(
        ax,
        main_runs[method],
        "regularization_steps",
        "beta",
        method,
        COLORS[method]
    )

ax.set_xlabel("Environment Steps (Thousands)")
ax.set_ylabel(r"Relative Loss Scale $\beta$")
ax.set_title(r"Evolution of $\beta$")
ax.legend()

save_figure(fig, "04_beta_evolution")


# ============================================================
# Figure 5: Lambda evolution
# ============================================================

fig, ax = plt.subplots()

for method in ["CHAIN (Auto)", "Adaptive CHAIN"]:

    plot_mean_std(
        ax,
        main_runs[method],
        "regularization_steps",
        "reg_lambda",
        method,
        COLORS[method],
        smooth=20
    )

ax.set_xlabel("Environment Steps (Thousands)")
ax.set_ylabel(r"Regularization Coefficient $\lambda_Q$")
ax.set_title("Automatic Regularization Strength")
ax.legend()

save_figure(fig, "05_lambda_evolution")


# ============================================================
# Figure 6: Churn target sensitivity
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

colors = plt.cm.viridis(
    np.linspace(0.15, 0.85, len(target_runs))
)

for color, target in zip(colors, sorted(target_runs)):

    run = target_runs[target]

    eval_x = run["evaluation_steps"] / 1000
    reg_x = run["regularization_steps"] / 1000

    label = f"Target = {target:g}"

    axes[0].plot(
        eval_x,
        run["eval_return"],
        color=color,
        label=label
    )

    axes[1].plot(
        reg_x,
        moving_average(run["churn"], 20) * 100,
        color=color
    )

    axes[1].axhline(
        target * 100,
        color=color,
        linestyle=":",
        alpha=0.6
    )

    axes[2].plot(
        reg_x,
        run["beta"],
        color=color
    )

axes[0].set_title("(a) Learning Performance")
axes[0].set_ylabel("Evaluation Return")

axes[1].set_title("(b) Policy Churn")
axes[1].set_ylabel("Policy Churn (%)")

axes[2].set_title(r"(c) Adaptive $\beta$")
axes[2].set_ylabel(r"$\beta$")

for ax in axes:
    ax.set_xlabel("Environment Steps (Thousands)")

axes[0].legend()

save_figure(fig, "06_churn_target_sensitivity")


# ============================================================
# Figure 7: Beta learning rate sensitivity
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

colors = plt.cm.plasma(
    np.linspace(0.15, 0.85, len(lr_runs))
)

for color, lr in zip(colors, sorted(lr_runs)):

    run = lr_runs[lr]

    eval_x = run["evaluation_steps"] / 1000
    reg_x = run["regularization_steps"] / 1000

    label = rf"$\eta_\beta={lr:g}$"

    axes[0].plot(
        eval_x,
        run["eval_return"],
        color=color,
        label=label
    )

    axes[1].plot(
        reg_x,
        moving_average(run["churn"], 20) * 100,
        color=color
    )

    axes[2].plot(
        reg_x,
        run["beta"],
        color=color
    )

axes[0].set_title("(a) Learning Performance")
axes[0].set_ylabel("Evaluation Return")

axes[1].set_title("(b) Policy Churn")
axes[1].set_ylabel("Policy Churn (%)")

axes[2].set_title(r"(c) Adaptive $\beta$")
axes[2].set_ylabel(r"$\beta$")

for ax in axes:
    ax.set_xlabel("Environment Steps (Thousands)")

axes[0].legend()

save_figure(fig, "07_beta_lr_sensitivity")


# ============================================================
# Figure 8: Target vs. observed churn
# ============================================================

targets = np.array(sorted(target_runs))

observed = []
tracking_errors = []
final_betas = []
late_returns = []

for target in targets:

    run = target_runs[target]
    mask = post_warmup_mask(run)

    churn = run["churn"][mask]

    observed.append(churn.mean())

    tracking_errors.append(
        np.mean(np.abs(churn - target))
    )

    final_betas.append(run["beta"][-1])

    late_returns.append(
        run["eval_return"][-10:].mean()
    )

observed = np.asarray(observed)

fig, ax = plt.subplots()

ax.plot(
    targets * 100,
    observed * 100,
    marker="o",
    linewidth=2,
    color=COLORS["Adaptive CHAIN"],
    label="Observed Churn"
)

ax.plot(
    targets * 100,
    targets * 100,
    linestyle="--",
    color="gray",
    label="Perfect Tracking"
)

ax.set_xlabel("Target Churn (%)")
ax.set_ylabel("Mean Post-Warmup Churn (%)")
ax.set_title("Churn Target Tracking")
ax.legend()

save_figure(fig, "08_target_tracking")


# ============================================================
# Figure 9: Churn-performance tradeoff
# ============================================================

fig, ax = plt.subplots()

ax.plot(
    observed * 100,
    late_returns,
    marker="o",
    linewidth=1.5,
    color=COLORS["Adaptive CHAIN"]
)

for target, churn, score in zip(
    targets, observed, late_returns
):

    ax.annotate(
        f"Target={target:g}",
        (churn * 100, score),
        xytext=(6, 7),
        textcoords="offset points",
        fontsize=9
    )

ax.set_xlabel("Mean Post-Warmup Churn (%)")
ax.set_ylabel("Mean Return (Last 10 Evaluations)")
ax.set_title("Policy Churn–Performance Tradeoff")

save_figure(fig, "09_churn_performance_tradeoff")


# ============================================================
# Figure 10: Target vs. final beta
# ============================================================

fig, ax = plt.subplots()

ax.plot(
    targets * 100,
    final_betas,
    marker="o",
    linewidth=2,
    color=COLORS["Adaptive CHAIN"]
)

ax.axhline(
    0.005,
    linestyle=":",
    color="gray",
    label=r"$\beta_{\min}$"
)

ax.axhline(
    0.05,
    linestyle="--",
    color=COLORS["CHAIN (Auto)"],
    label=r"Initial $\beta$"
)

ax.set_xlabel("Target Churn (%)")
ax.set_ylabel(r"Final $\beta$")
ax.set_title("Controller Response to Churn Target")
ax.legend()

save_figure(fig, "10_target_vs_beta")


# ============================================================
# Summary statistics
# ============================================================

print("\n" + "=" * 65)
print("MAIN EXPERIMENT RESULTS")
print("=" * 65)

for method in METHODS:

    runs = main_runs[method]

    final_returns = []
    late_scores = []
    aucs = []
    mean_churns = []

    for seed, run in sorted(runs.items()):

        returns = run["eval_return"]
        steps = run["evaluation_steps"]

        final_returns.append(returns[-1])
        late_scores.append(returns[-10:].mean())

        auc = np.trapezoid(
            returns, steps
        ) / (steps[-1] - steps[0])

        aucs.append(auc)

        if "churn" in run:
            mask = post_warmup_mask(run)
            mean_churns.append(
                run["churn"][mask].mean()
            )

    print(f"\n{method}")

    for name, values in [
        ("Final return", final_returns),
        ("Last 10 mean", late_scores),
        ("Normalized AUC", aucs),
    ]:

        print(
            f"  {name}: "
            f"{np.mean(values):.4f} "
            f"+/- {np.std(values, ddof=1):.4f}"
        )

    if mean_churns:

        print(
            f"  Post-warmup churn: "
            f"{np.mean(mean_churns):.6f} "
            f"+/- {np.std(mean_churns, ddof=1):.6f}"
        )


print("\n" + "=" * 65)
print("CHURN TARGET SENSITIVITY")
print("=" * 65)

for target, churn, error, beta, score in zip(
    targets,
    observed,
    tracking_errors,
    final_betas,
    late_returns
):

    print(
        f"Target={target:.3f} | "
        f"Churn={churn:.5f} | "
        f"MAE={error:.5f} | "
        f"Final beta={beta:.5f} | "
        f"Return={score:.3f}"
    )

print("\nAll figures saved to:", FIGURES_DIR)
