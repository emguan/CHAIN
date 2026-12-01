# Adaptive CHAIN on MinAtar

Compute-efficient experiments evaluating adaptive beta against CHAIN-Auto (fixed beta, adaptive lambda) and unregularized Double DQN. The main experiments prioritize Breakout and longer training rather than broad environment coverage.

## Experiment plan

| Experiment | Steps/run | Seeds | Runs | Status |
|---|---:|---:|---:|---|
| Smoke test | 12k | 1 | 1 | Completed |
| Fixed beta smoke test | 30k | 1 | 1 | Completed |
| Adaptive beta smoke test | 30k | 1 | 1 | Completed |
| Fixed vs. adaptive beta | 300k | 3 | 6 | Core |
| Churn target sweep | 100k | 1 | 4 | Core |
| Beta learning rate sweep | 100k | 1 | 4 | Core |
| DDQN baseline | 300k | 3 | 3 | Core |
| Update frequency | 100k | 1 | 2 | Optional |
| Warmup | 100k | 1 | 2 | Optional |
| Beta bounds | 100k | 1 | 2 | Optional |
| EMA decay | 100k | 1 | 2 | Optional |
| Asterix generalization | 100k | 3 | 6 | Optional |
| Original fixed-lambda CHAIN | 300k | 3 | 3 | Optional |

Core remaining budget: 17 runs, 3.5M environment steps, approximately 5.4 hours at 180 effective steps/s. Runtime is an estimate, not a guarantee.

## 1. Setup

Local terminal (assuming the Colab CLI is installed):

```bash
colab new -s chain --gpu T4
colab ssh -s chain
```

Colab terminal:

```bash
cd /content
if [ ! -d CHAIN ]; then
    git clone https://github.com/emguan/CHAIN.git
else
    git -C CHAIN pull
fi
pip install -q minatar wandb numpy matplotlib tqdm
export WANDB_MODE=offline
nvidia-smi
python -m py_compile CHAIN/minatar/agents/double_dqn_chain_adaptive.py
python -m py_compile CHAIN/minatar/run_double_dqn_chain_adaptive.py
python CHAIN/minatar/run_double_dqn_chain_adaptive.py --help
```

Define this helper in each new shell. `--max-step` is in thousands of environment steps. All commands assume `/content` as the working directory.

```bash
run_chain() {
    python -u CHAIN/minatar/run_double_dqn_chain_adaptive.py \
        --gpu-no 0 --target_rel_loss_scale 0.05 \
        --is-save-data --invest "$@"
}
```

## 2–4. Completed smoke tests

No need to repeat unless the code changes.

```bash
# 2. Smoke test
run_chain --env breakout --seed 1 --max-step 12 \
    --eval-interval 2000 --beta-warmup 1000

# 3. Fixed beta
run_chain --env breakout --seed 1 --max-step 30 \
    --eval-interval 5000 --disable-adaptive-beta

# 4. Adaptive beta
run_chain --env breakout --seed 1 --max-step 30 \
    --eval-interval 5000 --beta-min 0.005 --beta-max 0.5 \
    --beta-lr 0.01 --beta-update-interval 100 \
    --beta-warmup 10000 --churn-ema-decay 0.99
```

## 5. Main comparison (300k)

Six runs; approximately 2h 47m. Compare fixed beta with automatic churn-target adaptation.

```bash
for SEED in 1 2 3; do
    run_chain --env breakout --seed "$SEED" --max-step 300 \
        --eval-interval 5000 --disable-adaptive-beta || break
    run_chain --env breakout --seed "$SEED" --max-step 300 \
        --eval-interval 5000 --beta-min 0.005 --beta-max 0.5 \
        --beta-lr 0.01 --beta-update-interval 100 \
        --beta-warmup 10000 --churn-ema-decay 0.99 || break
done
```

## 6. Churn target sensitivity (100k)

Four runs; approximately 37m. Targets correspond to greedy-action disagreement rates of 0.5%, 1%, 2%, and 5%. The preliminary automatic target was approximately 1.374%.

```bash
for TARGET in 0.005 0.01 0.02 0.05; do
    run_chain --env breakout --seed 1 --max-step 100 \
        --eval-interval 5000 --churn-target "$TARGET" || break
done
```

Reuse the first 100k steps of the main comparison only if the training schedule is independent of total run length.

## 7. Beta learning rate sensitivity (100k)

Four runs; approximately 37m. The default is 0.01.

```bash
for RATE in 0.001 0.01 0.05 0.1; do
    run_chain --env breakout --seed 1 --max-step 100 \
        --eval-interval 5000 --beta-lr "$RATE" || break
done
```

## 8. Double DQN baseline (300k)

Three runs; approximately 1h 23m. Verify supported flags and match training hyperparameters with the adaptive runner before launching.

```bash
python CHAIN/minatar/run_double_dqn.py --help
for SEED in 1 2 3; do
    python -u CHAIN/minatar/run_double_dqn.py \
        --env breakout --seed "$SEED" --gpu-no 0 \
        --max-step 300 --eval-interval 5000 --is-save-data || break
done

- The 300k horizon is shorter than the original paper; conclusions concern early/intermediate learning, not asymptotic performance.
- Single-seed sweeps are exploratory, not statistically conclusive.
- Match learning rate, replay capacity, epsilon schedule, target replacement interval and evaluation procedure across methods. This plan retains existing runner defaults rather than silently changing them to paper settings.
- Only the three smoke tests have been runtime-tested. Original baseline flags and hyperparameters require verification.
- The helper assumes the corrected scripts have been pushed to the fork. Longer experiments and optional configurations have not been executed here.
