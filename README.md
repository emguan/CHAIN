# Adaptive CHAIN: Reinforcement Learning Capstone

This project extends Churn Approximated Reduction (CHAIN), a framework introduced at NeurIPS 2024 to mitigate unintended changes in value estimates and policies during deep reinforcement learning.

## Research Objective

Investigate whether feedback-driven adaptation of regularization strength can improve the balance between policy stability and learning performance.

## Contributions

- Implemented adaptive beta updates based on observed policy churn.
- Incorporated exponential moving average smoothing and bounded controller updates.
- Designed controlled comparisons against CHAIN-Auto and unregularized Double DQN.
- Developed experimental pipelines for evaluating learning performance, target tracking, and hyperparameter sensitivity on MinAtar.

## Experimental Status

Implementation and preliminary smoke tests are complete. Comparative experiments and quantitative analysis are ongoing.

See [experiments.md](experiments.md) for the experimental methodology and reproducibility instructions.

## Acknowledgments

This project extends the original CHAIN implementation by Hongyao Tang and Glen Berseth (NeurIPS 2024).