################################################################################################################
# Authors:                                                                                                     #
# Hongyao Tang                                                                            #
#                                                                                                              #
# References used for this implementation:                                                                     #
#   https://github.com/kenjyoung/MinAtar                                                                 #
################################################################################################################

import os, time, argparse, random
import numpy as np
from minatar import Environment
import torch
import wandb


# Runs policy for X episodes and returns average reward
def evaluate_policy(policy, eval_env, eval_episodes=10, env_name=None):
    avg_return = 0.
    avg_step = 0.
    for _ in range(eval_episodes):
        eval_env.reset()
        s = eval_env.state()
        done = False
        t = 0
        ep_reward = 0
        while not done:
            action = policy.select_action(s, is_greedy=True)
            reward, done = eval_env.act(action)
            s = eval_env.state()
            avg_return += reward
            avg_step += 1

            ep_reward += reward
            t += 1

            # BugFixed for Seaquest never done case
            if env_name is not None and env_name == 'seaquest':
                if t >= 1000 and ep_reward < 0.1:
                    break

    avg_return /= eval_episodes
    avg_step /= eval_episodes

    print("Evaluation over %d episodes - Score: %f, Steps: %f" % (eval_episodes, avg_return, avg_step))
    return avg_return, avg_step


def get_args_from_parser():
    parser = argparse.ArgumentParser()

    # breakout, freeway, asterix, seaquest, space_invaders
    parser.add_argument(
        "--alg",
        type=str,
        default='ddqn_chain_adaptive',
        help='algorithm'
    )
    parser.add_argument("--env", type=str, default='breakout', help='env')
    parser.add_argument("--seed", type=int, default=1, help='random_seed')
    parser.add_argument("--max-step", type=int, default=5000, help='total_steps(k)')
    parser.add_argument("--gpu-no", type=str, default='0', help='gpu_no')

    parser.add_argument("--lr", type=float, default=0.0003, help='learning_rate')
    parser.add_argument("--ti", type=int, default=1, help='train_interval')
    parser.add_argument("--hard-replacement-interval", type=int, default=1000, help='hard replacement interval')

    parser.add_argument("--eval-interval", type=int, default=50000, help='number of steps per evaluation point')
    parser.add_argument("--is-save-data", action="store_true", help='is_save_data')

    # NOTE - hyperparams for regularization
    parser.add_argument("--target_rel_loss_scale", type=float, default=0.05,
                        help='target relative loss scale between q loss and regularization loss')
    parser.add_argument("--reg_his_idx", type=int, default=2,
                        help='the index (in reverse order) of historical policy used for regularization')

    # NOTE - hyperparams for policy churn investigation
    parser.add_argument("--invest", default=False, action='store_true')
    parser.add_argument('--invest_window_size', default=10, type=int)
    parser.add_argument('--invest_interval', default=2, type=int)

    parser.add_argument(
        "--disable-adaptive-beta",
        action="store_true"
    )

    parser.add_argument(
        "--beta-min", type=float, default=0.005
    )

    parser.add_argument(
        "--beta-max", type=float, default=0.5
    )

    parser.add_argument(
        "--beta-lr", type=float, default=0.01
    )