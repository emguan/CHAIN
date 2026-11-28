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

    parser.add_argument(
        "--beta-update-interval", type=int, default=100
    )

    parser.add_argument(
        "--beta-warmup", type=int, default=10000
    )

    parser.add_argument(
        "--churn-target", type=float, default=None
    )

    parser.add_argument(
        "--churn-ema-decay", type=float, default=0.99
    )

    return parser.parse_args()


def run_exp(args):
    #####################  hyper parameters  ####################

    if args.ti < 1 or args.eval_interval < 1 or args.max_step < 1:
        raise ValueError("Step counts and intervals must be positive")
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_no
    MAX_TOTAL_STEPS = 1000 * args.max_step
    INIT_RANDOM_STEPS = 10000

    # Init wandb logger
    # Default hyperparam (partially) from MinAtar Paper
    hyperparam_config = dict(
        alg_name=args.alg,
        total_max_steps=MAX_TOTAL_STEPS,
        init_random_steps=INIT_RANDOM_STEPS,
        batch_size=32,
        memory_size=100000,
        epsilon_decay_steps=100000,
        init_epsilon=1.0,
        end_epsilon=0.1,

        adaptive_beta=not args.disable_adaptive_beta,
        beta_min=args.beta_min,
        beta_max=args.beta_max,
        beta_lr=args.beta_lr,
        beta_update_interval=args.beta_update_interval,
        beta_warmup=args.beta_warmup,
        churn_target=args.churn_target,
        churn_ema_decay=args.churn_ema_decay,
    )
    hyperparam_config.update(vars(args))

    run_name = (
        f"{args.env}_{args.alg}"
        f"_beta{args.target_rel_loss_scale}"
    )

    if args.disable_adaptive_beta:
        run_name += "_fixed_beta"
    else:
        run_name += (
            f"_adaptive_beta"
            f"_blr{args.beta_lr}"
            f"_bmin{args.beta_min}"
            f"_bmax{args.beta_max}"
            f"_binterval{args.beta_update_interval}"
        )

    run_name += (
        f"_i{args.reg_his_idx}"
        f"_seed{args.seed}"
        f"_t{int(time.time())}"
    )
    # offline mode is safer and more reliable for wandb, yet need manual sync
    os.environ['WANDB_MODE'] = 'offline'
    wandb.init(
        name=run_name,
        project="policy_churn_minatar",
        config=hyperparam_config,
        save_code=True,
    )

    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    # - cpu occupation num
    cpu_num = 2
    os.environ['OMP_NUM_THREADS'] = str(cpu_num)
    os.environ['OPENBLAS_NUM_THREADS'] = str(cpu_num)
    os.environ['MKL_NUM_THREADS'] = str(cpu_num)
    os.environ['VECLIB_MAXIMUM_THREADS'] = str(cpu_num)
    os.environ['NUMEXPR_NUM_THREADS'] = str(cpu_num)
    torch.set_num_threads(cpu_num)

    # Set device
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_no
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Init Env
    env = Environment(args.env)
    env.seed(args.seed)
    # Get channels and number of actions specific to each game
    state_shape = env.state_shape()
    num_actions = env.num_actions()

    env4eval = Environment(args.env)
    env4eval.seed(args.seed * 1234)

    print('-- Env:', args.env)
    print('-- Seed:', args.seed)
    print('-- Configurations:', vars(args))

    # Init RL agent
    if args.alg == 'ddqn_chain_adaptive':

        from agents.double_dqn_chain_adaptive import DoubleDQN_CHAINAdaptive

        agent = DoubleDQN_CHAINAdaptive(
            state_shape=state_shape,
            num_actions=num_actions,
            device=device,

            # Original parameters
            learning_rate=args.lr,
            hard_replacement_interval=args.hard_replacement_interval,
            invest=args.invest,
            invest_window_size=args.invest_window_size,
            invest_interval=args.invest_interval,
            target_rel_loss_scale=args.target_rel_loss_scale,
            reg_his_idx=args.reg_his_idx,

            # Adaptive beta parameters
            adaptive_beta=not args.disable_adaptive_beta,
            beta_min=args.beta_min,
            beta_max=args.beta_max,
            beta_lr=args.beta_lr,
            beta_update_interval=args.beta_update_interval,
            beta_warmup=args.beta_warmup,
            churn_target=args.churn_target,
            churn_ema_decay=args.churn_ema_decay,
        )

    else:
        raise NotImplementedError(
            f"Unknown algorithm name: {args.alg}"
        )

    return_his, step_his = [], []
    q_loss_his, avg_q_loss_his = [], []
    evaluation_return_list, evaluation_step_list = [], []
    beta_history = []
    lambda_history = []
    churn_history = []
    churn_target_history = []
    regularization_steps = []
    raw_churn_history = []
    reg_loss_history = []
    weighted_reg_loss_history = []
    regularization_updates = []
    evaluation_steps = [0]

    global_step_count = 0
    ep_num = 0

    # Initial evaluation
    print("---------------------------------------")
    print('- Evaluation at Step', global_step_count, '/', MAX_TOTAL_STEPS)
    eval_return, eval_step = evaluate_policy(agent, eval_env=env4eval, eval_episodes=10, env_name=args.env)
    evaluation_return_list.append(eval_return)
    evaluation_step_list.append(eval_step)
    wandb.log({'eval_return': eval_return}, step=global_step_count, commit=False)
    wandb.log({'eval_step': eval_step}, step=global_step_count, commit=False)
    print("---------------------------------------")

    # Training
    run_start_time = time.time()
    while global_step_count < MAX_TOTAL_STEPS:
        env.reset()
        s = env.state()
        done = False

        ep_reward = 0
        ep_step_count = 0

        while (not done) and global_step_count < MAX_TOTAL_STEPS:
            # Interact with env
            if global_step_count < INIT_RANDOM_STEPS:
                a = np.random.choice([i for i in range(num_actions)])
            else:
                a = agent.select_action(s)
                agent.epsilon_decay()

            r, done = env.act(a)
            s_ = env.state()

            agent.store_experience(s, a, r, s_, int(done))

            if global_step_count >= INIT_RANDOM_STEPS and global_step_count % args.ti == 0:
                loss = agent.train(step=global_step_count + 1)
                q_loss_his.append(loss)

                if agent.update_cnt % 100 == 0:
                    regularization_steps.append(global_step_count + 1)
                    regularization_updates.append(agent.update_cnt)
                    raw_churn_history.append(agent.last_churn)
                    reg_loss_history.append(agent.last_reg_loss)
                    weighted_reg_loss_history.append(agent.last_weighted_reg_loss)

                    beta_history.append(agent.target_rel_loss_scale)
                    lambda_history.append(agent.reg_coef)

                    churn_history.append(
                        agent.churn_ema
                        if agent.churn_ema is not None
                        else np.nan
                    )

                    churn_target_history.append(
                        agent.churn_target
                        if agent.churn_target is not None
                        else np.nan
                    )

            if global_step_count % 10000 == 0:
                wandb.log({"SPS": int(global_step_count / (time.time() - run_start_time))}, step=global_step_count, commit=False)

            ep_step_count += 1
            global_step_count += 1

            s = s_
            ep_reward += r

            if global_step_count % args.eval_interval == 0 or global_step_count == MAX_TOTAL_STEPS:
                print("---------------------------------------")
                print('- Evaluation at Step', global_step_count, '/', MAX_TOTAL_STEPS)
                eval_return, eval_step = evaluate_policy(agent, eval_env=env4eval, eval_episodes=10, env_name=args.env)
                evaluation_return_list.append(eval_return)
                evaluation_step_list.append(eval_step)
                evaluation_steps.append(global_step_count)
                wandb.log({'eval_return': eval_return}, step=global_step_count, commit=False)
                wandb.log({'eval_step': eval_step}, step=global_step_count, commit=False)
                print("---------------------------------------")

            # BugFixed for Seaquest never done case
            if args.env == 'seaquest':
                if ep_step_count >= 1000 and ep_reward < 0.1:
                    break

        ep_num += 1
        return_his.append(ep_reward)
        step_his.append(ep_step_count)

        if ep_num % 10 == 0:
            avg_ep_return = sum(return_his[-10:]) / len(return_his[-10:])
            avg_ep_step = sum(step_his[-10:]) / len(step_his[-10:])
            avg_q_loss = sum(q_loss_his[-100:]) / len(q_loss_his[-100:]) if agent.update_cnt > 0 else 0
            avg_q_loss_his.append(avg_q_loss)
            print('- Steps:', global_step_count, '/', MAX_TOTAL_STEPS,
                  'Ep:', ep_num, ', return:', avg_ep_return, 'ep_steps:', avg_ep_step, 'avg_q_loss:', avg_q_loss)
            wandb.log({'training_return': avg_ep_return}, step=global_step_count, commit=False)
            wandb.log({'training_step': avg_ep_step}, step=global_step_count, commit=False)
            # wandb.log({'q_loss': avg_q_loss}, step=global_step_count, commit=False)

    if args.is_save_data:
        print('=========================')
        print('- Saving data.')

        save_folder_path = './results/' + args.alg
        save_folder_path += '_lr' + str(args.lr)
        save_folder_path += '_hrfreq' + str(args.hard_replacement_interval)
        save_folder_path += '_ti' + str(args.ti)
        if not os.path.exists(save_folder_path):
            os.makedirs(save_folder_path)
        file_index = os.path.join(save_folder_path, run_name + ".npz")
        np.savez_compressed(
            file_index,
            q_loss=q_loss_his,
            avg_q_loss=avg_q_loss_his,
            training_return=return_his,
            training_step=step_his,
            eval_return=evaluation_return_list,
            eval_step=evaluation_step_list,
            evaluation_steps=evaluation_steps,
            regularization_steps=regularization_steps,
            regularization_updates=regularization_updates,
            beta=beta_history,
            reg_lambda=lambda_history,
            churn=churn_history,
            raw_churn=raw_churn_history,
            churn_target=churn_target_history,
            reg_loss=reg_loss_history,
            weighted_reg_loss=weighted_reg_loss_history,
            config=vars(args),
        )
        # save model
        # agent.save()

        print('- Data saved.')
        print('-------------------------')

    wandb.finish()


if __name__ == '__main__':

    t1 = time.time()
    arguments = get_args_from_parser()
    run_exp(args=arguments)
    print('Running time: ', time.time() - t1)
