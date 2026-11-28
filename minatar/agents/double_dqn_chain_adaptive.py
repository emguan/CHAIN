import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from agents.agent_utils import replay_buffer

import wandb
import copy
from collections import deque

################################################################################################################
# class QNetwork
#
# One hidden 2D conv with variable number of input channels.  We use 16 filters, a quarter of the original DQN
# paper of 64.  One hidden fully connected linear layer with a quarter of the original DQN paper of 512
# rectified units.  Finally, the output layer is a fully connected linear layer with a single output for each
# valid action.
#
################################################################################################################
class QNetwork(nn.Module):
    def __init__(self, in_channels, num_actions):

        super(QNetwork, self).__init__()

        # One hidden 2D convolution layer:
        #   in_channels: variable
        #   out_channels: 16
        #   kernel_size: 3 of a 3x3 filter matrix
        #   stride: 1
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)

        # Final fully connected hidden layer:
        #   the number of linear unit depends on the output of the conv
        #   the output consist 128 rectified units
        def size_linear_unit(size, kernel_size=3, stride=1):
            return (size - (kernel_size - 1) - 1) // stride + 1
        num_linear_units = size_linear_unit(10) * size_linear_unit(10) * 16
        self.fc_hidden = nn.Linear(in_features=num_linear_units, out_features=128)

        # Output layer:
        self.output = nn.Linear(in_features=128, out_features=num_actions)

    # As per implementation instructions according to pytorch, the forward function should be overwritten by all
    # subclasses
    def forward(self, x):
        # Rectified output from the first conv layer
        x = F.relu(self.conv(x))

        # Rectified output from the final hidden layer
        x = F.relu(self.fc_hidden(x.view(x.size(0), -1)))

        # Returns the output from the fully-connected linear layer
        return self.output(x)


class DoubleDQN_CHAINAdaptive(object):
    def __init__(
            self, state_shape, num_actions, device,
            gamma=0.99, learning_rate=3e-4,
            hard_replacement_interval=200,
            memory_size=1e5, batch_size=32,
            init_epsilon=1.0, end_epsilon=0.1,
            epsilon_decay_steps=100000,
            invest=False, invest_interval=1,
            invest_window_size=10,
            target_rel_loss_scale=0.05,
            reg_his_idx=2,

            # Adaptive beta parameters
            adaptive_beta=True,
            beta_min=0.005,
            beta_max=0.5,
            beta_lr=0.01,
            beta_update_interval=100,
            beta_warmup=10000,
            churn_target=None,
            churn_ema_decay=0.99,
        ):
        if reg_his_idx < 2 or invest_interval < 1 or invest_window_size < 1:
            raise ValueError("Invalid historical network settings")
        if not 0 < beta_min <= target_rel_loss_scale <= beta_max:
            raise ValueError("Invalid beta bounds or initial beta")
        if beta_update_interval < 1 or beta_warmup < 0 or beta_lr < 0:
            raise ValueError("Invalid beta controller settings")
        if not 0 <= churn_ema_decay < 1:
            raise ValueError("Invalid EMA decay")
        if churn_target is not None and not 0 < churn_target <= 1:
            raise ValueError("Churn target must be in (0, 1]")
        self.device = device
        self.in_channels = state_shape[2]
        self.num_actions = num_actions
        self.lr = learning_rate
        self.gamma = gamma
        self.hr_interval = hard_replacement_interval
        self.batch_size = batch_size
        self.epsilon = init_epsilon