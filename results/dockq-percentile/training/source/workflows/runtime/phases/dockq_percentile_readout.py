"""Attention pooling and raw-output MSE for pose-specific interface percentiles."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class DockQPercentileReadout(nn.Module):
    """Learn one shared attention rule and one shared scalar score across interfaces."""

    def __init__(self, channels):
        super().__init__()
        self.attention = nn.Linear(channels, 1, bias=False)
        self.score = nn.Linear(channels, 1)
        nn.init.zeros_(self.attention.weight)
        # Start near the midpoint of the target scale while allowing gradient into attention.
        nn.init.normal_(self.score.weight, std=.01 / math.sqrt(channels))
        nn.init.constant_(self.score.bias, .5)

    def forward(self, pair_features):
        weights = self.attention(pair_features).squeeze(-1).softmax(dim=0)
        pooled = torch.sum(pair_features * weights[:, None], dim=0)
        return self.score(pooled).squeeze(-1)


class DockQPercentileBatch:
    """Collect one set of interface scores per pose without keeping full pair tensors."""

    def __init__(self, targets, chain_tokens):
        self.targets = targets
        self.chain_tokens = chain_tokens
        self.predicted = []
        self.expected = []
        self.n_poses = 0
        self.n_unseen = 0
        self.visible_by_pose = []

    def capture(self, readout, pair_features, pair_mask):
        if self.n_poses >= len(self.targets):
            raise RuntimeError("DockQ readout was called more times than there are pose targets")
        targets = self.targets[self.n_poses]
        self.n_poses += 1
        before = len(self.predicted)
        for target in targets:
            first, second = (self.chain_tokens.get(chain) for chain in target.chain_indices)
            if first is None or second is None:
                self.n_unseen += 1
                continue
            forward = pair_features[first[:, None], second]
            reverse = pair_features[second[:, None], first]
            if pair_mask is None:
                forward, reverse = forward.flatten(0, 1), reverse.flatten(0, 1)
            else:
                forward = forward[pair_mask[first[:, None], second].bool()]
                reverse = reverse[pair_mask[second[:, None], first].bool()]
            pairs = torch.cat((forward, reverse))
            if not pairs.shape[0]:
                self.n_unseen += 1
                continue
            self.predicted.append(readout(pairs))
            self.expected.append(target.percentile)
        self.visible_by_pose.append(len(self.predicted) - before)

    def mse(self, reference):
        if self.n_poses != len(self.targets):
            raise RuntimeError("DockQ readout did not receive every pose in the forward")
        if not self.predicted:
            return reference.new_zeros(())
        predicted = torch.stack(self.predicted)
        return F.mse_loss(predicted, predicted.new_tensor(self.expected))
