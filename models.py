import sys, os

import torch
import numpy as np
import torch.utils.data as data_utils
from torch import nn
import torch.nn.functional as F

import torchvision.models as models
import pretrainedmodels

from sklearn.metrics import accuracy_score, roc_auc_score, recall_score
from sklearn.metrics import average_precision_score
from sklearn.ensemble import GradientBoostingRegressor
import random
import argparse
import logging
import time


class XceptionDetector(nn.Module):
    def __init__(self, num_classes=1):
        super(XceptionDetector, self).__init__()
        self.model = pretrainedmodels.__dict__['xception'](num_classes=1000, pretrained='imagenet')

        dim_feats = self.model.last_linear.in_features
        self.model.last_linear = nn.Linear(dim_feats, num_classes)
        self.feature_dim = dim_feats
        self.sigmoid = nn.Sigmoid()

        # Hook captures the input to last_linear — the penultimate feature vector.
        self._hook_features: torch.Tensor = None
        self.model.last_linear.register_forward_pre_hook(self._feature_hook)

    def _feature_hook(self, module, input):
        self._hook_features = input[0]

    def forward(self, x, return_features: bool = False):
        out = self.sigmoid(self.model(x))
        if return_features:
            return self._hook_features, out
        return out


class NetRegression(nn.Module):
    def __init__(self, input_size, num_classes, size=50):
        super(NetRegression, self).__init__()
        self.first = nn.Linear(input_size, size)
        self.fc = nn.Linear(size, size)
        self.last = nn.Linear(size, num_classes)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out = F.selu(self.first(x))
        out = F.selu(self.fc(out))
        out = self.last(out)
        return self.sigmoid(out)


class Adversary(nn.Module):

    def __init__(self, n_sensitive, n_hidden=32):
        super(Adversary, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(1, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(),
            nn.Linear(n_hidden, n_sensitive),
        )

    def forward(self, x):
        return torch.sigmoid(self.network(x))


class NeuralGBDT(nn.Module):
    def __init__(self, input_dim, output_dim, n_ensemble, hidden_dim=50):
        super(NeuralGBDT, self).__init__()
        self.models = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.SELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.SELU(),
                nn.Linear(hidden_dim, output_dim),
                nn.Sigmoid()
            ) for _ in range(n_ensemble)
        ])

    def forward(self, x):
        outputs = [model(x) for model in self.models]
        return torch.mean(torch.stack(outputs), dim=0)


class GBDTWrapper(nn.Module):
    def __init__(self, **kwargs):
        super(GBDTWrapper, self).__init__()
        self.model = GradientBoostingRegressor(**kwargs)

    def fit(self, X, y):
        self.model.fit(X.cpu().detach().numpy(), y.cpu().detach().numpy())

    def forward(self, X):
        return torch.tensor(self.model.predict(X.cpu().detach().numpy())).to(X.device)
