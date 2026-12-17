"""Load the nested-tuned GINE checkpoints of refit_save.py in place of the fixed-template ones.

TunedGINE = evaluate_parent_gine.ParentGINE with the hidden width w as a parameter (node encoder, both
GINE convolutions and the bridge: w; fully connected head 2w -> w -> 1); same attribute names, so
alkene_mask.masked and the SHAP code use it unchanged. Dropout is irrelevant in eval mode.

install(SM) points sme_cohorts' checkpoint() / stored_predictions() and training.load_checkpoint to the
tuned models; shap_cohorts reads the same three functions, so both run unchanged on the tuned models.
"""
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

MODELS = Path(__file__).resolve().parent.parent / 'results' / 'models'


class TunedGINE(nn.Module):
    def __init__(self, model_name, width):
        super().__init__()
        w, tab_dim = width, (0 if model_name == 'GINE_graph' else 9)
        self.node_encoder = nn.Linear(19, w)
        def make_conv():
            mlp = nn.Sequential(nn.Linear(w, w), nn.ReLU(), nn.Dropout(0), nn.Linear(w, w))
            return GINEConv(mlp, eps=0.0, train_eps=True, edge_dim=4)
        self.conv1 = make_conv()
        self.bridge = nn.Linear(w, w)
        self.conv2 = make_conv()
        self.dropout = nn.Dropout(0.0)
        self.fc1 = nn.Linear(2 * w + tab_dim, 2 * w)
        self.fc2 = nn.Linear(2 * w, w)
        self.fc_out = nn.Linear(w, 1)

    def forward(self, x, edge_index, edge_attr, batch, tabular):
        x = self.dropout(self.conv1(self.node_encoder(x), edge_index, edge_attr).relu())
        x = self.conv2(self.bridge(x), edge_index, edge_attr).relu()
        pooled = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch), tabular], dim=1)
        return self.fc_out(self.fc2(self.dropout(self.fc1(pooled).relu())).relu()).flatten()


def load_checkpoint(path):
    """Same return value as evaluate_parent_gine.load_checkpoint: (CPU eval model, scaler, model name)."""
    state = torch.load(path, map_location='cpu', weights_only=False)
    model = TunedGINE(state['model_name'], state['width'])
    model.load_state_dict(state['weights'])
    return model.eval(), state['scaler'], state['model_name']


def checkpoint(R, fold, model, seed):
    return MODELS / model / f'repeat{R}' / f'fold_{fold}' / f'{model}_s{seed}.pt'


def stored_predictions(R, model):
    p = pd.read_csv(MODELS / model / 'test_predictions.csv').query('repeat == @R')
    assert len(p) == 413 and p.row_id.is_unique, (R, model, len(p))
    return p.set_index('row_id')


def install(SM):
    """Redirect sme_cohorts (module SM) and its training module to the tuned checkpoints."""
    SM.checkpoint = checkpoint
    SM.stored_predictions = stored_predictions
    SM.T.load_checkpoint = load_checkpoint
