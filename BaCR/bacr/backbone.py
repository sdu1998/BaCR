"""Stage-2 residual-quantile backbone.

CoRel-style spatiotemporal encoder (learned kNN graph + anisotropic message
passing) with a multi-quantile readout: given a window of Stage-1 residuals it
emits the full quantile grid of the next-step residual distribution,
``[Q, B, T, N, F]``.

Flattened from the ``lib/nn/*`` tree of the full release. Only the deployed
configuration is kept (``conv_type: aniso``, learned graph, node embeddings
concatenated). Submodules are created in the same order as the original class
hierarchy (emb -> input_encoder -> temporal_encoder -> gnn_layers ->
graph_learning_module -> decoder), so a fixed seed produces identical initial
weights.
"""

from typing import Optional

import torch
import tsl
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import Tensor, nn
from torch_geometric.nn import MessagePassing
from tsl.nn.blocks import MLP, RNN, LinearReadout
from tsl.nn.layers import NodeEmbedding
from tsl.nn.utils import get_layer_activation, maybe_cat_exog
from tsl.ops.connectivity import adj_to_edge_index


# --------------------------------------------------------------------------- #
# helpers                                                                     #
# --------------------------------------------------------------------------- #
def maybe_cat_emb(x: Tensor, emb: Optional[Tensor]):
    """Broadcast-concatenate node embeddings onto the feature axis of ``x``."""
    if emb is None:
        return x
    if emb.ndim < x.ndim:
        emb = emb[[None] * (x.ndim - emb.ndim)]
    emb = emb.expand(*x.shape[:-1], -1)
    return torch.cat([x, emb], dim=-1)


def adj_to_fc_edge_index(adjs):
    """Dense adjacency -> fully-connected edge_index + edge_weight (keeps the
    gradient of every entry, including the zeroed ones)."""
    num_nodes = adjs.shape[-1]
    adjs = adjs.transpose(-2, -1)
    edge_weight = adjs.flatten()
    idx = torch.arange(num_nodes, device=adjs.device)
    edge_index = torch.cartesian_prod(idx, idx).T
    if adjs.dim() == 3:
        edge_index = torch.cat(
            [edge_index + num_nodes * i for i in range(adjs.size(0))], dim=-1)
    return edge_index, edge_weight


# --------------------------------------------------------------------------- #
# differentiable top-k graph learning                                         #
# --------------------------------------------------------------------------- #
def k_hot_topk(scores, k):
    khot = torch.zeros_like(scores)
    _, ind = torch.topk(scores, k, dim=-1)
    khot.scatter_(-1, ind, 1.)
    return khot


def relaxed_gumbel_top_k(scores, k, tau):
    """Continuous relaxation of sampling k neighbours without replacement."""
    g = -torch.log(-torch.log(torch.rand_like(scores)))
    scores = scores + g
    relaxed_khot = torch.zeros_like(scores)
    onehot_approx = torch.zeros_like(scores)
    for _ in range(k):
        khot_mask = torch.clip(1.0 - onehot_approx, min=tsl.epsilon)
        scores = scores + torch.log(khot_mask)
        onehot_approx = torch.nn.functional.softmax(scores / tau, dim=-1)
        relaxed_khot = relaxed_khot + onehot_approx
    return relaxed_khot


class StraightThroughSubsetSampler(nn.Module):
    def __init__(self, k, tau):
        super().__init__()
        self.k, self.tau = k, tau

    def forward(self, scores, inference_mode=False):
        if self.training and not inference_mode:
            sample = relaxed_gumbel_top_k(scores, self.k, self.tau)
            khot = k_hot_topk(sample, self.k)
            return (khot - sample).detach() + sample     # straight-through
        return k_hot_topk(scores, self.k)


class AdjEmb(nn.Module):
    """Learnable, softly clipped adjacency logits."""

    def __init__(self, num_nodes, num_dummies, clamp_at=5.):
        super().__init__()
        self.clamp_value = clamp_at
        self.logits = nn.Parameter(
            torch.rand(num_nodes, num_nodes + num_dummies) - 0.5)

    def forward(self):
        return self.clamp_value * torch.tanh(self.logits / self.clamp_value)


class DifferentiableKnnGraphLayer(nn.Module):
    """Samples a k-NN graph from learnable logits (straight-through top-k)."""

    def __init__(self, n_nodes, k, tau=1., sparsify_gradient=True,
                 at_most_k=False, gradient_sparsity=0.9):
        super().__init__()
        self.k = k
        self.sampler = StraightThroughSubsetSampler(k, tau)
        self.n_dummies = k - 1 if at_most_k else 0
        self.n_nodes = n_nodes
        self.logits = AdjEmb(num_nodes=n_nodes, num_dummies=self.n_dummies)
        self.sparsify_gradient = sparsify_gradient
        self.gradient_sparsity = gradient_sparsity
        self.inference_mode = False

    def _training_edge_index(self, adj):
        if self.sparsify_gradient:
            # keep gradients for a random subset of the zero entries too
            mask = torch.rand_like(adj) > self.gradient_sparsity
            adj = torch.where(mask, adj + tsl.epsilon, adj)
            return adj_to_edge_index(adj)
        return adj_to_fc_edge_index(adj)

    def forward(self, x):
        disjoint = self.training and not self.inference_mode
        # one graph sample per batch element while training, one shared at test
        n_samples = x.size(0) if disjoint else 1
        scores = self.logits()
        if n_samples > 1:
            scores = repeat(scores, "... -> b ...", b=n_samples)
        adj = self.sampler(scores, inference_mode=self.inference_mode)
        if self.n_dummies > 0:
            adj = adj[..., :-self.n_dummies]
        if disjoint:
            return self._training_edge_index(adj)
        return adj_to_edge_index(adj)


# --------------------------------------------------------------------------- #
# anisotropic message passing                                                 #
# --------------------------------------------------------------------------- #
class GraphAnisoConv(MessagePassing):
    """Gated message passing with residual connection (FC-GNN style)."""

    def __init__(self, input_size, output_size, activation='silu'):
        super().__init__(aggr="add", node_dim=-2)
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * input_size, output_size // 2),
            get_layer_activation(activation)(),
            nn.Linear(output_size // 2, output_size),
            get_layer_activation(activation)(),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(input_size + output_size, output_size),
            get_layer_activation(activation)(),
            nn.Linear(output_size, output_size))
        self.skip_conn = (nn.Identity() if input_size == output_size
                          else nn.Linear(input_size, output_size))

    def forward(self, x, edge_index, edge_weight=None):
        if edge_weight is None:
            edge_weight = torch.ones_like(edge_index[0])
        out = self.propagate(edge_index, x=x, edge_weight=edge_weight)
        return self.update_mlp(torch.cat([out, x], -1)) + self.skip_conn(x)

    def message(self, x_i, x_j, edge_weight):
        return edge_weight.view(-1, 1) * self.msg_mlp(torch.cat([x_i, x_j], -1))


# --------------------------------------------------------------------------- #
# encoder / decoder / model                                                   #
# --------------------------------------------------------------------------- #
class CoRelEncoder(nn.Module):
    """[B, S, N, F] -> [B, N, H] spatiotemporal representation.

    Node embedding + exogenous concat -> linear input encoder -> RNN (last
    state) -> ``gnn_layers`` anisotropic convolutions over the *learned* graph,
    concatenated with the pre-message-passing state (and the embedding).
    """

    def __init__(self, input_size, n_instances, n_neighbors, hidden_size,
                 emb_size, temporal_layers, gnn_layers, exog_size=0,
                 activation='elu', at_most_k=False, cat_emb=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.emb_size = emb_size
        self.cat_emb = cat_emb

        self.emb = NodeEmbedding(n_nodes=n_instances, emb_size=emb_size)
        self.input_encoder = nn.Linear(input_size + exog_size + emb_size,
                                       hidden_size)
        self.temporal_encoder = RNN(input_size=hidden_size,
                                    hidden_size=hidden_size,
                                    return_only_last_state=True,
                                    n_layers=temporal_layers)
        self.gnn_layers = nn.ModuleList([
            GraphAnisoConv(input_size=hidden_size, output_size=hidden_size,
                           activation=activation) for _ in range(gnn_layers)])
        self.graph_learning_module = DifferentiableKnnGraphLayer(
            n_nodes=n_instances, k=n_neighbors, at_most_k=at_most_k)

    @property
    def output_size(self) -> int:
        size = 2 * self.hidden_size          # message passing + skip state
        return size + self.emb_size if self.cat_emb else size

    def forward(self, x, u=None):
        emb = self.emb()
        edge_index, edge_weight = self.graph_learning_module(x)
        # while training each batch element has its own graph sample, so the
        # batch is processed as one large disjoint graph
        disjoint = (self.training
                    and not self.graph_learning_module.inference_mode)

        x = maybe_cat_exog(x, u)
        x = maybe_cat_emb(x, emb)
        b, _, n, _ = x.size()

        x = self.input_encoder(x)
        x = self.temporal_encoder(x)                       # [B, N, H]
        if disjoint:
            x = rearrange(x, 'b n f -> (b n) f')

        out = x
        for layer in self.gnn_layers:
            out = layer(x=out, edge_index=edge_index, edge_weight=edge_weight)
        out = torch.cat([out, x], dim=-1)

        if disjoint:
            out = rearrange(out, '(b n) f -> b n f', b=b, n=n)
        if self.cat_emb:
            out = maybe_cat_emb(out, emb)
        return out


class MultiQuantileDecoder(nn.Module):
    """[B, N, H] -> [Q, B, T, N, F] quantile forecasts."""

    def __init__(self, input_size, hidden_size, output_size, quantiles,
                 horizon, n_layers=1):
        super().__init__()
        self.n_qs = len(quantiles)
        self.mlp = MLP(input_size=input_size, hidden_size=hidden_size,
                       n_layers=n_layers)
        self.readout = nn.Sequential(
            LinearReadout(input_size=hidden_size,
                          output_size=self.n_qs * output_size,
                          horizon=horizon),
            Rearrange('b t n (q f) -> q b t n f', q=self.n_qs),
        )

    def forward(self, h):
        if h.dim() == 4:
            h = h[:, -1]                                   # last step state
        return self.readout(self.mlp(h))


class QuantileBackbone(nn.Module):
    """Encoder + multi-quantile decoder.

    Sizes marked ``model_*`` are written onto ``args.model`` by
    :func:`bacr.data.build_datamodule`, so the datamodule must be built before
    the model.
    """

    def __init__(self, args, quantiles):
        super().__init__()
        m = args.model
        self.encoder = CoRelEncoder(
            input_size=int(m.model_input_size),
            n_instances=int(m.n_nodes),
            n_neighbors=int(m.n_neighbors),
            hidden_size=int(m.hidden_size),
            emb_size=int(m.emb_size),
            temporal_layers=int(m.temporal_layers),
            gnn_layers=int(m.gnn_layers),
            exog_size=int(m.exog_size),
            activation=str(m.activation),
            at_most_k=bool(m.at_most_k),
            cat_emb=bool(m.cat_emb),
        )
        self.decoder = MultiQuantileDecoder(
            input_size=self.encoder.output_size,
            hidden_size=int(m.hidden_size),
            output_size=int(m.model_output_size),
            horizon=int(m.model_horizon),
            quantiles=quantiles,
        )

    def forward(self, x, u=None):
        return self.decoder(self.encoder(x, u))
