
import math
import numpy as np
import torch
from torch.nn import Module, Linear, Embedding, LayerNorm, RMSNorm
from torch.nn.modules import ModuleList
from model.encoder import EncoderLayerV2, ResidualNorm

class LLSLayer(Module):

    def __init__(self, emb_size, dim_ff, activation_ff, nb_heads, dropout, norm, sa_first, use_crossattention):
        super().__init__()
        self.norm = norm
        self.sa_first = sa_first
        self.use_crossattention = use_crossattention

        self.selfattention = torch.nn.MultiheadAttention(emb_size, nb_heads, dropout, batch_first=True)
        if self.use_crossattention:
            self.crossattention = torch.nn.MultiheadAttention(emb_size, nb_heads, dropout, batch_first=True)
        self.linear1 = Linear(emb_size, dim_ff)
        self.linear2 = Linear(dim_ff, emb_size)

        assert activation_ff == "relu" or activation_ff == "gelu"
        if activation_ff == "relu":
            self.activation = torch.nn.ReLU()
        else:
            self.activation = torch.nn.GELU()
        if self.norm is not None:
            if self.norm == "layer":
                self.norm1 = LayerNorm(emb_size, bias=True)
                if self.use_crossattention:
                    self.norm2 = LayerNorm(emb_size, bias=True)
                self.norm3 = LayerNorm(emb_size, bias=True)
            elif self.norm == "rms":
                self.norm1 = RMSNorm(emb_size)
                if self.use_crossattention:
                    self.norm2 = RMSNorm(emb_size)
                self.norm3 = RMSNorm(emb_size)
            else:
                raise ValueError("Invalid norm type")
        else:
            self.res_norm1 = ResidualNorm(emb_size, dropout, False)
            if self.use_crossattention:
                self.res_norm2 = ResidualNorm(emb_size, dropout, False)
            self.res_norm3 = ResidualNorm(emb_size, dropout, False)

    def forward(self, state, old_state):
        # old and new state are already in embedding dimension
        if self.sa_first:
            state = self.mha(state)
            if self.use_crossattention:
                state = self.cross(old_state, state)
        else:
            if self.use_crossattention:
                state = self.cross(old_state, state)
            state = self.mha(state)

        state = self.ff(state)
        return state
    
    def ff(self, state):
        # feed forward + residual + norm
        state_rc = state
        if self.norm:
            state = self.norm3(state)
            state = self.linear2(self.activation(self.linear1(state)))
            state = state_rc + state
        else:
            state = self.linear2(self.activation(self.linear1(state))) 
            state = self.res_norm3(state_rc, state)
        return state
    
    def mha(self, state):
        # self attention + residual + norm
        state_rc = state
        if self.norm:
            state = self.norm1(state)
            state, _ = self.selfattention(state, state, state, need_weights=False)
            state = state_rc + state
        else:
            state, _ = self.selfattention(state, state, state, need_weights=False) 
            state = self.res_norm1(state_rc, state)
        return state
    
    def cross(self, old_state, state):
        # cross attention + residual + norm
        state_rc = state
        if self.norm:
            state = self.norm2(state)
            state, _ = self.crossattention(state, old_state, old_state, need_weights=False)
            state = state_rc + state
        else: 
            # rezero connection
            state, _ = self.crossattention(state, old_state, old_state, need_weights=False)
            state = self.res_norm2(state_rc, state)
        return state

class LLSModel(Module):

    def __init__(self, dim_input_nodes, emb_size, dim_ff, activation_ff, nb_layers_encoder, nb_heads, lls_emb_size, lls_dim_ff, lls_activation_ff, lls_nb_layers, lls_nb_heads, dropout, norm, pre_norm, problem="tsp", separate_decoder=False, sa_first=False, share_begin_end_tokens=False, residuum_type=False, crossattention_type="full"):
        assert problem == "tsp" or problem == "cvrp" or problem == "kp" or problem == "op"
        super().__init__()
        self.problem = problem
        self.separate_decoder = separate_decoder
        # self.use_timesteps = use_timesteps
        self.pre_norm = pre_norm
        self.share_begin_end_tokens = share_begin_end_tokens
        self.residuum_type = residuum_type
        self.crossattention_type = crossattention_type
        self.use_crossattention = crossattention_type == "full" or crossattention_type == "removed"
        # self.v2_encoder = v2_encoder
        if self.residuum_type == "rezero":
            self.lls_res_norm = ResidualNorm(emb_size, False, False)

        if self.pre_norm:
            assert norm is not None
            if norm == "layer":
                self.lls_pre_norm = LayerNorm(emb_size, bias=True)
            elif norm == "rms":
                self.lls_pre_norm = RMSNorm(emb_size)
            else:
                raise ValueError("Invalid norm type")

        # Encoder Weights
        self.input_emb = Linear(dim_input_nodes, emb_size)
        if problem != "kp":
            self.begin_end_tokens = Embedding(2, emb_size)

        self.nb_layers_encoder = nb_layers_encoder
        self.encoder = ModuleList([EncoderLayerV2(nb_heads, emb_size, dim_ff, activation_ff, dropout) for _ in range(nb_layers_encoder)])
        # decoder projection
        if problem == "cvrp":
            output_dim = 2
        else:
            output_dim = 1
        self.scores_projection = Linear(emb_size, output_dim)
        if self.separate_decoder:
            self.lls_scores_projection = Linear(emb_size, output_dim)

        # LLS Module weights
        if not self.share_begin_end_tokens:
            if problem != "kp":
                self.lls_begin_end_tokens = Embedding(2, lls_emb_size)
        self.lls_input_emb = Linear(dim_input_nodes, lls_emb_size)
        self.lls_embedding_linear = Linear(emb_size, lls_emb_size)
        
        self.lls_layers = ModuleList([LLSLayer(lls_emb_size, lls_dim_ff, lls_activation_ff, lls_nb_heads, dropout, norm, sa_first, self.use_crossattention) for _ in range(lls_nb_layers)])
        # regardless of whether the separate decoder is used or not, we need to project the final lls state to the base model hidden dimension to be able to propagate the state forward recurrently
        # we cant do so in the last lls layer because of the residual connection, thus we need to add an additional projection layer
        if emb_size == lls_emb_size:
            self.lls_up_projection = None
            
        elif emb_size != lls_emb_size:
            # lls layers have different embedding size, we need to either set the output_dimension of the last lls layer to emb_size to match the input of the decoder projection or
            # set the output_dimension of the last lls layer to None and use the separate decoder projection with input dimension lls_emb_size
            self.lls_up_projection = Linear(lls_emb_size, emb_size)
            assert not self.share_begin_end_tokens, "cannot share begin and end tokens if the embedding size of the lls layers is different from the base model"

    def forward(self, inputs, decode=True, t:int=None, **problem_data):
        # step: if given indicates the number of steps since the embedding was last updated, counts starts at 1, thus step=1 means the embedding was last updated at the previous step

        # inputs
        #     TSP [batch_size, seq_len, (x_coord, y_coord)]
        #    CVRP [batch_size, seq_len, (x_coord, y_coord, demand, current_capacity)]
        #      OP [batch_size, seq_len, (x_coord, y_coord, node_value, upper_bound)]
        if self.problem == "op":
            assert "dist_matrices" in problem_data

        if problem_data.get("remaining", None) is not None and problem_data.get("removed", None) is not None:
            state = self.lls(problem_data["remaining"], problem_data["removed"], inputs)
        else:
            state = self.encode(inputs)  # [batch_size, seq_len, emb_size]
        
        if decode:
            # print("decoding")
            scores = self.decode(state, inputs, **problem_data)
        else:
            scores = None
        return scores, state
    
    def encode(self, inputs):
        # run encoder
        input_emb = self.input_emb(inputs)
        if self.problem != "kp":
            input_emb[:, 0, :] += self.begin_end_tokens(torch.tensor([[0]], device=inputs.device)).squeeze(1)
            input_emb[:, -1, :] += self.begin_end_tokens(torch.tensor([[1]], device=inputs.device)).squeeze(1)
        state = input_emb
        for layer in self.encoder:
            state = layer(state)  # [batch_size, seq_len, emb_size]
        return state

    def lls(self, remaining, removed, inputs):
        # run lls module
        input_emb = self.lls_input_emb(inputs)
        if self.problem != "kp":
            if self.share_begin_end_tokens:
                input_emb[:, 0, :] += self.begin_end_tokens(torch.tensor([[0]], device=inputs.device)).squeeze(1)
                input_emb[:, -1, :] += self.begin_end_tokens(torch.tensor([[1]], device=inputs.device)).squeeze(1)
            else:
                input_emb[:, 0, :] += self.lls_begin_end_tokens(torch.tensor([[0]], device=inputs.device)).squeeze(1)
                input_emb[:, -1, :] += self.lls_begin_end_tokens(torch.tensor([[1]], device=inputs.device)).squeeze(1)

        if self.pre_norm:
            remaining_normed = self.lls_pre_norm(remaining)
            removed_normed = self.lls_pre_norm(removed)
        else:
            remaining_normed = remaining
            removed_normed = removed

        if self.crossattention_type == "full":
            # concatenate remaining_normed and removed_normed along the sequence dimension
            cross_state = torch.cat([remaining_normed, removed_normed], dim=1)
        else:
            cross_state = removed_normed
        
        state = torch.nn.functional.relu(input_emb + self.lls_embedding_linear(remaining_normed)) + input_emb
        for layer in self.lls_layers:
            # print("lls update", end=" ")
            state = layer(state, cross_state)  # [batch_size, seq_len, emb_size]

        if self.lls_up_projection is not None:
            state = self.lls_up_projection(torch.nn.functional.relu(state))
        if self.residuum_type == "rezero":
            state = self.lls_res_norm(remaining, state)
        elif self.residuum_type == "fixed":
            state = state + remaining
        return state

    def decode(self, state, inputs, **problem_data):
        # run decoder
        if problem_data.get("remaining", None) is not None and problem_data.get("removed", None) is not None and self.separate_decoder:
            # print("using lls decoder")
            scores = self.lls_scores_projection(state).squeeze(-1)
        else:
            # print("using normal decoder")
            scores = self.scores_projection(state).squeeze(-1)

        if self.problem == "tsp":
            # mask origin and destination
            scores[:, 0] = scores[:, -1] = -np.inf
        elif self.problem == "cvrp":
            # mask origin and destination (x2 - direct edge and via depot)
            scores[:, 0, :] = scores[:, -1, :] = -np.inf
            # exclude all impossible edges (direct edges to nodes with capacity larger than available demand)
            scores[..., 0][problem_data["demands"] > problem_data["remaining_capacities"].unsqueeze(-1)] = -np.inf
        elif self.problem == "op":
            scores[:, 0] = scores[:, -1] = -np.inf
            # op - mask all nodes with cost to go there and back to depot > current upperbound
            # todo: update with real values
            scores[problem_data["dist_matrices"][:, 0] +
                   problem_data["dist_matrices"][:, -1] - inputs[..., 3] > 1e-6] = -np.inf
        elif self.problem == "kp":
            # kp - mask all nodes with weights > current capacity
            scores[problem_data["weights"] > problem_data["remaining_capacities"].unsqueeze(-1)] = -np.inf

        return scores.reshape(scores.shape[0], -1)