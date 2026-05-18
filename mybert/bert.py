#!/usr/bin/env python
# -*- coding: utf-8 -*-

# This is a part of NLP labs, ESI, Algiers 
# --------------------------------------------------------------------
# Copyright (C) 2025 Abdelkrime Aries (kariminfo0@gmail.com)
# 
# Autors: 
#        - 2025 Abdelkrime Aries (kariminfo0@gmail.com)
# Contributors:
#        - Soualah Mohammed Zakaria (mz_soualahmohammed@esi.dz)
#        - Khaled Adriane Anis (ma_khaled@esi.dz)
# 
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# 
# http://www.apache.org/licenses/LICENSE-2.0
#  
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.



from typing import List, Tuple
from . import Module, Model
from .mat_func import mat_ew_add
from .layers import ScaledDotProductAttention, SeqLinear, LayerNorm, Embedding

# ==========================================================================================================
# ============================================ Useful functions ============================================
# ==========================================================================================================

def split_heads(X: List[List[List[float]]], num_heads: int, head_dim: int) -> List[List[List[List[float]]]]:
    """
    Split input of shape [batch, seq_len, dim_model] into
    [num_heads, batch, seq_len, head_dim]
    """
    batch_size = len(X)
    seq_len = len(X[0])
    split = [[] for _ in range(num_heads)]  # num_heads groups

    for b in range(batch_size):
        for t in range(seq_len):
            token = X[b][t]
            for h in range(num_heads):
                start = h * head_dim
                end = start + head_dim
                if len(split[h]) <= b:
                    split[h].append([])  # Add batch index
                split[h][b].append(token[start:end])
    return split



def merge_heads(X: List[List[List[List[float]]]]) -> List[List[List[float]]]:
    """
    Merge from [num_heads, batch, seq_len, head_dim] to
    [batch, seq_len, dim_model]
    """
    num_heads = len(X)
    batch_size = len(X[0])
    seq_len = len(X[0][0])
    
    merged = []
    for b in range(batch_size):
        seq = []
        for t in range(seq_len):
            merged_token = []
            for h in range(num_heads):
                merged_token += X[h][b][t]
            seq.append(merged_token)
        merged.append(seq)
    return merged

def construct_mask(mask: List[List[bool]]) -> List[List[List[bool]]]:
    """
    Constructs a square attention mask per sample:
    result[i][j][k] = mask[i][j] and mask[i][k]

    Args:
        mask (List[List[bool]]): Batch of 1D token visibility masks.

    Returns:
        List[List[List[bool]]]: Batch of 2D attention masks.
    """
    if mask is None:
        return None
    result = []
    for sample in mask:
        sample_mask = []
        result.append(sample_mask)
        for i in range(len(sample)):
            if sample[i]:
                row = sample[:]  # shallow copy: reuse booleans
            else:
                row = [False] * len(sample)
            sample_mask.append(row)
    return result

def tensor3_ew_add(X: List[List[List[float]]], Y: List[List[List[float]]]) -> List[List[List[float]]]:
    """Element-wise addition: X + Y"""
    return [mat_ew_add(row_x, row_y) for row_x, row_y in zip(X, Y)]


# ==========================================================================================================
# ======================================= Your suffering begins here =======================================
# ==========================================================================================================


class MultiheadAttention(Module):
    def __init__(self, dim_model: int, num_heads: int) -> None:
        self.dim_model = dim_model
        self.num_heads = num_heads
        self.head_dim = dim_model // num_heads

        # Use Linear layers for projections
        self.q_proj = SeqLinear(dim_model, dim_model)
        self.k_proj = SeqLinear(dim_model, dim_model)
        self.v_proj = SeqLinear(dim_model, dim_model)
        self.o_proj = SeqLinear(dim_model, dim_model)

        # One attention layer per head
        self.attentions = [ScaledDotProductAttention() for _ in range(num_heads)]

    def forward(self, 
                query: List[List[List[float]]], 
                key  : List[List[List[float]]], 
                value: List[List[List[float]]], 
                mask : List[List[List[bool]]] = None
                ) -> List[List[List[float]]]:
        """Forward pass."""

        # Step 1: Project Q, K, V through linear layers
        Q = self.q_proj.forward(query)   # [batch, seq_len, dim_model]
        K = self.k_proj.forward(key)     # [batch, seq_len, dim_model]
        V = self.v_proj.forward(value)   # [batch, seq_len, dim_model]

        # Step 2: Split into heads: [num_heads, batch, seq_len, head_dim]
        Q_heads = split_heads(Q, self.num_heads, self.head_dim)
        K_heads = split_heads(K, self.num_heads, self.head_dim)
        V_heads = split_heads(V, self.num_heads, self.head_dim)

        # Step 3: Apply scaled dot-product attention per head
        attn_outputs = []
        for h in range(self.num_heads):
            out_h = self.attentions[h].forward(Q_heads[h], K_heads[h], V_heads[h], mask)
            attn_outputs.append(out_h)

        # Step 4: Merge heads back: [batch, seq_len, dim_model]
        merged = merge_heads(attn_outputs)

        # Step 5: Output projection
        output = self.o_proj.forward(merged)

        return output
    

    def backward(self, 
                 dY: List[List[List[float]]], 
                 alpha: float=0.01
                 ) -> Tuple[List[List[List[float]]], List[List[List[float]]], List[List[List[float]]]]:
        """Backward pass."""

        # Step 1: Backward through output projection
        dMerged = self.o_proj.backward(dY, alpha=alpha)

        # Step 2: Split gradients across heads
        dMerged_heads = split_heads(dMerged, self.num_heads, self.head_dim)

        # Step 3: Backward through each attention head
        dQ_heads = []
        dK_heads = []
        dV_heads = []
        for h in range(self.num_heads):
            dQ_h, dK_h, dV_h = self.attentions[h].backward(dMerged_heads[h], alpha=alpha)
            dQ_heads.append(dQ_h)
            dK_heads.append(dK_h)
            dV_heads.append(dV_h)

        # Step 4: Merge gradients back across heads
        dQ_merged = merge_heads(dQ_heads)
        dK_merged = merge_heads(dK_heads)
        dV_merged = merge_heads(dV_heads)

        # Step 5: Backward through Q, K, V projection layers
        dQuery = self.q_proj.backward(dQ_merged, alpha=alpha)
        dKey = self.k_proj.backward(dK_merged, alpha=alpha)
        dValue = self.v_proj.backward(dV_merged, alpha=alpha)

        return dQuery, dKey, dValue
    


class BertBlock(Module):
    def __init__(self, dim_model: int, num_heads: int, dim_ff: int) -> None:
        self.attention = MultiheadAttention(dim_model, num_heads)
        self.norm1 = LayerNorm(dim_model)

        self.ffn1 = SeqLinear(dim_model, dim_ff)
        self.ffn2 = SeqLinear(dim_ff, dim_model)

        self.norm2 = LayerNorm(dim_model)

    def forward(self, X: List[List[List[float]]], M: List[List[List[bool]]] = None) -> List[List[List[float]]]:
        # Save input for backward (residual connection)
        self.X = X

        # Step 1: Multi-head self-attention (Q=K=V=X)
        attn_out = self.attention.forward(X, X, X, M)

        # Step 2: Add & Norm 1 (residual connection)
        add1 = tensor3_ew_add(X, attn_out)
        norm1_out = self.norm1.forward(add1)

        # Save for backward (residual connection)
        self.norm1_out = norm1_out

        # Step 3: Feed-forward network (linear activation assumed)
        ffn_out = self.ffn1.forward(norm1_out)
        ffn_out = self.ffn2.forward(ffn_out)

        # Step 4: Add & Norm 2 (residual connection)
        add2 = tensor3_ew_add(norm1_out, ffn_out)
        norm2_out = self.norm2.forward(add2)

        return norm2_out

    def backward(self, dY: List[List[List[float]]], alpha: float = 0.01) -> List[List[List[float]]]:
        # dY: [batch_size, seq_len, dim_model]

        # Step 1: Backward through norm2
        dAdd2 = self.norm2.backward(dY, alpha=alpha)

        # Step 2: Residual splits gradient to both norm1_out and ffn output
        dFFN_out = dAdd2
        dNorm1_residual = dAdd2

        # Step 3: Backward through FFN (ffn2 then ffn1)
        dFFN1_out = self.ffn2.backward(dFFN_out, alpha=alpha)
        dNorm1_from_ffn = self.ffn1.backward(dFFN1_out, alpha=alpha)

        # Step 4: Accumulate gradients at norm1 output
        dNorm1_total = tensor3_ew_add(dNorm1_residual, dNorm1_from_ffn)

        # Step 5: Backward through norm1
        dAdd1 = self.norm1.backward(dNorm1_total, alpha=alpha)

        # Step 6: Residual splits gradient to both X and attention output
        dAttn_out = dAdd1
        dX_residual = dAdd1

        # Step 7: Backward through attention (self-attention: Q=K=V=X)
        dQ, dK, dV = self.attention.backward(dAttn_out, alpha=alpha)

        # Step 8: Since Q=K=V=X, sum their gradients
        dX = tensor3_ew_add(tensor3_ew_add(dQ, dK), dV)

        # Step 9: Add residual gradient
        dX = tensor3_ew_add(dX, dX_residual)

        return dX


class Bert(Model):
    def __init__(self, vocab_size: int, max_len: int, dim_model: int, num_heads: int, dim_ff: int, num_layers: int, segment_size: int = 2) -> None:
        # Embeddings
        self.token_embedding    = Embedding(vocab_size, dim_model)
        self.position_embedding = Embedding(max_len, dim_model)
        self.segment_embedding  = Embedding(segment_size, dim_model)

        # Transformer blocks
        self.blocks = [BertBlock(dim_model, num_heads, dim_ff) for _ in range(num_layers)]

    def forward(
        self,
        token_ids  : List[List[int]],               # token IDs: [batch, seq_len]
        segment_ids: List[List[int]],               # segment IDs: [batch, seq_len]
        mask       : List[List[List[bool]]] = None  # attention mask: [batch, seq_len, seq_len]
    ) -> List[List[List[float]]]:
        
        batch_size, seq_len = len(token_ids), len(token_ids[0]) 

        # Position indices
        pos_ids = [[i for i in range(seq_len)] for _ in range(batch_size)]

        # Masks
        M = construct_mask(mask)

        # Step 1: Generate embeddings
        tok_emb = self.token_embedding.forward(token_ids)    # [batch, seq_len, dim_model]
        pos_emb = self.position_embedding.forward(pos_ids)   # [batch, seq_len, dim_model]
        seg_emb = self.segment_embedding.forward(segment_ids) # [batch, seq_len, dim_model]

        # Step 2: Combine embeddings (element-wise addition)
        X = tensor3_ew_add(tensor3_ew_add(tok_emb, pos_emb), seg_emb)

        # Step 3: Pass through transformer blocks sequentially
        for block in self.blocks:
            X = block.forward(X, M)

        return X

    def backward(self, dY: List[List[List[float]]], alpha: float = 0.01) -> None:
        # Step 1: Backward through blocks in reverse order
        for block in reversed(self.blocks):
            dY = block.backward(dY, alpha=alpha)

        # Step 2: Backward through embedding layers (updates weights)
        self.token_embedding.backward(dY, alpha=alpha)
        self.position_embedding.backward(dY, alpha=alpha)
        self.segment_embedding.backward(dY, alpha=alpha)
