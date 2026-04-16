# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# timm: https://github.com/rwightman/pytorch-image-models/tree/master/timm
# DeiT: https://github.com/facebookresearch/deit
# --------------------------------------------------------

from functools import partial

import torch
import torch.nn as nn

import timm.models.vision_transformer
from torch.nn import functional as F

def ViT_attn_wrapper(obj):
    def forward(x):
        B, N, C = x.shape
        qkv = obj.qkv(x).reshape(B, N, 3, obj.num_heads, obj.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = obj.q_norm(q), obj.k_norm(k)

        if obj.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=obj.attn_drop.p,
            )
        else:
            q = q * obj.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = obj.attn_drop(attn)
            x = attn @ v
            obj.attn_map = attn

        x = x.transpose(1, 2).reshape(B, N, C)
        x = obj.proj(x)
        x = obj.proj_drop(x)
        return x
    return forward

class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """ Vision Transformer with support for global average pooling
    """
    def __init__(self, global_pool=False, **kwargs):
        super(VisionTransformer, self).__init__(**kwargs)

        self.global_pool = global_pool
        if self.global_pool:
            norm_layer = kwargs['norm_layer']
            embed_dim = kwargs['embed_dim']
            self.fc_norm = norm_layer(embed_dim)

            del self.norm  # remove the original norm
        # self.head = torch.nn.Sequential(torch.nn.BatchNorm1d(self.head.in_features, affine=False, eps=1e-6), self.head)
    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)
        return x 
    
    def forward_head(self, x, pre_logits: bool = False):
        if self.global_pool:
            x = x[:, 1:, :].mean(dim=1)  # global pool without cls token
            # print(x.shape)
            outcome = self.fc_norm(x)
        else:
            x = self.norm(x)
            outcome = x[:, 0]
        return self.head(outcome)


    def getAttentionMap(self, x, return_pred=False):
        with torch.no_grad():
            for block in self.blocks:
                block.attn.forward = ViT_attn_wrapper(block.attn)

            o = self.forward(x)
            attn_map_list = []
            for block in self.blocks:
                attn_map_list.append(block.attn.attn_map)
            stakced_map = torch.stack(attn_map_list)  # (layer, bn, h, w)
        if return_pred:
            return stakced_map, o
        else:
            return stakced_map


def vit_base_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_large_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16, embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_huge_patch14(**kwargs):
    model = VisionTransformer(
        patch_size=14, embed_dim=1280, depth=32, num_heads=16, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model