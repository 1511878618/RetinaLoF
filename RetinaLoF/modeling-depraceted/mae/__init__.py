"""
Code from https://github.com/facebookresearch/mae

little changes 

"""

from .models_mae import mae_vit_base_patch16, mae_vit_huge_patch14, mae_vit_large_patch16,MaskedAutoencoderViT
from . import models_vit
from .util.pos_embed import interpolate_pos_embed
import torch
from timm.layers import trunc_normal_
from torch import nn 


def get_mae_pretrain_model(pretrain_path, model_name, num_classes=2, drop_path=0.1, global_pool=True):
    """
    get_mae_pretrain_model 
    currently, model_name should be one of ["vit_base_patch16", "vit_large_patch16", "vit_huge_patch14"]

    Args:
        pretrain_path (_type_): _description_
        model_name (_type_): _description_
        num_classes (int, optional): _description_. Defaults to 2.
        drop_path (float, optional): _description_. Defaults to 0.1.
        global_pool (bool, optional): _description_. Defaults to True.
    """

    model = models_vit.__dict__[model_name](
        num_classes=num_classes,
        drop_path_rate=drop_path,
        global_pool=global_pool,
    )
    if pretrain_path:   
        checkpoint = torch.load(pretrain_path, map_location='cpu')
        print(f"Load pre-trained checkpoint from: {pretrain_path}" )
        checkpoint_model = checkpoint['model']
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

        # interpolate position embedding
        interpolate_pos_embed(model, checkpoint_model)

        # load pre-trained model
        msg = model.load_state_dict(checkpoint_model, strict=False)
        print(msg)

        if global_pool:
            assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        else:
            assert set(msg.missing_keys) == {'head.weight', 'head.bias'}

        # manually initialize fc layer
        trunc_normal_(model.head.weight, std=2e-5)
    return model 

class MAEFaceCAD(nn.Module):
    def __init__(self,pretrain_path=None, model_name="vit_large_patch16",num_class=2, **hparams):
        super().__init__()

        self.model = get_mae_pretrain_model(pretrain_path, model_name=model_name, num_classes=num_class, drop_path=0.1, global_pool=True)

        if hparams["layer"] is not None and hparams["attn_only"] is not None and pretrain_path is not None:
            self.hparams = hparams
            self._init_frozen_params()

    def forward(self, x):
        x = self.model(x)
        return x
    
    def _init_frozen_params(self):
        train_layer_num = self.hparams["layer"]
        attn_only = self.hparams["attn_only"]

        if train_layer_num == "all":
            train_layer_num = len(self.model.blocks)
        else:
            train_layer_num = int(train_layer_num)

        if train_layer_num >= len(self.model.blocks) or train_layer_num == -1:  # all layers and 0 means linear and other means last N layer will be trainable
            train_layer_num = len(self.model.blocks)


        for n, p in self.model.named_parameters():
            p.requires_grad = False

        if train_layer_num != 0:
            if attn_only:
                print("only tune attn layer and is", train_layer_num, "layer")
                for layer in self.model.blocks[-train_layer_num:]:
                    for name, param in layer.named_parameters():

                        if "attn." in name:
                            param.requires_grad = True

            else:
                for layer in self.model.blocks[-train_layer_num:]:
                    for name, param in layer.named_parameters():
                        param.requires_grad = True
        
        for name, param in self.model.fc_norm.named_parameters():
            param.requires_grad = True
        for name, param in self.model.head.named_parameters():
            param.requires_grad = True      

        print("***********************trainable layers ***********************")
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(name)
        print("***********************Fixed layers ***********************")
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                print(name)

# __all__ = [
#     "MAEFaceCAD",
#     "get_mae_pretrain_model"
# ]
