import timm


def froze_backbone(model, layer, kwargs):
    if isinstance(model, timm.models.vision_transformer.VisionTransformer):
        attn_only = kwargs.get("attn_only", False)
        froze_vit_backbone(model, train_layer_num=layer, attn_only=attn_only)
    elif isinstance(model, timm.models.resnet.ResNet):
        # print("ResNet model, no need to froze backbone, pass")
        if layer != -1:
            froze_resnet_backbone(model)
            print("will only train last fc layer")
    else:
        print(type(model), "wont froze backbone, pass")
        # raise NotImplementedError("only support ViT-based model now")

    print("***********************trainable layers ***********************")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name)
    print("***********************Fixed layers ***********************")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            print(name)


def froze_swin_backbone(model, layer=None, **kwargs):
    """
    froze all
    """
    # print("froze swin backbone, currently only tune for head layer")
    # for n, p in model.named_parameters():
    #     if "head" in n:
    #         p.requires_grad = True
    #     else:
    #         p.requires_grad = False

    for n, p in model.named_parameters():
        p.requires_grad = False

    # init classifer layer
    for name, param in model.classifier.named_parameters():
        param.requires_grad = True
    # for name, param in model.swin.layernorm
    model.swin.layernorm.requires_grad = True

    if layer == 'all':
        layer = len(model.swin.encoder.layers)

    if layer is not None:
        blocks = model.swin.encoder.layers
        attn_only = kwargs.get("attn_only", False)
        if attn_only:
            print("only tune attn layer and is", layer, "layer")
            for layer in blocks[-layer:]:
                for name, param in layer.named_parameters():
                    if "attn." in name:
                        param.requires_grad = True
        else:
            for layer in blocks[-layer:]:
                for name, param in layer.named_parameters():
                    param.requires_grad = True

        # param.requires_grad = True


def froze_resnet_backbone(model):
    """
    froze all
    """
    for n, p in model.named_parameters():
        if "fc" not in n:
            p.requires_grad = False
        else:
            p.requires_grad = True


def froze_vit_backbone(model, train_layer_num=0, attn_only=False):
    if train_layer_num == "all":
        train_layer_num = len(model.blocks)
    else:
        train_layer_num = int(train_layer_num)

    if (
        train_layer_num >= len(model.blocks) or train_layer_num == -1
    ):  # all layers and 0 means linear and other means last N layer will be trainable
        train_layer_num = len(model.blocks)

    for n, p in model.named_parameters():
        p.requires_grad = False

    if train_layer_num != 0:
        if attn_only:
            print("only tune attn layer and is", train_layer_num, "layer")
            for layer in model.blocks[-train_layer_num:]:
                for name, param in layer.named_parameters():
                    if "attn." in name:
                        param.requires_grad = True

        else:
            for layer in model.blocks[-train_layer_num:]:
                for name, param in layer.named_parameters():
                    param.requires_grad = True

    for name, param in model.fc_norm.named_parameters():
        param.requires_grad = True
    for name, param in model.head.named_parameters():
        param.requires_grad = True
