import torch
import torch.nn as nn
import timm
import open_clip
import torchvision.transforms as T
from timm.data import create_transform
from transformers import AutoImageProcessor, AutoModel


class HGFeatureExtractor(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)

    def forward(self, pixel_values):
        outputs = self.model(pixel_values=pixel_values)
        if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
            return outputs.pooler_output
        else:
            return outputs.last_hidden_state[:, 0, :]


# 2) Processor as dataset transform
class HFTransform:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, image):
        return self.processor(image, return_tensors="pt")["pixel_values"].squeeze(0)




def get_transform(mean, std, resize=256, crop_size=224):
    print(f"Using resize: {resize}, crop_size: {crop_size}, mean: {mean}, std: {std}")
    """Get the transformation for ViT models."""
    return T.Compose(
        [
            T.Resize(resize),
            T.CenterCrop(crop_size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ]
    )


def build_vit_extractor(device, model_name="vit_base_patch16_224", **kwargs):
    model = timm.create_model(model_name, pretrained=True)
    # mean = model.default_cfg['mean']
    # std = model.default_cfg['std']
    # if 'test_input_size' in model.default_cfg:
    #     resize = model.default_cfg['test_input_size'][-1]
    # else:
    #     resize = model.default_cfg['input_size'][-1]
    # if "test_crop_pct" in model.default_cfg:
    #     crop_pct = model.default_cfg['test_crop_pct']
    # else:
    #     crop_pct = model.default_cfg['crop_pct']
    # print(crop_pct)
    # print(model.default_cfg)
    # crop_size = int(resize * crop_pct)

    # Extract the default config
    cfg = model.default_cfg

    print(cfg)
    # Create transform using model config
    test_transform = create_transform(
        input_size=cfg["input_size"],
        is_training=False,
        mean=cfg["mean"],
        std=cfg["std"],
        interpolation=cfg["interpolation"],
        crop_pct=cfg["crop_pct"],
        crop_mode=cfg.get("crop_mode", "center"),  # some older models may not have this
    )
    print(test_transform)
    if not hasattr(model, "head"):
        raise ValueError(
            f"Model {model_name} does not have a head attribute. Ensure it's a valid ViT model."
        )
    model.head = nn.Identity()
    model.to(device).eval()
    return model, test_transform


def build_hugginface_model(device, model_name="facebook/ijepa_vitg16_22k", **kwargs):
    model = HGFeatureExtractor(model_name).to(device)
    model.to(device).eval()
    transforms = HFTransform(AutoImageProcessor.from_pretrained(model_name))
    return model, transforms

def build_resnet_extractor(device, model_name="resnet18", **kwargs):
    """Build a ResNet18 feature extractor."""
    model = timm.create_model(model_name, pretrained=True)
    # Extract the default config
    cfg = model.default_cfg

    # Create transform using model config
    test_transform = create_transform(
        input_size=cfg["input_size"],
        is_training=False,
        mean=cfg["mean"],
        std=cfg["std"],
        interpolation=cfg["interpolation"],
        crop_pct=cfg["crop_pct"],
        crop_mode=cfg.get("crop_mode", "center"),  # some older models may not have this
    )
    print(test_transform)
    model.fc = nn.Identity()
    model.to(device).eval()
    return model, test_transform


def build_openclip_extractor(
    device, inner_model_name="ViT-B-32", pretrain="laion400m_e32", **kwargs
):
    """Build an OpenCLIP feature extractor."""

    model, _, preprocess = open_clip.create_model_and_transforms(
        inner_model_name, pretrained=pretrain
    )
    model.to(device).eval()
    return model.encode_image, preprocess


def get_model(model_name, device, **kwargs):
    """Get a model and its transform based on model name."""
    if model_name == "resnet18":
        return build_resnet_extractor(device, model_name="resnet18")
    elif model_name == "resnet101":
        return build_resnet_extractor(device, model_name="resnet101")
    elif "resnet" in model_name:
        return build_resnet_extractor(device, model_name=model_name)
    elif model_name == "vit_base_patch16_224":
        return build_vit_extractor(device, model_name="vit_base_patch16_224")
    elif model_name == "vit_small_patch16_224.dino":
        return build_vit_extractor(device, model_name="vit_small_patch16_224.dino")
    elif model_name == "vit_small_patch14_dinov2.lvd142m":
        return build_vit_extractor(device, model_name="vit_small_patch14_dinov2.lvd142m")
    elif model_name == "vit_giant_patch14_dinov2.lvd142m":
        return build_vit_extractor(device, model_name="vit_giant_patch14_dinov2.lvd142m")
    elif model_name == "facebook/ijepa_vitg16_22k":
        return build_hugginface_model(device, model_name="facebook/ijepa_vitg16_22k")
    elif model_name == 'facebook/dinov3-vits16-pretrain-lvd1689m':
        return build_hugginface_model(device, model_name="facebook/dinov3-vits16-pretrain-lvd1689m")
    elif model_name == 'facebook/dinov3-vitl16-pretrain-lvd1689m':
        return build_hugginface_model(device, model_name="facebook/dinov3-vitl16-pretrain-lvd1689m")
    elif model_name == 'facebook/dinov3-vith16plus-pretrain-lvd1689m':
        return build_hugginface_model(device, model_name="facebook/dinov3-vith16plus-pretrain-lvd1689m")
    elif model_name.startswith("openclip_"):
        return build_openclip_extractor(device, **kwargs)
    else:
        raise ValueError(f"Model {model_name} not supported")
