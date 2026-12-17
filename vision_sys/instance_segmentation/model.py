"""Mask R-CNN baseline and a custom lightweight mask predictor."""
import torch
from torch import nn
import torchvision
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNN, MaskRCNNPredictor
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops.misc import FrozenBatchNorm2d


class LightweightMaskPredictor(nn.Module):
    """Upsample ROI features, refine them with depthwise-separable convolution,
    and produce one mask-logit channel per class.

    Input: [N, 256, 14, 14]; output: [N, num_classes, 28, 28].
    The residual refinement is inexpensive relative to a dense 3x3 convolution.
    """
    def __init__(self, in_channels=256, hidden_channels=128, num_classes=7):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, hidden_channels, 2, stride=2)
        self.depthwise = nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1,
                                   groups=hidden_channels)
        self.pointwise = nn.Conv2d(hidden_channels, hidden_channels, 1)
        self.activation = nn.ReLU(inplace=False)
        self.class_logits = nn.Conv2d(hidden_channels, num_classes, 1)
        self.reset_parameters()

    def reset_parameters(self):
        for layer in (self.upsample, self.depthwise, self.pointwise):
            nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        nn.init.normal_(self.class_logits.weight, std=0.001)
        nn.init.zeros_(self.class_logits.bias)

    def forward(self, features):
        upsampled = self.activation(self.upsample(features))
        refinement = self.activation(self.depthwise(upsampled))
        refinement = self.pointwise(refinement)
        return self.class_logits(self.activation(upsampled + refinement))


def build_model(num_classes, variant="custom", pretrained=True, image_size=432,
                trainable_backbone_layers=3, smoke_test=False, load_weights=True):
    """Build comparable Mask R-CNN variants.

    Both use identical ResNet50-FPN, RPN, box predictor, and ROI mask feature head.
    Both receive class-specific predictors initialized from scratch. If pretrained,
    both start from the same publicly available COCO weights for shared modules.
    Only the mask predictor architecture changes.
    """
    if num_classes < 2:
        raise ValueError("num_classes includes background and at least one foreground class")
    if variant not in {"baseline", "custom"}:
        raise ValueError("variant must be baseline or custom")
    if image_size < 64:
        raise ValueError("image_size must be at least 64")
    kwargs = {"min_size": image_size, "max_size": image_size}
    if smoke_test:
        # Shorten the forward pass only for architecture verification.
        kwargs.update(rpn_pre_nms_top_n_train=128, rpn_post_nms_top_n_train=64,
                      rpn_pre_nms_top_n_test=64, rpn_post_nms_top_n_test=32,
                      box_batch_size_per_image=64, box_detections_per_img=10)
    if pretrained and load_weights:
        weights = MaskRCNN_ResNet50_FPN_Weights.COCO_V1
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=weights, trainable_backbone_layers=trainable_backbone_layers, **kwargs
        )
    elif pretrained:
        # Reconstruct the COCO-pretrained topology for checkpoint loading
        # without downloading weights. COCO_V1 uses FrozenBatchNorm2d eps=0.
        backbone = resnet_fpn_backbone(
            backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d,
            trainable_layers=trainable_backbone_layers,
        )
        for layer in backbone.modules():
            if isinstance(layer, FrozenBatchNorm2d):
                layer.eps = 0.0
        model = MaskRCNN(backbone, num_classes=num_classes, **kwargs)
    else:
        # No downloads; random weights are for smoke tests, not the main experiment.
        model = torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=num_classes, **kwargs
        )

    box_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(box_features, num_classes)

    mask_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    if variant == "baseline":
        model.roi_heads.mask_predictor = MaskRCNNPredictor(mask_features, 256, num_classes)
        # Match the custom predictor's output-logit initialization so the
        # initial loss is not dominated by different classifier scales.
        nn.init.normal_(model.roi_heads.mask_predictor.mask_fcn_logits.weight, std=0.001)
        nn.init.zeros_(model.roi_heads.mask_predictor.mask_fcn_logits.bias)
    else:
        model.roi_heads.mask_predictor = LightweightMaskPredictor(mask_features, 128, num_classes)
    return model


def count_parameters(module, trainable_only=False):
    return sum(p.numel() for p in module.parameters() if not trainable_only or p.requires_grad)
