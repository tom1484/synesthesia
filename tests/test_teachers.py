"""Teacher wrappers on tiny random models (no downloads). Needs transformers, so these
tests run only in an environment like the feature-extraction one."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from dml.teachers.base import ViTTeacher  # noqa: E402
from dml.teachers.clip import CLIP  # noqa: E402
from dml.teachers.dinov2 import DINOv2  # noqa: E402

TINY = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            patch_size=14, image_size=224)


def build(cls, model):
    teacher = cls.__new__(cls)  # skip from_pretrained
    ViTTeacher.__init__(teacher, model, (0.5, 0.5, 0.5), (0.25, 0.25, 0.25), "tiny", "cpu")
    return teacher


@pytest.mark.parametrize("cls,model", [
    (DINOv2, lambda: transformers.Dinov2Model(transformers.Dinov2Config(**TINY))),
    (CLIP, lambda: transformers.CLIPVisionModel(transformers.CLIPVisionConfig(**TINY))),
])
def test_tokens_cover_the_whole_224_image(cls, model):
    teacher = build(cls, model())
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    tokens, cls_token = teacher(images)
    assert tokens.shape == (2, 16, 16, 32) and cls_token.shape == (2, 32)
    hidden = teacher.model(pixel_values=teacher.preprocess(images)).last_hidden_state
    assert torch.allclose(tokens.reshape(2, 256, 32), hidden[:, 1:], atol=1e-5)
    assert teacher.describe()["kind"] == cls.kind


def test_preprocess_normalizes_without_resizing():
    teacher = build(DINOv2, transformers.Dinov2Model(transformers.Dinov2Config(**TINY)))
    images = torch.full((1, 224, 224, 3), 255, dtype=torch.uint8)
    x = teacher.preprocess(images)
    assert x.shape == (1, 3, 224, 224) and torch.allclose(x, torch.full_like(x, 2.0))


def tiny_depth_anything():
    backbone = transformers.Dinov2Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2, patch_size=14,
        image_size=224, out_features=["stage1", "stage2", "stage3", "stage4"], reshape_hidden_states=False)
    config = transformers.DepthAnythingConfig(backbone_config=backbone, reassemble_hidden_size=32,
                                              neck_hidden_sizes=[8, 16, 32, 32], fusion_hidden_size=16,
                                              head_hidden_size=8, patch_size=14)
    return transformers.DepthAnythingForDepthEstimation(config)


def test_depth_anything_pools_head_features_to_the_patch_grid():
    from dml.teachers.depth_anything import DepthAnythingV2
    teacher = build(DepthAnythingV2, tiny_depth_anything())
    teacher._features = {}
    teacher.model.head.activation1.register_forward_hook(
        lambda module, inputs, output: teacher._features.__setitem__("head", output))
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    tokens, cls_token = teacher(images)
    c = teacher.model.config.head_hidden_size  # 32 in the Large model, 8 here
    assert tokens.shape == (2, 16, 16, c) and cls_token.shape == (2, c)
    # token (i, j) is the mean of the head map over pixel block [14i:14i+14, 14j:14j+14]
    teacher.model(pixel_values=teacher.preprocess(images))
    head = teacher._features.pop("head")
    assert head.shape == (2, c, 224, 224)
    assert torch.allclose(tokens[1, 3, 5], head[1, :, 42:56, 70:84].mean(dim=(1, 2)), atol=1e-5)
    assert torch.allclose(cls_token, tokens.mean(dim=(1, 2)), atol=1e-6)
