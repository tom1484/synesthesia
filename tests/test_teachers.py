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
