import pytest

torch = pytest.importorskip("torch")

from dml.encoders.student import DistillStudent  # noqa: E402
from dml.encoders.translators import LightConvHead  # noqa: E402
from dml.encoders.vit import ViT  # noqa: E402
from dml.losses.distill import distill_loss  # noqa: E402


def test_vit_tiny_matches_deit_tiny_size():
    vit = ViT("vit_tiny")
    # DeiT-Tiny is 5.72 M parameters with its 1000-class head (193 k); 5,524,416 without.
    assert sum(p.numel() for p in vit.parameters()) == 5_524_416
    assert vit.feature_size == (192, 14, 14)


def test_vit_accepts_uint8_hwc_and_chw():
    vit = ViT("vit_tiny").eval()
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    with torch.no_grad():
        a = vit(images)
        b = vit(images.permute(0, 3, 1, 2))
    assert a.shape == (2, 197, 192) and torch.allclose(a, b)


@pytest.mark.parametrize("source,target", [((192, 14, 14), (1024, 16, 16)), ((192, 14, 14), (768, 14, 14))])
def test_light_conv_head_shapes(source, target):
    head = LightConvHead(source, target)
    out = head(torch.randn(3, source[1] * source[2], source[0]))
    assert out.shape == (3, target[1] * target[2], target[0])


def test_light_conv_head_rejects_unsupported_sizes():
    with pytest.raises(NotImplementedError):
        LightConvHead((192, 14, 14), (256, 64, 64))


def test_student_and_loss():
    student = DistillStudent({"dino.v2": (1024, 16, 16), "clip": (768, 16, 16)})
    images = torch.randint(0, 256, (2, 224, 224, 3), dtype=torch.uint8)
    pred = student(images)
    assert pred["dino.v2"].shape == (2, 256, 1024) and pred["clip"].shape == (2, 256, 768)
    target = {k: v.detach().clone() for k, v in pred.items()}
    zero = distill_loss(pred, target)
    assert float(zero["main"]) < 1e-5 and float(zero["mse"]) == 0.0
    noisy = distill_loss(pred, {k: torch.randn_like(v) for k, v in pred.items()})
    assert abs(float(noisy["main"]) - (0.9 * float(noisy["cos"]) + 0.1 * float(noisy["l1"]))) < 1e-5
    assert set(noisy) >= {"cos/dino.v2", "l1/clip", "mse/clip"}
    noisy["main"].backward()
    assert student.encoder.patch_embed.weight.grad is not None
