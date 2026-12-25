import pytest
import torch

from inception import InceptionV3
from inception.model import GridReductionA, GridReductionB, InceptionA, InceptionB, InceptionC


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return InceptionV3(num_classes=4).eval()


def test_forward_gives_one_logit_per_class(model):
    with torch.no_grad():
        out = model(torch.rand(2, 3, 299, 299))
    assert out.shape == (2, 4)
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    "block, in_shape, out_shape",
    [
        (lambda: InceptionA(192, 32), (192, 35, 35), (256, 35, 35)),
        (lambda: InceptionA(288, 64), (288, 35, 35), (288, 35, 35)),
        (lambda: GridReductionA(288), (288, 35, 35), (768, 17, 17)),
        (lambda: InceptionB(768, 128), (768, 17, 17), (768, 17, 17)),
        (lambda: GridReductionB(768), (768, 17, 17), (1280, 8, 8)),
        (lambda: InceptionC(1280), (1280, 8, 8), (2048, 8, 8)),
        (lambda: InceptionC(2048), (2048, 8, 8), (2048, 8, 8)),
    ],
)
def test_block_shapes(block, in_shape, out_shape):
    with torch.no_grad():
        y = block().eval()(torch.rand(1, *in_shape))
    assert tuple(y.shape[1:]) == out_shape


def test_inception_c_pool_branch_keeps_8x8():
    """Regression test for the 2025 Inception-C bug.

    The pooling branch used avg_pool2d(kernel_size=3, stride=2) with no
    padding, which shrinks 8x8 to 3x3, so its output could not be
    concatenated with the other 8x8 branches. It must be stride 1, padding 1.
    """
    block = InceptionC(1280).eval()
    with torch.no_grad():
        y = block(torch.rand(1, 1280, 8, 8))
    assert y.shape == (1, 2048, 8, 8)
    pooled = torch.nn.functional.avg_pool2d(torch.rand(1, 1280, 8, 8), kernel_size=3, stride=2)
    assert pooled.shape[-1] == 3  # what the buggy version produced


def test_backward_reaches_the_stem(model):
    model.train()
    x = torch.rand(2, 3, 299, 299)
    loss = torch.nn.functional.cross_entropy(model(x), torch.tensor([0, 3]))
    loss.backward()
    first_conv = model.stem[0].conv.weight
    assert first_conv.grad is not None and first_conv.grad.abs().sum() > 0
    model.zero_grad()
    model.eval()


def test_parameter_count(model):
    # 23.8 M is the count the 2025 Lightning run printed for this model.
    params = sum(p.numel() for p in model.parameters())
    assert round(params / 1e6, 1) == 23.8
