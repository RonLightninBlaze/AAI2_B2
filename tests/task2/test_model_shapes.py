import pytest
import torch
from torch import nn
from model.cnn import ConnectivityCNN, count_parameters


def test_forward_shape_and_parameter_count():
    model = ConnectivityCNN()
    out = model(torch.randn(4, 1, 116, 116))
    assert out.shape == (4, 2)
    assert torch.isfinite(out).all()
    assert count_parameters(model) == 16434
    assert not any(isinstance(m, nn.BatchNorm2d) for m in model.modules())


def test_raw_logits_no_hidden_softmax():
    model = ConnectivityCNN().eval()
    with torch.no_grad():
        model.classifier.weight.zero_()
        model.classifier.bias.copy_(torch.tensor([-3.0, 5.0]))
        result = model(torch.randn(3, 1, 116, 116))
    # Controlled negative/>1 outputs prove the actual forward path is unbounded.
    torch.testing.assert_close(result, torch.tensor([[-3., 5.]]).repeat(3, 1))
    assert not torch.allclose(result.sum(1), torch.ones(3))


@pytest.mark.parametrize("shape", [(4,116,116), (4,2,116,116), (4,1,3,116)])
def test_invalid_input_shape(shape):
    with pytest.raises(ValueError):
        ConnectivityCNN()(torch.randn(*shape))


def test_dtype_guard_and_adaptive_spatial_shape():
    model = ConnectivityCNN()
    with pytest.raises(TypeError):
        model(torch.randn(4,1,116,116,dtype=torch.float64))
    assert model(torch.randn(2,1,24,28)).shape == (2,2)


def test_dropout_eval_is_deterministic():
    model, x = ConnectivityCNN(), torch.randn(6,1,116,116)
    with torch.no_grad():
        model.eval()
        assert torch.equal(model(x), model(x))
        model.train()
        draws = [model(x) for _ in range(4)]
        assert any(not torch.equal(draws[0], other) for other in draws[1:])
