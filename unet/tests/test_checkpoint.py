import pytest
import torch

from unet.model import UNet
from unet.train import load_initial_weights, save_checkpoint


def test_checkpoint_reproduces_predictions_and_preserves_source(tmp_path):
    torch.set_num_threads(2)
    source = UNet().eval()
    path = tmp_path / "best.pt"
    save_checkpoint(path, source, 17, 0.8, {})
    contents = path.read_bytes()
    model = UNet().eval()
    assert load_initial_weights(model, path) == 17
    x = torch.rand(1, 1, 32, 32)
    with torch.no_grad():
        assert torch.equal(source(x), model(x))
    optimizer = torch.optim.AdamW(model.parameters())
    assert not optimizer.state
    assert path.read_bytes() == contents


def test_incompatible_checkpoint_fails(tmp_path):
    path = tmp_path / "wrong.pt"
    torch.save({"model_state_dict": {"wrong.weight": torch.zeros(1)}}, path)
    with pytest.raises(RuntimeError):
        load_initial_weights(UNet(), path)
    torch.save({}, path)
    with pytest.raises(ValueError, match="model_state_dict"):
        load_initial_weights(UNet(), path)
