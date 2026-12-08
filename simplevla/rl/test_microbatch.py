import pytest
import torch

from simplevla.rl.data import collate_encoded_decisions
from simplevla.rl.loss import clipped_surrogate
from simplevla.rl.update import ds_config


def test_multimodal_padding_preserves_response_alignment_and_image_order():
    encoded = [
        dict(input_ids=torch.tensor([[10, 11, 12, 3, 4]]), attention_mask=torch.ones(1, 5, dtype=torch.long),
             mm_token_type_ids=torch.tensor([[1, 0, 0, 0, 0]]), pixel_values=torch.tensor([[1.], [2.]]),
             image_grid_thw=torch.tensor([[1, 2, 2]])),
        dict(input_ids=torch.tensor([[20, 21, 5]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
             mm_token_type_ids=torch.tensor([[1, 0, 0]]), pixel_values=torch.tensor([[3.]]),
             image_grid_thw=torch.tensor([[1, 1, 1]]))]
    rows = [dict(response_ids=[3, 4], response_logprobs=[-.3, -.4], response_mask=[1, 1], advantage=1.),
            dict(response_ids=[5], response_logprobs=[-.5], response_mask=[1], advantage=-1.)]
    features, targets = collate_encoded_decisions(encoded, rows, 99)
    assert features['input_ids'].tolist() == [[10, 11, 12, 3, 4], [99, 99, 20, 21, 5]]
    assert features['attention_mask'].tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]]
    assert features['mm_token_type_ids'].tolist() == [[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]]
    assert features['pixel_values'].flatten().tolist() == [1., 2., 3.]
    assert features['image_grid_thw'].tolist() == [[1, 2, 2], [1, 1, 1]]
    assert targets['response_ids'].tolist() == [[3, 4], [0, 5]]
    assert targets['mask'].tolist() == [[1., 1.], [0., 1.]]
    assert targets['advantages'].shape == (2, 1)
    # Input positions selected by logits_to_keep=width+1 predict targets after causal shift.
    assert features['input_ids'][:, -2:][targets['mask'].bool()].tolist() == [3, 4, 5]
    _, padded = collate_encoded_decisions(encoded, rows, 99, [False, True])
    assert padded['mask'][1].sum() == 0


@pytest.mark.parametrize('micro', [1, 2, 4])
def test_global_token_loss_is_independent_of_microbatch_and_padding(micro):
    sizes = [2, 5, 1, 3, 4, 1, 2]
    advantages = [1., -1., 1., -.5, .7, -1., 1.]
    total = sum(sizes)
    parameter = torch.tensor(.01, requires_grad=True)
    reference = sum(clipped_surrogate(parameter.expand(n), torch.zeros(n), a, torch.ones(n))[0]
                    for n, a in zip(sizes, advantages)) / total
    expected = torch.autograd.grad(reference, parameter)[0]
    world = 2
    accumulation = (len(sizes) + world * micro - 1) // (world * micro)
    gradients = []
    for rank in range(world):
        p = torch.tensor(.01, requires_grad=True)
        for step in range(accumulation):
            indices = [(step * world + rank) * micro + i for i in range(micro)]
            width = max(sizes[min(i, len(sizes)-1)] for i in indices)
            mask = torch.zeros(micro, width)
            adv = torch.tensor([advantages[min(i, len(sizes)-1)] for i in indices])[:, None]
            for row, index in enumerate(indices):
                if index < len(sizes):
                    mask[row, -sizes[index]:] = 1
            loss, _ = clipped_surrogate(p.expand(micro, width), torch.zeros(micro, width), adv, mask)
            # Engine GAS division followed by distributed averaging.
            (loss * (world * accumulation / total) / accumulation).backward()
        gradients.append(p.grad)
    assert (sum(gradients) / world).item() == pytest.approx(expected.item())
    config = ds_config(dict(max_grad_norm=1., micro_batch_per_gpu=micro), accumulation)
    assert config['train_micro_batch_size_per_gpu'] == micro
    assert config['train_batch_size'] == world * micro * accumulation
