"""Exercise operations needed by the proposed networks, using synthetic inputs."""
import argparse
import json
import platform
import sys

import torch
from torch import nn


def check(device):
    torch.manual_seed(5910)
    atoms = torch.randn(4, 8, device=device, requires_grad=True)
    neighbors = torch.tensor([[1, 2], [2, 3], [3, 0], [0, 1]], device=device)
    bonds = torch.rand(4, 2, 5, device=device)
    centers = atoms[:, None, :].expand(-1, 2, -1)
    edges = torch.cat([centers, atoms[neighbors], bonds], dim=-1)
    gate, signal = nn.Linear(21, 16).to(device)(edges).chunk(2, dim=-1)
    messages = gate.sigmoid() * nn.functional.softplus(signal)
    crystal = (atoms + messages.sum(dim=1)).mean(dim=0)
    encoder = nn.TransformerEncoderLayer(8, 2, 16, batch_first=True).to(device)
    tokens = torch.randn(2, 3, 8, device=device, requires_grad=True)
    padding = torch.tensor([[False, False, True], [False, False, False]], device=device)
    encoded = encoder(tokens, src_key_padding_mask=padding)
    loss = crystal.square().mean() + encoded[~padding].square().mean()
    loss.backward()
    for tensor in (loss, atoms.grad, tokens.grad):
        if not torch.isfinite(tensor).all().item():
            raise RuntimeError("Non-finite output or gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    device = parser.parse_args().device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    check(device)
    print(json.dumps(dict(os=platform.system(), python=sys.version.split()[0],
                          torch=torch.__version__, device=device, backward="ok")))


if __name__ == "__main__":
    main()
