"""Makes the tiny `zte`-shaped checkpoints of `crates/the-nn/tests/fixtures/legacy` with `zte`'s own modules.

The model is `zte`'s `ZTEModel` with the raw conformer, the spherical-harmonic mixer, the rotary word transformer
and the attention pool (the flagship `clip_e5_raw` architecture), at sizes small enough to commit. Every head count
is asked for as 4, so the mixer's width of 21 takes 3 heads, as 350 takes 7 of 8 in the flagship.
"""

# This script runs in this tool's own environment (`uv sync --group legacy`) with `zte`'s source on the path, not
# the package's: torch, safetensors and `zte` resolve there and not here.
# pyright: reportMissingImports=false

import argparse
import dataclasses
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import save_file

CHANNELS = 6
WINDOW = 21
ROWS = 3
SLOTS = 5
LENGTHS = (5, 3, 2)
FIXATED = ((True, False, True, True, False), (True, True, False), (False, False))


def parse_arguments() -> argparse.Namespace:
    """Reads the command line.

    Returns:
        argparse.Namespace: `zte`, the source folder of the `zte` package, and `out`, the fixture folder.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zte', type=Path, required=True, help='the `src` folder of the zte repository')
    parser.add_argument('--out', type=Path, required=True, help='the fixture folder to write into')

    return parser.parse_args()


def import_zte(source: Path) -> None:
    """Makes `zte`'s modules importable without running its package `__init__`, which loads the data stack.

    Args:
        source (Path): The `src` folder of the `zte` repository.
    """
    package = types.ModuleType('zte')
    package.__path__ = [str(source / 'zte')]
    sys.modules['zte'] = package


def main() -> None:
    """Builds the model, takes one optimiser step, and writes the checkpoints and the reference outputs."""
    arguments = parse_arguments()
    import_zte(arguments.zte)

    from zte.config import DatasetConfig, ModelConfig, ZTEConfig  # noqa: PLC0415
    from zte.models.embedding import build_model  # noqa: PLC0415
    from zte.models.spatial import ScalpGeometry  # noqa: PLC0415

    torch.manual_seed(7)
    model_config = ModelConfig(
        frontend='raw_conformer',
        embed_dim=12,
        hidden_dim=16,
        n_layers=4,
        n_heads=4,
        dropout=0.1,
        conformer_filters=8,
        conformer_temporal_kernel=5,
        pos_encoding='rope',
        spatial_encoding='spherical_harmonics',
        spatial_harmonic_degree=2,
        spatial_mix=True,
        spatial_encoding_learnable=True,
        pool='attention',
        projection_hidden=20,
    )
    config = ZTEConfig(dataset=DatasetConfig(representation='raw', raw_window=WINDOW), model=model_config)
    model = build_model(model_config, raw_shape=(CHANNELS, WINDOW), n_channels=CHANNELS)

    # Away from the initial values, so a load that kept a module's own value cannot pass.
    for name, parameter in model.named_parameters():
        if not name.endswith('log_scale'):
            torch.nn.init.normal_(parameter, std=0.3)
        else:
            torch.nn.init.normal_(parameter, std=0.1)

    raw = torch.zeros(ROWS, SLOTS, CHANNELS, WINDOW)
    pad = torch.zeros(ROWS, SLOTS, dtype=torch.bool)
    presence = torch.zeros(ROWS, SLOTS, dtype=torch.bool)
    for row, (length, fixated) in enumerate(zip(LENGTHS, FIXATED, strict=True)):
        pad[row, :length] = True
        for slot, seen in enumerate(fixated):
            presence[row, slot] = seen
            if seen:
                raw[row, slot] = torch.randn(CHANNELS, WINDOW)

    batch = {'raw': raw, 'pad_mask': pad, 'presence': presence}

    # One step, so the checkpoint carries an optimiser state as a real one does.
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    model.train()
    model.project(model.sentence_hidden(batch)).pow(2).mean().backward()
    optimizer.step()

    model.eval()
    with torch.no_grad():
        embeddings = model.embed_sentence(batch, 'clip')

    state = model.state_dict()
    checkpoint = {
        'model': state,
        'config': dataclasses.asdict(config),
        'epoch': 3,
        'step': 120,
        'optimizer': optimizer.state_dict(),
        'extra': {
            'n_channels': CHANNELS,
            'raw_shape': (CHANNELS, WINDOW),
            'provenance': {'torch': torch.__version__, 'seed': 7},
        },
    }
    arguments.out.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, arguments.out / 'zte_tiny.pt')

    # A `torch.compile`d model prefixes every key; the optimiser state is left out to keep the file small.
    compiled = {key: value for key, value in checkpoint.items() if key != 'optimizer'}
    compiled['model'] = {f'_orig_mod.{key}': value for key, value in state.items()}
    torch.save(compiled, arguments.out / 'zte_tiny_compiled.pt')

    # The three fused projections, each applied to its own input and cut into queries, keys and values.
    reference = {
        'raw': raw.contiguous(),
        'pad_mask': pad.to(torch.uint8),
        'presence': presence.to(torch.uint8),
        'embeddings': embeddings.contiguous(),
        'positions': torch.from_numpy(ScalpGeometry.fibonacci_fallback(CHANNELS).xyz).to(torch.float64),
    }
    fused = {
        'mixer': ('frontend.spatial_mixer.attn.in_proj_weight', 'frontend.spatial_mixer.attn.in_proj_bias'),
        'conformer': (
            'frontend.transformer.layers.0.self_attn.in_proj_weight',
            'frontend.transformer.layers.0.self_attn.in_proj_bias',
        ),
        'words': ('context_encoder.layers.0.attn.qkv.weight', 'context_encoder.layers.0.attn.qkv.bias'),
    }
    for part, (weight, bias) in fused.items():
        width = state[weight].shape[1]
        x = torch.randn(4, width)
        with torch.no_grad():
            y = torch.nn.functional.linear(x, state[weight], state[bias])
        reference[f'{part}.x'] = x
        for index, name in enumerate(('q', 'k', 'v')):
            reference[f'{part}.{name}'] = y[:, index * width : (index + 1) * width].contiguous()

    save_file(reference, arguments.out / 'zte_tiny_io.safetensors')

    print('model keys:', len(state))
    for key, value in state.items():
        print(f'  {key} {tuple(value.shape)}')
    print('parameters:', sum(parameter.numel() for parameter in model.parameters()))
    print('torch', torch.__version__)


if __name__ == '__main__':
    main()
