"""Round 4 WS8: boltz inference module bugs."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from tps_cofolding.backends.boltz.inference import (
    BoltzInferenceBundle,
    build_boltz_inference_bundle_given_model,
    predict_sample_atom_coords_numpy,
)


class _FakeModel:
    predict_args = {
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "max_parallel_samples": None,
    }

    def __init__(self) -> None:
        self.structure_module = object()
        self.seen_predict_kwargs: dict | None = None

    def parameters(self):
        yield torch.zeros(1)

    def eval(self):
        return self

    def __call__(self, batch, **kwargs):
        self.seen_predict_kwargs = kwargs
        n = batch["atom_pad_mask"].shape[1]
        return {"sample_atom_coords": torch.zeros(1, n, 3)}


def test_given_model_path_syncs_predict_args_before_sampling() -> None:
    """Bug: shared-model bundles left stale predict_args sampling/recycling steps."""
    import pytest

    try:
        import boltz.data.module.inferencev2  # noqa: F401
    except (ImportError, ModuleNotFoundError, AttributeError):
        pytest.skip("boltz.data.module.inferencev2 not in this Boltz checkout")
    model = _FakeModel()
    yaml_path = Path("/tmp/target.yaml")
    fake_bundle = BoltzInferenceBundle(
        model=model,
        core=MagicMock(),
        atom_mask=torch.ones(1, 4),
        network_kwargs={},
        batch={"atom_pad_mask": torch.ones(1, 4)},
        processed_dir=Path("/tmp/processed"),
        boltz_run_dir=Path("/tmp/run"),
        topo_npz=Path("/tmp/topo.npz"),
    )

    with patch(
        "boltz.data.module.inferencev2.Boltz2InferenceDataModule",
    ) as dm_cls, patch(
        "boltz.data.types.Manifest.load",
        return_value=MagicMock(records=[object()]),
    ), patch(
        "tps_cofolding.backends.boltz.inference._boltz_prep_manifest_ready",
        return_value=True,
    ), patch(
        "tps_cofolding.backends.boltz.inference._finalize_boltz_prep",
    ), patch(
        "tps_cofolding.backends.boltz.boltz2_trunk.boltz2_trunk_to_network_kwargs",
        return_value=(torch.ones(1, 4), {}),
    ), patch(
        "tps_cofolding.backends.boltz.gpu_core.BoltzSamplerCore",
    ) as core_cls, patch(
        "tps_cofolding.backends.boltz.inference.apply_all_atom_extension",
        return_value=fake_bundle,
    ):
        dm = dm_cls.return_value
        dm.predict_dataloader.return_value = iter([{"atom_pad_mask": torch.ones(1, 4)}])
        dm.transfer_batch_to_device.side_effect = lambda batch, device, dataloader_idx=0: batch
        core = core_cls.return_value

        build_boltz_inference_bundle_given_model(
            model,
            yaml_path=yaml_path,
            cache=Path("/tmp/cache"),
            boltz_prep_dir=Path("/tmp/prep"),
            device=torch.device("cpu"),
            diffusion_steps=50,
            recycling_steps=7,
        )

        core.build_schedule.assert_called_once_with(50)
        assert model.predict_args["sampling_steps"] == 50
        assert model.predict_args["recycling_steps"] == 7


def test_predict_sample_uses_updated_predict_args() -> None:
    model = _FakeModel()
    model.predict_args["sampling_steps"] = 17
    model.predict_args["recycling_steps"] = 2
    bundle = BoltzInferenceBundle(
        model=model,
        core=None,
        atom_mask=torch.ones(1, 4),
        network_kwargs={},
        batch={"atom_pad_mask": torch.ones(1, 4)},
        processed_dir=Path("."),
        boltz_run_dir=Path("."),
        topo_npz=None,
    )
    predict_sample_atom_coords_numpy(bundle)
    assert model.seen_predict_kwargs is not None
    assert model.seen_predict_kwargs["num_sampling_steps"] == 17
    assert model.seen_predict_kwargs["recycling_steps"] == 2
