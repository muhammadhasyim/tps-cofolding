"""The live OF3p layout must line up with the Cα-per-residue state references.

``rmsd_to_state`` compares row ``i`` against row ``i``. The references hold one
row per query residue, so the CV selects the live Cα atoms; that only works if
the sampler emits exactly one Cα per query residue in the query's own order.
Nothing else in the suite checks the live side, and the reference-vs-reference
checks cannot: they agree with themselves whatever the sampler does.

Requires the ``of3p`` environment for ``confornet``. The featurization is
independent of the checkpoint, so these run on CPU and load no model.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from tps_cofolding.data.membrane_campaign_natives import (
    CAMPAIGN_MEMBRANE_IDS,
    query_sequence_from_of3p_json,
)
from tps_cofolding.evaluation.asbs_sampler_evaluator import ca_indices_from_atom_keys
from tps_cofolding.evaluation.tps.studies._kernel_build import (
    _load_reference_states,
    _reference_state_atom_indices,
)
from tps_cofolding.io.atom_key_topology import atom_key_topology_from_atom_array
from tps_cofolding.paths import repo_root

# Sequence lengths recorded when the OF3p queries were prepared.
EXPECTED_LENGTHS = {
    "PF0708": 461,
    "OCC_13226": 459,
    "TSIB_1728": 459,
    "TM_1701": 458,
    "mdfA": 387,
    "ptsG": 443,
}


def _live_topology(query_json: Path):
    """Featurize one query on CPU and return the sampler's atom layout."""
    from confornet.data import PredictionQuery
    from confornet.preprocess import save_batches

    with tempfile.TemporaryDirectory(prefix="of3p_layout_") as tmp:
        save_batches(query_json, Path(tmp))
        batches = sorted(Path(tmp).glob("*.pt"))
        if not batches:
            raise RuntimeError(f"no OF3p batch produced from {query_json}")
        query = PredictionQuery.from_batch_file(batches[0], torch.device("cpu"))
        return atom_key_topology_from_atom_array(
            query.atom_array, atom_mask=query.batch.get("atom_mask"),
        )


@pytest.mark.slow
@pytest.mark.parametrize("target", CAMPAIGN_MEMBRANE_IDS)
def test_live_ca_count_matches_the_state_references(target: str) -> None:
    # Skip on the real of3p imports, not the top-level name: a polluted
    # ``confornet`` namespace (another test putting third_party on sys.path)
    # would pass importorskip("confornet") and then fail inside _live_topology.
    pytest.importorskip("confornet.data")
    pytest.importorskip("confornet.preprocess")
    root = repo_root()
    query_json = root / "data" / "of3p_queries" / "confornets" / f"{target}.json"
    if not query_json.is_file():
        pytest.skip(f"OF3p query not prepared: {query_json}")
    cache = root / "cache" / "bm_targets" / "confornets"
    refs = {
        state: cache / f"{target}_{state}_native_x1.npz"
        for state in ("state1", "state2")
    }
    if not all(path.is_file() for path in refs.values()):
        pytest.skip(f"native caches not built for {target}")

    sequence = query_sequence_from_of3p_json(query_json, target)
    assert len(sequence) == EXPECTED_LENGTHS[target]

    topology = _live_topology(query_json)
    ca_indices = ca_indices_from_atom_keys(topology.atom_keys)
    assert int(ca_indices.size) == len(sequence)
    # One chain, numbered from 1 in query order, is what makes selecting the Cα
    # atoms reproduce the reference row order.
    assert {key[0] for key in topology.atom_keys} == {"A"}
    assert [topology.atom_keys[i][1] for i in ca_indices] == list(
        range(1, len(sequence) + 1),
    )
    assert topology.n_all > int(ca_indices.size)

    campaign = {
        "study": {
            "reference_states": {
                state: {"native_x1_npz": str(path)} for state, path in refs.items()
            },
        },
    }
    states, sources = _load_reference_states(
        campaign, ["rmsd_to_state1", "rmsd_to_state2"],
    )
    for coords, _mask in states.values():
        assert int(coords.shape[0]) == len(sequence)

    session = _Session(topology)
    select = _reference_state_atom_indices(
        states, sources, session=session, campaign_cfg=campaign,
    )
    assert select is not None
    assert np.array_equal(select.numpy(), ca_indices)


class _Session:
    """Exposes the two attributes the atom-key resolver reads off a session."""

    def __init__(self, topology) -> None:
        self.backend_atom_keys = list(topology.atom_keys)
        self.n_atoms = topology.n_all
