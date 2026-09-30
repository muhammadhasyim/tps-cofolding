"""Registry plumbing for session-built CVs, batching, and live-slot labelling."""

from __future__ import annotations

import logging

import numpy as np
import pytest
import torch

from tps_cofolding.backends.boltz.cv_factory import SINGLE_CV_NAMES, make_cv_function
from tps_cofolding.physics.bias.cv_registry import build_multi_cv, make_gpu_cv_fn_from_specs
from tps_cofolding.physics.cv.live_atoms import LiveAtomTable
from tps_cofolding.physics.cv.session_cvs import SESSION_CV_NAMES, session_cv_names


def test_session_cv_names_are_registered_dump_cvs() -> None:
    assert set(SESSION_CV_NAMES) <= set(SINGLE_CV_NAMES)
    assert session_cv_names(["rg", "amaro_energy", "sucos_pocket_protein"]) == [
        "amaro_energy", "sucos_pocket_protein",
    ]


@pytest.mark.parametrize("name", ["amaro_energy", "sucos_pocket_protein", "training_sucos_pocket_qcov"])
def test_make_cv_function_points_session_and_retired_names_elsewhere(name: str) -> None:
    with pytest.raises(ValueError, match="session|retired"):
        make_cv_function(name)


def test_prebuilt_callables_pass_through_the_registry() -> None:
    def energy(coords: torch.Tensor) -> torch.Tensor:
        return coords.sum(dim=(-1, -2))

    fn, names, ndim = make_gpu_cv_fn_from_specs(
        ["rg", "amaro_energy"], prebuilt_cv_fns={"amaro_energy": energy},
    )
    x = torch.randn(5, 7, 3, dtype=torch.float64)
    out = fn(x)
    assert names == ["rg", "amaro_energy"] and ndim == 2
    torch.testing.assert_close(out[:, 1], energy(x))


def test_end_to_end_is_batched_and_matches_the_per_walker_value() -> None:
    mask = torch.zeros(9, dtype=torch.bool)
    mask[[1, 4, 7]] = True
    cv = make_cv_function("end_to_end", atom_mask=mask)
    x = torch.randn(6, 9, 3, dtype=torch.float64)
    batched = cv(x)
    assert batched.shape == (6,)
    torch.testing.assert_close(batched, torch.stack([cv(x[i]) for i in range(6)]))
    torch.testing.assert_close(batched, torch.linalg.norm(x[:, 1] - x[:, 7], dim=-1))


def test_chignolin_dump_set_stays_on_the_batched_path(caplog) -> None:
    fn, _ = build_multi_cv(["rg", "end_to_end"])
    x = torch.randn(4, 10, 3, dtype=torch.float64)
    with caplog.at_level(logging.WARNING):
        out = fn(x)
    assert out.shape == (4, 2)
    assert "one walker at a time" not in caplog.text


def test_per_walker_fallback_warns_once(caplog) -> None:
    fn, _ = build_multi_cv(["rg", "shape_kappa2"])
    x = torch.randn(3, 10, 3, dtype=torch.float64)
    with caplog.at_level(logging.WARNING):
        fn(x)
        fn(x)
    assert caplog.text.count("one walker at a time") == 1


def test_mmcif_rows_are_matched_by_position(tmp_path) -> None:
    gemmi = pytest.importorskip("gemmi")
    st = gemmi.Structure()
    model = gemmi.Model("1")
    chain = gemmi.Chain("A")
    rng = np.random.default_rng(0)
    xyz = rng.uniform(-10, 10, size=(6, 3)).round(3)
    names = [("GLY", "N", "N"), ("GLY", "CA", "C"), ("GLY", "C", "C"), ("LIG", "C1", "C"), ("LIG", "O2", "O"), ("LIG", "N3", "N")]
    for num, res_name in ((1, "GLY"), (2, "LIG")):
        res = gemmi.Residue()
        res.name = res_name
        res.seqid = gemmi.SeqId(num, " ")
        for k, (rn, an, el) in enumerate(names):
            if rn != res_name:
                continue
            atom = gemmi.Atom()
            atom.name = an
            atom.element = gemmi.Element(el)
            atom.pos = gemmi.Position(*xyz[k])
            res.add_atom(atom)
        chain.add_residue(res)
    model.add_chain(chain)
    st.add_model(model)
    st.setup_entities()
    path = tmp_path / "w.cif"
    st.make_mmcif_document().write_file(str(path))
    # Live rows: shuffled, plus two padding rows.
    order = np.array([4, 0, 5, 2, 1, 3])
    live = np.vstack([xyz[order], np.zeros((2, 3))])
    table = LiveAtomTable.from_mmcif(path, live)
    assert table.n_live == 8 and table.real.sum() == 6
    for row, k in enumerate(order):
        assert table.atom_name[row] == names[k][1]
        assert table.res_name[row] == names[k][0]
    assert list(np.flatnonzero(table.is_protein)) == [1, 3, 4]
    assert list(np.flatnonzero(table.is_ligand)) == [0, 2, 5]


@pytest.mark.parametrize(
    ("res", "atom", "element"),
    [("GLY", "CA", "C"), ("MET", "SD", "S"), ("FZC", "CL1", "CL"), ("FZC", "C10", "C"),
     ("FZC", "N05", "N"), ("LIG", "CA1", "C"), ("LIG", "BR2", "BR"), ("ZN", "ZN", "ZN")],
)
def test_elements_are_inferred_when_the_topology_has_none(res: str, atom: str, element: str) -> None:
    """Boltz-2 StructureV2 atom records carry no element field."""
    table = LiveAtomTable.from_keys([("A", 1, atom)], res_names=[res], elements=[""])
    assert table.element[0] == element


def test_collect_only_amaro_columns_compute_only_while_collecting() -> None:
    from tps_cofolding.physics.cv.amaro_energy import make_amaro_cv_functions  # noqa: PLC0415
    from tps_cofolding.physics.cv.eval_context import collecting_samples  # noqa: PLC0415

    calls = []

    class _Fake:
        def cached(self, coords, names):
            calls.append(tuple(names))
            n = int(coords.shape[0])
            return {k: torch.full((n,), 7.0, dtype=torch.float64) for k in names}

    table = LiveAtomTable.from_keys([("A", 1, "CA")], res_names=["GLY"], elements=["C"])
    fns = make_amaro_cv_functions(
        table, ["amaro_energy", "amaro_laplacian"], device="cpu", evaluator=_Fake(), collect_only=True,
    )
    x = torch.zeros(3, 1, 3)
    assert torch.isnan(fns["amaro_energy"](x)).all() and not calls
    with collecting_samples():
        assert torch.equal(fns["amaro_laplacian"](x), torch.full((3,), 7.0, dtype=torch.float64))
    assert len(calls) == 1
    assert torch.isnan(fns["amaro_laplacian"](x)).all()
