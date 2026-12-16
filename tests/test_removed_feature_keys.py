"""A campaign key of a feature this release does not include is refused by name, also in a dry run."""
from __future__ import annotations

import pytest

from tps_cofolding.campaign.validation import _REMOVED_FEATURE_KEYS, reject_removed_feature_keys


@pytest.mark.parametrize(("section", "key"), sorted(_REMOVED_FEATURE_KEYS))
def test_a_key_of_a_removed_feature_is_refused_by_name(section: str, key: str) -> None:
    with pytest.raises(ValueError, match=rf"{section}\.{key} is not supported"):
        reject_removed_feature_keys({section: {key: "anything"}})


def test_campaigns_without_such_keys_pass() -> None:
    reject_removed_feature_keys(None)
    reject_removed_feature_keys({})
    reject_removed_feature_keys({"study": {"seed": 1}, "system": {"benchmark": "mdd"}})
    for section, key in _REMOVED_FEATURE_KEYS:
        reject_removed_feature_keys({section: {key: None}})


@pytest.mark.parametrize("name", ["openmm", "openmm_energy"])
def test_the_openmm_minimisation_cvs_are_refused_by_name(name: str) -> None:
    from tps_cofolding.cvs.builders import SINGLE_CV_NAMES, make_cv_function

    assert name not in SINGLE_CV_NAMES
    with pytest.raises(ValueError, match=rf"the CV '{name}' is not supported"):
        make_cv_function(name)


def test_pocket_plddt_routes_to_session_model_chemistry() -> None:
    from tps_cofolding.cvs.builders import SINGLE_CV_NAMES, make_cv_function

    assert "pocket_plddt" in SINGLE_CV_NAMES
    with pytest.raises(ValueError, match="needs the sampler session's atom chemistry"):
        make_cv_function("pocket_plddt")


def test_the_regrow_exchange_block_is_refused_by_name() -> None:
    from tps_cofolding.campaign.replicas import replica_configs_from_campaign

    campaign = {"replicas": {"mode": "mw", "configs": [{"kbt": 2.5, "n_walkers": 2}],
                             "regrow_exchange": {"mode": "guided", "interval": 1}}}
    with pytest.raises(ValueError, match=r"replicas\.regrow_exchange is not supported"):
        replica_configs_from_campaign(campaign)
    del campaign["replicas"]["regrow_exchange"]
    assert replica_configs_from_campaign(campaign).n_slots == 2


@pytest.mark.parametrize("key", ["particle_gibbs_n", "particle_gibbs_n_r0", "particle_gibbs_n_hot"])
def test_a_particle_gibbs_count_is_refused_unless_zero(key: str) -> None:
    reject_removed_feature_keys({"study": {key: 0}})  # what the paper's independent-generation files carry
    for value in (1, 4, "many"):
        with pytest.raises(ValueError, match=rf"study\.{key}=.* is not supported"):
            reject_removed_feature_keys({"study": {key: value}})


def test_a_removed_move_is_refused_once_its_probability_is_not_zero() -> None:
    from tps_cofolding.campaign.validation import _REMOVED_MOVE_PROBABILITY_KEYS

    for key in _REMOVED_MOVE_PROBABILITY_KEYS:
        reject_removed_feature_keys({"study": {key: 0.0}})  # the inert value campaign files carry
        reject_removed_feature_keys({"study": {key: None}})
        with pytest.raises(ValueError, match=rf"study\.{key}=0\.2 is not supported"):
            reject_removed_feature_keys({"study": {key: 0.2}})


def test_a_removed_switch_is_refused_once_it_is_on() -> None:
    from tps_cofolding.campaign.validation import _REMOVED_SWITCH_KEYS

    for key in _REMOVED_SWITCH_KEYS:
        reject_removed_feature_keys({"study": {key: False}})
        with pytest.raises(ValueError, match=rf"study\.{key}=True is not supported"):
            reject_removed_feature_keys({"study": {key: True}})


def test_a_launch_over_several_ranks_is_refused() -> None:
    from tps_cofolding.campaign.validation import reject_multi_process_environment

    reject_multi_process_environment({})
    reject_multi_process_environment({"WORLD_SIZE": "1"})
    with pytest.raises(ValueError, match="WORLD_SIZE=4 is not supported"):
        reject_multi_process_environment({"WORLD_SIZE": "4"})


@pytest.mark.parametrize("name", ["euler", "reverse_sde", "reverse_sde_euler", "euler_sde"])
def test_the_reverse_sde_euler_kernel_is_refused_by_integrator_name(name: str) -> None:
    reject_removed_feature_keys({"rollout": {"integrator": "af3"}})
    with pytest.raises(ValueError, match=r"rollout\.integrator=.* is not supported"):
        reject_removed_feature_keys({"rollout": {"integrator": name}})


@pytest.mark.parametrize("name", ["stochastic_heun", "heun_sde", "STOCHASTIC_HEUN"])
def test_the_stochastic_heun_integrator_is_refused_by_integrator_name(name: str) -> None:
    with pytest.raises(ValueError, match=r"rollout\.integrator=.* is not supported: .*stochastic Heun integrator"):
        reject_removed_feature_keys({"rollout": {"integrator": name}})
