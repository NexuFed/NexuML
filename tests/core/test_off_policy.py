"""Replay, native time limits, delayed updates and portable actor checks."""

import pytest
import torch

from nexuml.core.export import export_package, load_inference_package
from nexuml.core.types import ReinforcementLearningSpec
from nexuml.execution.definitions import RayClusterExecution
from nexuml.execution.semantics import ExecutionError
from nexuml.training.lightning import NexuSession
from nexuml.training.reinforcement import NexuRLLightningModule
from nexuml_library.environments.gymnasium import GymnasiumEnvironment
from nexuml_library.reinforcement.algorithms.sac import SAC, _SAC
from nexuml_library.reinforcement.algorithms.td3 import TD3, _TD3
from nexuml_library.scenarios.reinforcement.gymnasium import pendulum_sac, pendulum_td3

pytestmark = [pytest.mark.requires_optional("torchrl"), pytest.mark.requires_optional("gymnasium")]


def replay_learner(module) -> _TD3 | _SAC:
    assert isinstance(module, NexuRLLightningModule)
    learner = module.algorithm
    assert isinstance(learner, (_TD3, _SAC))
    return learner


def target_parameters(learner: _TD3 | _SAC) -> list[torch.Tensor]:
    result = []
    for parameter in learner.loss.target_qvalue_network_params.values(True, True):
        assert isinstance(parameter, torch.Tensor)
        result.append(parameter)
    return result


@pytest.mark.parametrize("factory", [pendulum_td3, pendulum_sac])
def test_ray_replay_has_one_owner(factory):
    scenario = factory(8192)
    scenario.policy_evaluation.episodes = 0
    RayClusterExecution(workers=1).preflight(scenario)
    with pytest.raises(ExecutionError, match="rank-local DDP"):
        RayClusterExecution(workers=2).preflight(scenario)
    scenario.training.strategy = "ddp"
    with pytest.raises(ValueError, match="without DDP"):
        RayClusterExecution(workers=1).preflight(scenario)


@pytest.mark.parametrize("factory,algorithm", [(pendulum_td3, TD3), (pendulum_sac, SAC)])
def test_replay_resume_and_actor_export(tmp_path, factory, algorithm):
    scenario = factory(32, 16)
    scenario.interaction.environment = GymnasiumEnvironment(
        env_name="Pendulum-v1", kwargs={"max_episode_steps": 2}
    )
    scenario.training.algorithm = algorithm(capacity=40, warmup_frames=16, batch_size=8)
    scenario.policy_evaluation.episodes = 0

    def build(checkpoint=None):
        return NexuSession(
            scenario,
            log_dir=tmp_path,
            enable_loggers=False,
            enable_progress_bar=False,
            trainer_checkpoint=checkpoint,
        )

    session = build()
    initial_policy = session.runtime.policy
    assert initial_policy is not None
    before = {k: v.clone() for k, v in initial_policy.state_dict().items()}
    learner = replay_learner(session.runtime.lightning_module)
    targets = [p.clone() for p in target_parameters(learner)]
    first = session.run()
    learner = replay_learner(first.lightning_module)
    assert int(learner.updates) == 1
    if algorithm is TD3:
        assert isinstance(learner, _TD3) and first.policy is not None
        torch.testing.assert_close(before, first.policy.state_dict())
        torch.testing.assert_close(targets, target_parameters(learner))
    else:
        assert isinstance(learner, _SAC)
        assert learner.loss.log_alpha.item() < 0
    rows = learner.get_extra_state()
    assert rows is not None
    assert rows["next", "truncated"].sum() == 16
    assert not rows["next", "terminated"].any()
    assert rows["action"].abs().max() <= 2
    assert not torch.equal(rows[1]["next", "observation"], rows[2]["observation"])
    torch.testing.assert_close(rows[0]["next", "observation"], rows[1]["observation"])

    checkpoint = next(tmp_path.rglob("*.ckpt"))
    training = scenario.training
    assert isinstance(training, ReinforcementLearningSpec)
    training.total_frames = 48
    resumed = build(checkpoint).run()
    learner = replay_learner(resumed.lightning_module)
    assert int(learner.updates) == 2
    assert resumed.trainer.global_step == (3 if algorithm is TD3 else 6)
    retained = learner.get_extra_state()
    assert retained is not None
    assert len(retained) == 40
    torch.testing.assert_close(retained[:24], rows[8:])
    restored = replay_learner(build().runtime.lightning_module)
    restored.load_state_dict(learner.state_dict())
    torch.testing.assert_close(restored.get_extra_state(), retained)
    policy = resumed.policy
    assert policy is not None
    assert any(not torch.equal(before[k], v) for k, v in policy.state_dict().items())
    assert any(
        not torch.equal(a, b) for a, b in zip(targets, target_parameters(learner), strict=True)
    )
    package = export_package(policy, tmp_path / "policy")
    loaded, _, _ = load_inference_package(package)
    obs = retained.select("observation")
    torch.testing.assert_close(loaded(obs), policy(obs), rtol=0, atol=0)


def test_seeded_td3_exploration_and_twin_target(tmp_path):
    scenario = pendulum_td3(32, 16)
    training = scenario.training
    evaluation = scenario.policy_evaluation
    assert isinstance(training, ReinforcementLearningSpec) and evaluation is not None
    training.algorithm = TD3(batch_size=8, warmup_frames=16, policy_noise=0)
    evaluation.episodes = 0

    def run(name):
        return NexuSession(scenario, log_dir=tmp_path / name, enable_loggers=False).run()

    first = run("first")
    learner = replay_learner(first.lightning_module)
    rows = learner.get_extra_state()
    policy = first.policy
    assert rows is not None and policy is not None
    torch.testing.assert_close(
        rows, replay_learner(run("second").lightning_module).get_extra_state()
    )
    mode = policy(rows.select("observation"))["action"]
    assert not torch.equal(rows[16:]["action"], mode[16:])
    assert (rows[:16]["action"] - mode[:16]).std() > (rows[16:]["action"] - mode[16:]).std()
    target = learner.loss.target_qvalue_network_params
    assert target.batch_size == (2,)
    assert any(not torch.equal(p[0], p[1]) for p in target_parameters(learner))


def test_td3_bootstraps_truncation_only(tmp_path):
    scenario = pendulum_td3(32, 16)
    training = scenario.training
    evaluation = scenario.policy_evaluation
    assert isinstance(training, ReinforcementLearningSpec) and evaluation is not None
    algorithm = TD3(batch_size=8, warmup_frames=0, policy_noise=0)
    training.algorithm = algorithm
    evaluation.episodes = 0
    result = NexuSession(scenario, log_dir=tmp_path, enable_loggers=False).run()
    learner = replay_learner(result.lightning_module)
    rows = learner.get_extra_state()
    assert isinstance(learner, _TD3) and rows is not None
    batch = rows[:1].expand(2).clone()
    batch["next", "done"].fill_(True)
    batch["next", "terminated"][:, 0] = torch.tensor([True, False])
    batch["next", "truncated"] = ~batch["next", "terminated"]
    _, meta = learner.loss.value_loss(batch)
    reward = batch["next", "reward"].flatten()
    torch.testing.assert_close(meta["target_value"][0], reward[0])
    with torch.no_grad():
        loss = learner.loss
        following = batch["next"].select("observation")
        with loss.target_actor_network_params.to_module(loss.actor_network):
            loss.actor_network(following)
        values = []
        for params in loss.target_qvalue_network_params.unbind(0):
            with params.to_module(loss.qvalue_network):
                values.append(loss.qvalue_network(following.clone())["state_action_value"][1, 0])
        expected = reward[1] + algorithm.gamma * torch.stack(values).min()
    torch.testing.assert_close(meta["target_value"][1], expected)
