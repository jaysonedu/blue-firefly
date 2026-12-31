from __future__ import annotations

from firefly.engine import simulate_training
from firefly.schemas import TrainingSimRequest


def _sim(schedule: str, virtual_stages: int = 1) -> dict:
    return simulate_training(
        TrainingSimRequest(
            dp_size=2,
            tp_size=1,
            pp_size=4,
            num_micro_batches=8,
            pipeline_schedule=schedule,
            virtual_pipeline_stages=virtual_stages,
            activation_checkpointing=False,
        )
    )


def test_1f1b_keeps_closed_form_bubble() -> None:
    sim = _sim("1F1B")
    assert sim["pipeline_schedule"] == "1F1B"
    assert abs(sim["pipeline_bubble_fraction"] - 3 / 11) < 1e-9


def test_gpipe_holds_more_activations_than_1f1b() -> None:
    gpipe = _sim("GPipe")
    one = _sim("1F1B")
    assert gpipe["pipeline_schedule"] == "GPipe"
    assert gpipe["memory"]["activations_gb"] > one["memory"]["activations_gb"]


def test_interleaved_reduces_step_time() -> None:
    one = _sim("1F1B")
    interleaved = _sim("Interleaved1F1B", virtual_stages=2)
    assert interleaved["pipeline_schedule"] == "Interleaved1F1B"
    assert interleaved["total_step_time_us"] < one["total_step_time_us"]
