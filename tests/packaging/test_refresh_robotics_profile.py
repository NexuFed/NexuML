from pathlib import Path
import runpy
import subprocess

script = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/refresh_robotics_profile.py")
)
select_candidate = script["select_candidate"]
wheel_families = script["wheel_families"]


def test_families_are_official_cuda13_numbers_newest_first():
    page = '<a href="cu130/"><a href="cu128/"><a href="cu134/"><a href="cu132/">'
    assert wheel_families(page) == ["cu134", "cu132", "cu130"]


def test_rejected_newest_can_fall_back_to_a_verified_candidate():
    def verify(family):
        if family == "cu134":
            raise subprocess.CalledProcessError(1, "uv", output="no usable wheel")
        assert family == "cu132"
        return {"gpu": "RTX"}

    winner, attempts = select_candidate(["cu134", "cu132", "cu130"], verify)
    assert winner == "cu132"
    assert attempts == [
        {"family": "cu134", "result": "rejected", "diagnostic": "no usable wheel"},
        {"family": "cu132", "result": "verified", "runtime": {"gpu": "RTX"}},
    ]


def test_no_candidate_is_selected_when_all_fail():
    def verify(family):
        raise subprocess.CalledProcessError(1, family, output="native run failed")

    winner, attempts = select_candidate(["cu134", "cu132"], verify)
    assert winner is None
    assert [attempt["result"] for attempt in attempts] == ["rejected", "rejected"]


def test_cluster_deadline_cannot_downgrade_the_cuda_selection():
    def verify(family):
        assert family == "cu134"
        raise subprocess.CalledProcessError(75, "verify-job.sh", output="DeadlineExceeded")

    winner, attempts = select_candidate(["cu134", "cu132"], verify)
    assert winner is None
    assert attempts == [
        {"family": "cu134", "result": "inconclusive", "diagnostic": "DeadlineExceeded"}
    ]
