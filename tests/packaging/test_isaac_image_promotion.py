"""A failed private Job must never authorize the candidate digest."""

import os
from pathlib import Path
import subprocess

import pytest
from ruamel.yaml import YAML


ROOT = Path(__file__).resolve().parents[2]
REPO = "harbor.ika.rub.de/library/nexuml-isaac"


@pytest.mark.parametrize(
    "condition,expected",
    [
        ("FailureTarget/BackoffLimitExceeded", 1),
        ("Failed/DeadlineExceeded", 75),
        ("SuccessCriteriaMet/CompletionsReached", 0),
    ],
)
def test_private_job_verdict(tmp_path, condition, expected):
    kubectl = tmp_path / "kubectl"
    kubectl.write_text(
        """#!/bin/sh
set -eu
shift 2
case "$1 $2" in
  'get networkpolicy') echo '{"spec":{"podSelector":{"matchLabels":{
    "app.kubernetes.io/name":"isaac-workstation"}},"policyTypes":["Ingress"]}}' ;;
  'create --dry-run=server') cat >/dev/null ;;
  'create -f') cat > "$SCRATCH/job.yaml"; echo job.batch/test ;;
  'wait job.batch/test') ;;
  'get job.batch/test') echo "$CONDITION" ;;
  'logs job.batch/test') echo 'NEXUML_GPU {}'; echo 'Decoded Isaac editor {}' ;;
  'delete job.batch/test') touch "$SCRATCH/cleaned" ;;
  *) exit 2 ;;
esac
"""
    )
    kubectl.chmod(0o755)
    digest = "@sha256:" + "a" * 64
    result = subprocess.run(
        [
            "bash",
            ROOT / ".k8s/isaac/verify-job.sh",
            REPO + digest,
            REPO + "-verify" + digest,
            "86400",
        ],
        env=dict(
            os.environ,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
            SCRATCH=str(tmp_path),
            CONDITION=condition,
        ),
        capture_output=True,
        text=True,
    )
    assert result.returncode == expected, result.stderr
    assert ("Decoded Isaac editor" in result.stdout) == (expected == 0)
    assert (tmp_path / "cleaned").is_file()
    job = YAML(typ="safe").load(tmp_path / "job.yaml")["spec"]
    pod = job["template"]["spec"]
    assert job["activeDeadlineSeconds"] == 86400 + 2400
    assert pod["activeDeadlineSeconds"] == 2400
    assert [c["image"] for c in pod["initContainers"]] == [REPO + digest] * 2
    assert pod["containers"][0]["image"] == REPO + "-verify" + digest
