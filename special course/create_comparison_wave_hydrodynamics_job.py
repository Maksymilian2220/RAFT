"""Create a GBar LSF job script for comparison_wave_hydrodynamics.py."""

import shlex
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
COMPARISON_SCRIPT = SCRIPT_DIR / "comparison_wave_hydrodynamics.py"
OUTPUT_DIR = SCRIPT_DIR / "results" / "comparison_wave_hydrodynamics"
LOG_DIR = OUTPUT_DIR / "gbar_logs"
SUBMISSION_SCRIPT = SCRIPT_DIR / "submit_comparison_wave_hydrodynamics.sh"


def create_submission_script() -> Path:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSION_SCRIPT.write_text(
        f"""#!/bin/bash
set -e

#
# =============================================================================
# RUN PROCEDURE
# =============================================================================
#
# 1. Ensure the RAFT conda environment (raft-env) is installed on GBar.
#
# 2. Submit this script:
#      bsub < "{SUBMISSION_SCRIPT}"
#
# 3. Monitor the job with bjobs. Output and error logs are in:
#      {LOG_DIR}
#
# =============================================================================

#BSUB -J raft_wave_comparison
#BSUB -q hpc
#BSUB -n 1
#BSUB -W 06:00
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=128GB]"
#BSUB -o {shlex.quote(str(LOG_DIR / "wave_comparison_%J.out"))}
#BSUB -e {shlex.quote(str(LOG_DIR / "wave_comparison_%J.err"))}

date
START_TIME=$(date +%s)

cd {shlex.quote(str(REPO_ROOT))} || exit 1
if [ ! -f "$HOME/miniforge3/bin/activate" ]; then
    echo "Miniforge not found at $HOME/miniforge3; install or configure it before submitting." >&2
    exit 1
fi
source "$HOME/miniforge3/bin/activate"
export PYTHONNOUSERSITE=1
conda run --no-capture-output -n raft-env python -c \\
    "import raft; print('RAFT import OK:', raft.__file__)"
conda run --no-capture-output -n raft-env python \\
    {shlex.quote(str(COMPARISON_SCRIPT))} \\
    --output {shlex.quote(str(OUTPUT_DIR))}

END_TIME=$(date +%s)
echo done
echo "runtime: $(($END_TIME-$START_TIME)) seconds"
""",
        encoding="utf-8",
    )
    SUBMISSION_SCRIPT.chmod(0o755)
    return SUBMISSION_SCRIPT


if __name__ == "__main__":
    print(f"Created GBar submission script: {create_submission_script()}")
