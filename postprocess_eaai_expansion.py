"""Wait for the EAAI expansion campaign, then regenerate its evidence artifacts.

This companion is deliberately conservative: it counts only raw run JSON files,
waits until all 115 are present, and then calls the freshness-guarded analysis
script.  It does not edit manuscript prose or TeX; those require an evidence
review after the generated summary is available.
"""
import glob
import os
import subprocess
import sys
import time

DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DIR, "eaai_expansion_results")
EXPECTED = 115
# Keep this status log distinct from any legacy/externally opened monitoring
# log so a harmless log-file lock cannot stop the post-processing watchdog.
LOG = os.path.join(DIR, "postprocess_eaai_expansion_status.log")


def raw_count():
    # Count only raw run artifacts.  Generated summaries (including the updated
    # main-table audit) must never move the completion threshold.
    patterns = ["iql_main__*.json", "iql_cross__*.json", "iql_scale__*.json",
                "km2_components__*.json"]
    return sum(len(glob.glob(os.path.join(OUT, pattern))) for pattern in patterns)


def note(text):
    print(text, flush=True)
    # Baidu Sync can transiently lock a just-updated status file.  Status
    # persistence is useful but must never stop the actual analysis watchdog.
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    except PermissionError:
        pass


def main():
    while raw_count() < EXPECTED:
        note(f"waiting: {raw_count()}/{EXPECTED} raw result files")
        time.sleep(60)
    # A final atomic file close can race with the count check on a network-sync
    # directory.  Retry the conservative analyzers instead of treating that
    # transient state as a failed experiment or accepting partial outputs.
    while True:
        note("all 115 raw result files present; running freshness-guarded analysis")
        completed = subprocess.run([sys.executable, "make_eaai_expansion.py"], cwd=DIR)
        if completed.returncode:
            note("analysis guard did not pass yet; retrying in 60 seconds")
            time.sleep(60)
            continue
        completed = subprocess.run([sys.executable, "make_eaai_tex_fragment.py"], cwd=DIR)
        if completed.returncode:
            note("LaTeX fragment generation failed; retrying in 60 seconds")
            time.sleep(60)
            continue
        completed = subprocess.run([sys.executable, "make_updated_main_table.py"], cwd=DIR)
        if completed.returncode:
            note("main-table regeneration failed; retrying in 60 seconds")
            time.sleep(60)
            continue
        note("POSTPROCESS DONE: figures and summary generated")
        return


if __name__ == "__main__":
    main()
