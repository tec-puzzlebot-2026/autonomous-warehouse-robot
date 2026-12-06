import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from main_ros.control.host_manager import link_latest_run, list_runs

def mk(root, sub, name):
    os.makedirs(os.path.join(root, sub, name))
    return os.path.join(root, sub, name)

def test_new_run_wins_even_with_older_clock_name():
    d = tempfile.mkdtemp()
    mk(d, 'logs', 'program_manager_real_2026-12-06_17-50-12')
    before = set(list_runs(d))
    new = mk(d, 'logs', 'program_manager_real_2026-12-06_03-10-00')   # robot clock reset
    path, fresh = link_latest_run(d, known=before)
    assert path == new and fresh and os.path.realpath(os.path.join(d, 'latest')) == new

def test_no_new_run_is_flagged():
    d = tempfile.mkdtemp()
    old = mk(d, 'logs', 'program_manager_real_2026-12-06_17-50-12')
    path, fresh = link_latest_run(d, known=set(list_runs(d)))
    assert path == old and not fresh

def test_main_ros_logs_folder_counts_and_relink():
    d = tempfile.mkdtemp()
    mk(d, 'logs', 'program_manager_real_2026-12-06_17-50-12')
    link_latest_run(d)
    before = set(list_runs(d))
    new = mk(d, 'main_ros_logs', 'program_manager_real_2026-12-06_19-36-02')
    path, fresh = link_latest_run(d, known=before)
    assert path == new and fresh
