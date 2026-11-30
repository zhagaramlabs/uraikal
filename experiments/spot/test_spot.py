"""Self-checks for spot.py's machine lifecycle (no cloud calls). Run: python3 experiments/spot/test_spot.py"""
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import spot
import two_regions
from spot import action, has_settings, ls_names, markers, push_settings

# Every row of action()'s table, as watch behaved before the table existed.
for state in ("RUNNING", "STOPPED", "STARTING", "STOPPING", "?"):
    assert action(state, finished=True, failed=False) == ("stop" if state == "RUNNING" else None), state
    assert action(state, finished=True, failed=True) == ("stop" if state == "RUNNING" else None), state
    assert action(state, finished=False, failed=True) is None, state
    assert action(state, finished=False, failed=False) == ("start" if state == "STOPPED" else None), state

# Markers match exactly: worker-1 isn't done because worker-10 is (watch used a substring test).
listing = """2026-11-07 10:00:00          5 worker-10
2026-11-07 10:00:00        812 failed-11
                           PRE a-truncated/
"""
got = ls_names(listing)
assert got == {"worker-10", "failed-11", "a-truncated/"}, got
assert "worker-1" not in got and "failed-1" not in got and ls_names("") == set()

# markers(): rc=1 with empty stderr is an empty prefix; rc=1 with stderr must raise so watch never restarts done VMs.
with patch.object(spot, "r2", return_value=subprocess.CompletedProcess([], 0, stdout=listing, stderr="")):
    assert markers("done", "a") == got
with patch.object(spot, "r2", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="")):
    assert markers("done", "a") == set()
with patch.object(spot, "r2", return_value=subprocess.CompletedProcess([], 1, stdout="", stderr="InvalidAccessKeyId")):
    try:
        markers("done", "a")
    except RuntimeError as e:
        assert "InvalidAccessKeyId" in str(e)
    else:
        raise AssertionError("markers() swallowed rc=1 with non-empty stderr")
with patch.object(spot, "r2", return_value=subprocess.CompletedProcess([], 255, stdout="", stderr="network error")):
    try:
        markers("done", "a")
    except RuntimeError:
        pass
    else:
        raise AssertionError("markers() swallowed rc=255")

# two_regions.py: importing must keep the standing $0.99 ceiling, never silently bump to $2.50.
assert spot.MAX_PRICE == Decimal("0.990") and spot.CEILING == Decimal("0.99"), (spot.MAX_PRICE, spot.CEILING)
assert two_regions.parse_price_args(["up", "d5", "2"]) == (None, False, ["up", "d5", "2"])
assert two_regions.parse_price_args(["--max-price", "1.50", "--allow-above-ceiling", "up", "d5", "2"]) == (
    Decimal("1.50"), True, ["up", "d5", "2"])
try:
    two_regions.apply_price(Decimal("2.50"), allow_above=False)
except SystemExit:
    pass
else:
    raise AssertionError("apply_price allowed > $0.99 without --allow-above-ceiling")
assert spot.MAX_PRICE == Decimal("0.990") and spot.CEILING == Decimal("0.99")
orig_max, orig_ceil = spot.MAX_PRICE, spot.CEILING
try:
    two_regions.apply_price(Decimal("0.75"), allow_above=False)
    assert spot.MAX_PRICE == Decimal("0.75") and spot.CEILING == Decimal("0.99")
    two_regions.apply_price(Decimal("1.50"), allow_above=True)
    assert spot.MAX_PRICE == Decimal("1.50") and spot.CEILING == Decimal("1.50")
finally:
    spot.MAX_PRICE, spot.CEILING = orig_max, orig_ceil

# two_regions.py: start_or_skip swallows only pricing/capacity refusals, not quota/auth/config errors.
assert two_regions.is_start_refusal("nebius ('compute', 'instance', 'start') failed: pricing policy BLOCKED")
assert two_regions.is_start_refusal("RESOURCE_EXHAUSTED: insufficient capacity in zone")
assert not two_regions.is_start_refusal("RESOURCE_EXHAUSTED: quota exceeded")
assert not two_regions.is_start_refusal("UNAUTHENTICATED: bad token")
assert not two_regions.is_start_refusal("INVALID_ARGUMENT: unknown subnet")
refused = two_regions.make_start_or_skip(lambda *a: sys.exit("pricing policy BLOCKED"))
assert refused("compute", "instance", "start", "--id", "i-1") == {}
quota_err = two_regions.make_start_or_skip(lambda *a: sys.exit("RESOURCE_EXHAUSTED: quota exceeded"))
try:
    quota_err("compute", "instance", "start", "--id", "i-1")
except SystemExit:
    pass
else:
    raise AssertionError("start_or_skip swallowed quota error")

# push_settings() writes atomically via spot.env.tmp -> mv spot.env.tmp spot.env and tolerates recycled IPs.
assert "StrictHostKeyChecking=no" in spot.SSH and "UserKnownHostsFile=/dev/null" in spot.SSH
calls = []
def fake_run(cmd, **kw):
    calls.append((cmd, kw))
    return subprocess.CompletedProcess(cmd, 0)
with patch.object(spot.subprocess, "run", side_effect=fake_run):
    assert push_settings("1.2.3.4", "PHASE=a\n")
cmd, kw = calls[0]
assert "spot.env.tmp && mv spot.env.tmp spot.env" in cmd[-1], cmd
assert kw["timeout"] == 30 and kw["input"] == "PHASE=a\n"

# has_settings() passes timeout=30 and treats TimeoutExpired as True (not false NO SETTINGS).
with patch.object(spot.subprocess, "run", side_effect=subprocess.TimeoutExpired("ssh", 30)):
    assert has_settings({"status": {"network_interfaces": [{"public_ip_address": {"address": "1.2.3.4/32"}}]}}) is True

# worker.sh passes bash -n syntax check.
worker_sh = Path(__file__).parent / "worker.sh"
assert subprocess.run(["bash", "-n", str(worker_sh)], capture_output=True).returncode == 0
print("all checks passed")
