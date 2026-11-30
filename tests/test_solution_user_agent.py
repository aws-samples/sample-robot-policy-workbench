"""AWS Solution user-agent tagging (SO0385): the token is a space-delimited section of every SDK request's User-Agent."""
import importlib
import subprocess
import sys
import textwrap

import pytest

boto3 = pytest.importorskip("boto3")

SOLUTION_UA = "AWSSOLUTION/SO0385/v0.1.0"


def _captured_user_agent(env: dict) -> list:
    """Run a fresh interpreter (the hook patches botocore globally), build a request, abort before it is sent."""
    code = textwrap.dedent("""
        from robots_sim_contracts import solution_user_agent  # noqa: F401
        import boto3
        class Stop(Exception): pass
        def grab(request, **kw):
            print("UA=" + request.headers["User-Agent"].decode()); raise Stop()
        for name, call in (("s3", lambda c: c.list_buckets()), ("dynamodb", lambda c: c.list_tables())):
            c = boto3.client(name, region_name="eu-west-2", aws_access_key_id="x", aws_secret_access_key="y")
            c.meta.events.register(f"before-send.{name}.*", grab)
            try: call(c)
            except Stop: pass
            try: call(c)          # the second call must not append the token again
            except Stop: pass
    """)
    out = subprocess.run([sys.executable, "-c", code], env={**env, "PYTHONPATH": "contracts"}, capture_output=True,
                         text=True, check=True).stdout
    return [l[3:] for l in out.splitlines() if l.startswith("UA=")]


def test_clients_carry_solution_user_agent_exactly_once():
    uas = _captured_user_agent({"USER_AGENT_STRING": SOLUTION_UA})
    assert len(uas) == 4
    for ua in uas:
        assert ua.split().count(SOLUTION_UA) == 1


def test_no_variable_leaves_user_agent_alone():
    for ua in _captured_user_agent({}):
        assert "AWSSOLUTION" not in ua


def test_job_environment(monkeypatch):
    from robots_sim_contracts import solution_user_agent as hook
    monkeypatch.setenv("USER_AGENT_STRING", SOLUTION_UA)
    assert hook.job_environment() == {"USER_AGENT_STRING": SOLUTION_UA}
    monkeypatch.delenv("USER_AGENT_STRING")
    assert hook.job_environment() == {}


def test_cdk_token_and_descriptions():
    pytest.importorskip("aws_cdk")
    sys.path.insert(0, "infrastructure/cdk")
    try:
        sol = importlib.import_module("solution")
    finally:
        sys.path.remove("infrastructure/cdk")
    assert sol.USER_AGENT == SOLUTION_UA
    assert sol.description() == "(SO0385) Sample Robot Policy Workbench, v0.1.0"
    assert sol.description("F", "GPU Fleet").startswith("(SO0385F) ")
