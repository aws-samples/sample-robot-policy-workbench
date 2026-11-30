#!/usr/bin/env python3
"""End-to-end chat test through the deployed API, exactly as the web app's chat panel drives it: a throw-away
Cognito user starts an operator_chat session with the fm_agent control stack, sends a few messages, prints the
agent's replies and tool calls, ends the session with /end and prints the verdict. The user is deleted afterwards.

    chat_session_test.py [--robot rover] [--stack RobotsSimPlatform] [--region eu-west-2] [--message "..."]...

A cold fleet first starts a GPU instance (several minutes); the script waits up to --ready-timeout for the agent.
"""
from __future__ import annotations

import argparse
import os
import secrets
import string
import sys
import time
from urllib.parse import quote

import boto3

from smoke_test_api import call

DEFAULT_MESSAGES = ["Where are you right now?", "Please drive to the loading bay and tell me what you see.", "/end"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--robot", default="rover")
    ap.add_argument("--message", action="append", help="operator message (repeatable; default: a 3-message script)")
    ap.add_argument("--ready-timeout", type=int, default=1800)
    ap.add_argument("--reply-timeout", type=int, default=600)
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"chat-test-{secrets.token_hex(4)}"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS")
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api = out["ApiUrl"]
        code, run = call(api, tok, "POST", "/v1/runs", {"robot": a.robot, "scene": "warehouse_demo", "task": "operator_chat",
                                                       "controller": "fm_agent", "name": "chat test"})
        if code != 202 or run.get("status") == "failed":
            print("could not start the session:", code, run)
            return 1
        run_id, seen = run["runId"], None
        print(f"session {run_id} ({run['mode']})")

        def poll(until, timeout):
            nonlocal seen
            t0 = time.time()
            while time.time() - t0 < timeout:
                code, chat = call(api, tok, "GET", f"/v1/runs/{run_id}/chat" + (f"?after={quote(seen)}" if seen else ""))
                if code != 200:
                    print("chat poll failed", code, chat)
                    return None
                for m in chat["messages"]:
                    seen = m["itemId"]
                    if m["role"] != "user":
                        print(f"  [{m['role']}] {str(m.get('text') or m.get('tool') or m)[:400]}")
                if until(chat):
                    return chat
                time.sleep(4)
            return None

        if not poll(lambda c: c["agentReady"] or not c["active"], a.ready_timeout):
            print("agent never became ready")
            return 1
        print("agent ready")
        for text in a.message or DEFAULT_MESSAGES:
            print(f"> {text}")
            code, msg = call(api, tok, "POST", f"/v1/runs/{run_id}/chat", {"text": text})
            if code != 202:
                print("post failed", code, msg)
                break
            if text.strip() == "/end":
                break
            replied = {"v": False}

            def got_reply(c):
                replied["v"] |= any(m["role"] == "agent" for m in c["messages"])
                return replied["v"] or not c["active"]

            if not poll(got_reply, a.reply_timeout):
                print("no reply in time")
        t0 = time.time()
        while time.time() - t0 < 300:
            code, d = call(api, tok, "GET", f"/v1/runs/{run_id}")
            if d.get("status") in ("succeeded", "failed", "cancelled"):
                ep = (d.get("episodes") or [{}])[0]
                print(f"session {d['status']}: {ep.get('verdict') or d.get('failureReason')}")
                return 0 if d["status"] == "succeeded" else 1
            time.sleep(5)
        print("session did not finish")
        return 1
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
        print(f"deleted test user {user}")


if __name__ == "__main__":
    sys.exit(main())
