#!/usr/bin/env python3
"""End-to-end test of RL training on a deployment (design §5.11): start an RL training job through the API as a
throw-away Cognito user, follow its stages, check the registered model, optionally delete it.

    rl_training_test.py [--recipe isaaclab_cartpole] [--iterations 50] [--instance ml.g7e.2xlarge] [--keep]
    rl_training_test.py --recipe isaaclab_spot_flat --iterations 300 --model-name spot_test
    rl_training_test.py --recipe fauna_sprout_walk_example --no-smoke --expect-score 0.8   # a Sprout policy, scored

The default (Cartpole, 50 iterations) takes about 10 minutes on a g7e (capacity permitting) and registers a model
with no robot. Exit 0 if the job succeeded and its model is in the catalog.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import sys
import time

import boto3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from smoke_test_api import call  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--recipe", default="isaaclab_cartpole")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--num-envs", type=int)
    ap.add_argument("--instance")
    ap.add_argument("--model-name")
    ap.add_argument("--no-smoke", action="store_true")
    ap.add_argument("--keep", action="store_true", help="keep the training job and its model")
    ap.add_argument("--dataset", help="a fine-tuning recipe's dataset id (e.g. an RL expert's demonstrations)")
    ap.add_argument("--steps", type=int, help="a fine-tuning recipe's steps")
    ap.add_argument("--expect-media", action="store_true", help="fail without a reel and evaluation episodes (M1)")
    ap.add_argument("--expect-score", type=float, help="fail unless the evaluation's tracking_score mean reaches this (Sprout recipes)")
    ap.add_argument("--timeout-min", type=int, default=180)
    ap.add_argument("--resume-from", help="continue this finished training job of the same recipe")
    ap.add_argument("--record-episodes", type=int, help="an expert recipe's number of demonstrations")
    ap.add_argument("--spot", action="store_true", help="train on Spot capacity (resumes from its own checkpoints)")
    ap.add_argument("--randomisation", type=float, help="the task's randomisation level for an Isaac Lab job (design §5.7)")
    ap.add_argument("--body", default="{}", help="extra request fields as JSON (e.g. '{\"evaluate\": {...}}')")
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"rltest-{secrets.token_hex(4)}@example.invalid"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                          UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
    tid, api, tok = None, "", None
    ok = False
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        api = out["ApiUrl"]
        code, rec = call(api, tok, "GET", "/v1/training/recipes")
        print("recipes:", code, [r["name"] for r in rec.get("items", [])], rec.get("mode"))
        name = a.model_name or f"rltest_{secrets.token_hex(3)}"
        body = {"recipe": a.recipe, "modelName": name, "acceptLicence": True, "smoke": not a.no_smoke}
        for k, v in (("iterations", a.iterations), ("numEnvs", a.num_envs), ("instanceType", a.instance),
                     ("dataset", a.dataset), ("steps", a.steps), ("resumeFrom", a.resume_from), ("spot", a.spot),
                     ("recordEpisodes", a.record_episodes), ("randomisation", a.randomisation)):
            if v:
                body[k] = v
        body.update(json.loads(a.body))
        code, t = call(api, tok, "POST", "/v1/trainings", body)
        print("POST /v1/trainings:", code, {k: t.get(k) for k in ("trainingId", "status", "stage", "failureReason", "error")})
        if code != 202:
            return 1
        tid = t["trainingId"]
        deadline, last = time.time() + a.timeout_min * 60, None
        while time.time() < deadline:
            code, t = call(api, tok, "GET", f"/v1/trainings/{tid}")
            if "status" not in t:                     # the Cognito id token lasts an hour: sign in again
                tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                        AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
                time.sleep(5)
                continue
            st = (t["status"], t.get("stage"), (t.get("stages", {}).get(t.get("stage") or "", {}) or {}).get("secondaryStatus"))
            if st != last:
                print(time.strftime("%H:%M:%S"), *st)
                last = st
            if t["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(30)
        print(json.dumps({k: t.get(k) for k in ("status", "failureReason", "smokeResult", "result", "trainMaxRuntimeS")}, indent=1, default=str)[:1800])
        m = t.get("media") or {}
        print("media:", json.dumps({"videos": m.get("videos"), "reel": [
            {"iteration": e.get("iteration"), "clip": bool(e.get("clip")), "return": (e.get("eval") or {}).get("mean_return")}
            for e in m.get("reel") or []], "reference": m.get("reference"), "errors": m.get("errors"),
            "ours": (m.get("evaluation") or {}).get("ours"), "ref": (m.get("evaluation") or {}).get("reference"),
            "robot": (m.get("evaluation") or {}).get("robot"), "reel_url": bool((m.get("urls") or {}).get("reel"))},
            indent=1, default=str)[:3000])
        print("cost:", json.dumps(t.get("cost"), default=str)[:600])
        if a.expect_media and not ((m.get("urls") or {}).get("reel") and (m.get("evaluation") or {}).get("ours")):
            print("FAIL: no reel or no evaluation")
            t["status"] = "failed (media)"
        if a.expect_score is not None:
            score = (((m.get("evaluation") or {}).get("ours") or {}).get("tracking_score") or {}).get("mean")
            print("tracking_score:", score, "expected at least", a.expect_score)
            if score is None or score < a.expect_score:
                print("FAIL: tracking_score below the expected score")
                t["status"] = "failed (score)"
        _, mon = call(api, tok, "GET", f"/v1/trainings/{tid}/monitor?stage=train")
        print("monitor: points", len(mon.get("series") or []), "health", [h["code"] for h in mon.get("health") or []],
              "phases", [p["label"] for p in mon.get("phases") or []])
        _, cat = call(api, tok, "GET", "/v1/catalog")
        in_cat = any(m["name"] == name for m in cat.get("models", []))
        print("model in catalog:", in_cat)
        if t.get("expertDatasetId") and not in_cat:
            # a scripted expert registers only its dataset (design §5.11)
            _, ds = call(api, tok, "GET", f"/v1/datasets/{t['expertDatasetId']}")
            print("dataset:", t["expertDatasetId"], ds.get("status"), (ds.get("summary") or {}).get("episodes"))
            in_cat = ds.get("status") == "succeeded"
        ok = t["status"] == "succeeded" and in_cat
    finally:
        if tid and not a.keep:
            code, _ = call(api, tok, "DELETE", f"/v1/trainings/{tid}")
            print("deleted training job:", code)
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
