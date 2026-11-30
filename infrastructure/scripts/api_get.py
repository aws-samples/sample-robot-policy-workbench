#!/usr/bin/env python3
"""GET (or POST a JSON body to) one API route as a throw-away user and print the JSON (the user is deleted at the
end, like the other scripts).

    api_get.py /v1/trainings/<id>/transfer
    api_get.py /v1/training-sweeps --post '{"recipe": "smolvla_base", ...}'
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import string
import sys

import boto3

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from smoke_test_api import call  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--stack", default="RobotsSimPlatform")
    ap.add_argument("--region", default=os.environ.get("ROBOTS_SIM_REGION", "eu-west-2"))
    ap.add_argument("--post", help="a JSON body: POST it instead of GET")
    a = ap.parse_args()
    out = {o["OutputKey"]: o["OutputValue"] for o in
           boto3.client("cloudformation", region_name=a.region).describe_stacks(StackName=a.stack)["Stacks"][0]["Outputs"]}
    idp = boto3.client("cognito-idp", region_name=a.region)
    user = f"get-{secrets.token_hex(4)}@example.invalid"
    pw = "".join(secrets.choice(string.ascii_letters) for _ in range(16)) + "9a!Z"
    idp.admin_create_user(UserPoolId=out["UserPoolId"], Username=user, MessageAction="SUPPRESS",
                          UserAttributes=[{"Name": "email", "Value": user}, {"Name": "email_verified", "Value": "true"}])
    try:
        idp.admin_set_user_password(UserPoolId=out["UserPoolId"], Username=user, Password=pw, Permanent=True)
        tok = idp.initiate_auth(AuthFlow="USER_PASSWORD_AUTH", ClientId=out["UserPoolClientId"],
                                AuthParameters={"USERNAME": user, "PASSWORD": pw})["AuthenticationResult"]["IdToken"]
        code, body = (call(out["ApiUrl"], tok, "POST", a.path, json.loads(a.post)) if a.post
                      else call(out["ApiUrl"], tok, "GET", a.path))
        print(code)
        print(json.dumps(body, indent=1, default=str))
    finally:
        idp.admin_delete_user(UserPoolId=out["UserPoolId"], Username=user)
    return 0 if code in (200, 201, 202) else 1


if __name__ == "__main__":
    sys.exit(main())
