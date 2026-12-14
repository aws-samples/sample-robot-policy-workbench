#!/usr/bin/env bash
# Create a web-app user in the project's Cognito user pool, with a permanent password (no first-login change).
#
#   scripts/add_user.sh <username> [password] [--email <address>]
#
#   username   any sign-in name (e.g. "alice" or "alice@example.com"); case-insensitive, no spaces
#   password   optional; if omitted it is prompted for without echo (keeps it out of shell history and `ps`)
#   --email    optional address stored on the account (used for password recovery); if the username is itself an
#              email address it is used unless --email is given
#
# The user pool is looked up from the deployed CloudFormation stack's outputs, never hard-coded:
#   ROBOTS_SIM_STACK   stack name   (default RobotsSimPlatform)
#   ROBOTS_SIM_REGION  region       (default: the profile's region)
# Password policy: at least 12 characters with upper and lower case letters, a digit and a symbol.
set -euo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit "${1:-1}"; }

ARGS=(); EMAIL=""
while [ $# -gt 0 ]; do
  case $1 in
    -h|--help) usage 0;;
    --email) [ $# -ge 2 ] || usage; EMAIL=$2; shift 2;;
    --email=*) EMAIL=${1#--email=}; shift;;
    *) ARGS+=("$1"); shift;;
  esac
done
[ ${#ARGS[@]} -ge 1 ] && [ ${#ARGS[@]} -le 2 ] || usage

USERNAME=${ARGS[0]}
PASSWORD=${ARGS[1]:-}
STACK=${ROBOTS_SIM_STACK:-RobotsSimPlatform}
REGION=${ROBOTS_SIM_REGION:-$(aws configure get region 2>/dev/null)}   # not AWS_REGION: shells often export a different default region
[ -n "$REGION" ] || { echo "no region: set ROBOTS_SIM_REGION or the profile's region" >&2; exit 2; }
EMAIL_RE='^[^@[:space:]]+@[^@[:space:]]+\.[^@[:space:]]+$'

if [ -z "$USERNAME" ] || [ ${#USERNAME} -gt 128 ] || [[ "$USERNAME" =~ [[:space:]] ]]; then
  echo "error: username must be 1-128 characters without spaces" >&2; exit 1
fi
if [ -z "$EMAIL" ] && [[ "$USERNAME" =~ $EMAIL_RE ]]; then EMAIL=$USERNAME; fi
if [ -n "$EMAIL" ] && ! [[ "$EMAIL" =~ $EMAIL_RE ]]; then
  echo "error: --email is not an email address" >&2; exit 1
fi
if [ -z "$PASSWORD" ]; then
  read -r -s -p "Password for $USERNAME: " PASSWORD; echo
  read -r -s -p "Repeat password: " PASSWORD2; echo
  [ "$PASSWORD" = "$PASSWORD2" ] || { echo "error: passwords do not match" >&2; exit 1; }
fi

POOL_ID=$(aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='UserPoolId'].OutputValue" --output text)
if [ -z "$POOL_ID" ] || [ "$POOL_ID" = "None" ]; then
  echo "error: no UserPoolId output on stack $STACK in $REGION (is the platform deployed?)" >&2; exit 1
fi

ATTRS=()
[ -n "$EMAIL" ] && ATTRS=(--user-attributes Name=email,Value="$EMAIL" Name=email_verified,Value=true)

# Create without sending an invitation, then set the permanent password. If setting the password fails (policy),
# remove the half-created user so the command can simply be re-run.
aws cognito-idp admin-create-user --region "$REGION" --user-pool-id "$POOL_ID" --username "$USERNAME" \
  ${ATTRS[@]+"${ATTRS[@]}"} --message-action SUPPRESS >/dev/null
if ! aws cognito-idp admin-set-user-password --region "$REGION" --user-pool-id "$POOL_ID" --username "$USERNAME" \
     --password "$PASSWORD" --permanent; then
  aws cognito-idp admin-delete-user --region "$REGION" --user-pool-id "$POOL_ID" --username "$USERNAME" || true
  echo "error: password rejected; user not created" >&2; exit 1
fi
echo "created user '$USERNAME'${EMAIL:+ (email $EMAIL)} in user pool $POOL_ID ($REGION); sign in at:"
aws cloudformation describe-stacks --region "$REGION" --stack-name "$STACK" \
  --query "Stacks[0].Outputs[?OutputKey=='WebAppUrl'].OutputValue" --output text
