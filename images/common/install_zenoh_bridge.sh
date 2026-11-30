#!/usr/bin/env bash
# Install zenoh-bridge-ros2dds (the plane-1 bridge, design §3.8) into /usr/local/bin: the standalone release binary
# (the ros2dds plugin statically linked), pinned by version and SHA-256, for the image's architecture.
#   install_zenoh_bridge.sh <amd64|arm64>
set -euo pipefail
VERSION=1.10.2
case "${1:-amd64}" in
  amd64|x86_64)  ARCH=x86_64;  SHA256=d6c3ff1c6886b9a284dd2b192a0acbdd5240aea266ad07e8febfcc0b6bce06bc ;;
  arm64|aarch64) ARCH=aarch64; SHA256=af4ee9ee4b442a88dcff9051c56ff853025efbaf6ffb8405f7bc24a761b7b9da ;;
  *) echo "unsupported architecture: $1" >&2; exit 1 ;;
esac
ZIP=zenoh-plugin-ros2dds-${VERSION}-${ARCH}-unknown-linux-gnu-standalone.zip
curl -fsSL --retry 3 -o "/tmp/${ZIP}" \
  "https://github.com/eclipse-zenoh/zenoh-plugin-ros2dds/releases/download/${VERSION}/${ZIP}"
echo "${SHA256}  /tmp/${ZIP}" | sha256sum -c -
python3 - "/tmp/${ZIP}" <<'EOF'
import sys, zipfile
zipfile.ZipFile(sys.argv[1]).extract("zenoh-bridge-ros2dds", "/usr/local/bin")
EOF
chmod 0755 /usr/local/bin/zenoh-bridge-ros2dds
rm -f "/tmp/${ZIP}"
/usr/local/bin/zenoh-bridge-ros2dds --version
