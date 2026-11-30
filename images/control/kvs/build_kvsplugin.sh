#!/usr/bin/env bash
# Build the `kvsplugin` GStreamer element (KVS WebRTC MASTER) for the control image's live view. Runs in the
# Dockerfile's builder stage, on the same base image as the runtime stage, so every library matches.
#
# kvsplugin is NOT the Producer SDK's `kvssink`: kvssink only ingests into a KVS *stream* (storage/HLS) and has no
# WebRTC signaling. kvsplugin (aws-samples/amazon-kinesis-video-streams-demos, gst/gst-kvs-plugin) embeds the KVS
# WebRTC C SDK and the C producer; its CMake fetches both at pinned tags and builds their open-source dependencies
# (OpenSSL 1.1, libsrtp, usrsctp, libwebsockets) from source.
#
# Output (copied to the runtime stage as-is):
#   /opt/kvs/gst/libgstkvsplugin.so     the element                       -> GST_PLUGIN_PATH
#   /opt/kvs/lib/*.so*                  its shared-library closure         -> LD_LIBRARY_PATH (publisher process only)
#   /opt/kvs/src/gst/gst-kvs-plugin/certs/cert.pem   CA bundle; its path is compiled into the plugin
set -euxo pipefail

DEMOS_COMMIT=${KVS_DEMOS_COMMIT:-c8aaf33a133f}   # pins kvsplugin, which pins webrtc-sdk-c v1.7.3 and producer-c v1.4.0
ROOT=/opt/kvs
SRC=$ROOT/src
PLUGIN=$SRC/gst/gst-kvs-plugin

git clone https://github.com/aws-samples/amazon-kinesis-video-streams-demos.git "$SRC"
git -C "$SRC" checkout "$DEMOS_COMMIT"
mkdir -p "$PLUGIN/build"
cd "$PLUGIN/build"
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j"$(nproc)"

mkdir -p "$ROOT/gst" "$ROOT/lib"
cp "$PLUGIN/build/libgstkvsplugin.so" "$ROOT/gst/"
# every shared library the build produced (the SDKs and their bundled open-source deps), symlinks resolved
find "$PLUGIN/build" "$SRC" -name '*.so*' \( -type f -o -type l \) ! -name 'libgstkvsplugin.so' -print0 \
  | xargs -0 -I{} cp -L --no-clobber {} "$ROOT/lib/" 2>/dev/null || true

# check the closure: nothing the plugin needs may be missing at runtime
LD_LIBRARY_PATH=$ROOT/lib ldd "$ROOT/gst/libgstkvsplugin.so" | tee /tmp/ldd.txt
if grep -q 'not found' /tmp/ldd.txt; then echo "kvsplugin has unresolved libraries" >&2; exit 1; fi
GST_PLUGIN_PATH=$ROOT/gst LD_LIBRARY_PATH=$ROOT/lib gst-inspect-1.0 kvsplugin > /tmp/kvsplugin_inspect.txt
head -n 40 /tmp/kvsplugin_inspect.txt

# keep only what the runtime needs: the plugin, its libraries and the CA bundle at its compiled-in path
find "$SRC" -mindepth 1 -maxdepth 1 ! -name gst -exec rm -rf {} +
find "$SRC/gst" -mindepth 1 -maxdepth 1 ! -name gst-kvs-plugin -exec rm -rf {} +
find "$PLUGIN" -mindepth 1 -maxdepth 1 ! -name certs -exec rm -rf {} +
du -sh "$ROOT"
