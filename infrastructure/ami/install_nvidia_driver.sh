#!/usr/bin/env bash
# Pin the NVIDIA driver of an ECS-optimized AL2023 GPU AMI to the exact version Isaac Sim was tested on.
#
# Why: the stock ECS GPU AMI pins the R580 branch (580.178.04 in the 20261031 release), but Isaac Sim 6.1/6.2 is
# tested on 595.58.03 (docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html). The RTX shader cache
# is also keyed by driver version, so every sim host must run exactly the same driver. This script:
#   1. stops the AMI's boot-time loader of its pre-archived 580 kernel modules (nvidia-kmod-load.service),
#   2. removes the 580 user-space + archived kmods and their dnf version locks,
#   3. installs the open kernel module (DKMS) + user space (incl. Vulkan/EGL libraries Isaac's RTX renderer needs)
#      at exactly $NVIDIA_DRIVER_VERSION from the NVIDIA amzn2023 repo, and version-locks them,
#   4. regenerates the CDI spec the container toolkit uses to inject the driver into containers.
# Idempotent; run as root. Reboot afterwards (Image Builder does), then run verify_nvidia_driver.sh.
set -euxo pipefail

NVIDIA_DRIVER_VERSION=${NVIDIA_DRIVER_VERSION:-595.58.03}

if nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | grep -qx "$NVIDIA_DRIVER_VERSION"; then
  echo "driver $NVIDIA_DRIVER_VERSION already active"; exit 0
fi

# 1. the AMI's dynamic loader would load its archived 580 module at every boot
systemctl disable --now nvidia-kmod-load.service || true
systemctl stop ecs nvidia-persistenced nvidia-fabricmanager nvidia-mps dcgm nvidia-dcgm 2>/dev/null || true

# 2. unlock and remove the 580 stack. The AMI also ran the EC2 GRID .run installer (for g6f vGPU), which leaves
#    non-RPM 580 libraries in /usr/lib and an nvidia-gridd daemon that fails against a 595 kernel module.
systemctl disable --now nvidia-gridd.service nvidia-topologyd.service 2>/dev/null || true
if [ -x /usr/bin/nvidia-uninstall ]; then nvidia-uninstall --silent || true; fi
rm -f /usr/bin/nvidia-gridd /etc/vulkan/icd.d/nvidia_icd.json
find /usr/lib /usr/lib64 -maxdepth 1 -name '*.so.580.*' -delete 2>/dev/null || true
dnf versionlock delete 'nvidia*' 'kmod*' 'libnvidia*' 'xorg*' 2>/dev/null || true
dnf versionlock list | grep -E 'nvidia|kmod-nvidia|libnvidia' | xargs -r dnf versionlock delete || true
for m in nvidia_uvm nvidia_drm nvidia_modeset nvidia; do modprobe -r "$m" 2>/dev/null || true; done
dnf -y remove 'nvidia-driver*' 'kmod-nvidia*' 'libnvidia*' 'nvidia-persistenced*' 'nvidia-fabricmanager*' \
  'nvidia-settings*' 'nvidia-libXNVCtrl*' 'nvidia-kmod-common*' 'nvidia-modprobe*' 2>/dev/null || true
rm -rf /var/lib/dkms-archive
dkms status | awk -F'[,/: ]+' '/nvidia/ {print $1"/"$2}' | sort -u | xargs -r -n1 dkms remove --all || true

# 3. the exact driver Isaac Sim was tested on (open kernel module: Turing and newer, incl. L4/L40S/RTX PRO)
dnf install -y nvidia-release "dnf-command(versionlock)" "kernel-devel-$(uname -r)" "kernel-headers-$(uname -r)" \
  "kernel-modules-extra-$(uname -r)" dkms
dnf install -y \
  "kmod-nvidia-open-dkms-${NVIDIA_DRIVER_VERSION}" \
  "nvidia-driver-${NVIDIA_DRIVER_VERSION}" \
  "nvidia-driver-libs-${NVIDIA_DRIVER_VERSION}" \
  "nvidia-driver-cuda-${NVIDIA_DRIVER_VERSION}" \
  "nvidia-driver-cuda-libs-${NVIDIA_DRIVER_VERSION}" \
  "nvidia-persistenced-${NVIDIA_DRIVER_VERSION}" \
  "libnvidia-fbc-${NVIDIA_DRIVER_VERSION}" \
  nvidia-container-toolkit
mapfile -t LOCKS < <(rpm -qa --qf '%{name}-%{epoch}:%{version}-%{release}.%{arch}\n' | grep -E -- "-[0-9]+:${NVIDIA_DRIVER_VERSION}-" || true)
[ ${#LOCKS[@]} -gt 0 ] && dnf versionlock add "${LOCKS[@]}"
dnf versionlock 'kernel*' || true   # the DKMS module is built for this kernel

dkms status | grep -q "nvidia.*${NVIDIA_DRIVER_VERSION}.*installed"
systemctl enable nvidia-persistenced || true

# 4. CDI spec (the AMI's container toolkit runs in CDI mode); regenerated again at boot by the toolkit's refresh unit
#    if present, and by robots-sim-cdi.service below otherwise
cat > /etc/systemd/system/robots-sim-cdi.service <<'EOF'
[Unit]
Description=Regenerate the NVIDIA CDI spec for the running driver
After=systemd-modules-load.service nvidia-persistenced.service
Before=docker.service ecs.service

[Service]
Type=oneshot
ExecStartPre=/usr/bin/nvidia-smi
ExecStart=/usr/bin/nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
RemainAfterExit=true

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable robots-sim-cdi.service
# an AMI must not carry the build instance's ECS agent state (it would try to re-register as that instance)
systemctl stop ecs 2>/dev/null || true
rm -rf /var/lib/ecs/data/* /var/log/ecs/* 2>/dev/null || true
echo "$NVIDIA_DRIVER_VERSION" > /etc/robots-sim-nvidia-driver
echo "installed NVIDIA driver $NVIDIA_DRIVER_VERSION; reboot required"
