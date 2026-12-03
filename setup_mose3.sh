#!/bin/sh
# Optional MoSE3 source for FlowHMR object tracking on the managed Linux ExMR runtime.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
. "$root/tools/posix_install_guard.sh"
rgbmocap_require_posix_install "$root"
python="$root/runtime_exmr/bin/python3.12"
if [ ! -x "$python" ]; then
    echo 'The ExMR runtime is missing. Run ./install.sh first.' >&2
    exit 1
fi
echo 'Optional MoSE3 source setup. Close RGB MoCap before continuing.'
echo 'This reuses ExMR Python. Download the MoSE3 model files from Model Manager.'
exec "$python" -I -X utf8 -B "$root/tools/setup_mose3.py"
