#!/usr/bin/env bash
# Run the locked Linux interpreter with PyAV's bundled FFmpeg visible to TorchCodec.
set -eu
env_dir=$(realpath "${1:?usage: physical_ai_video.sh ENVIRONMENT [python arguments...]}")
shift
site="$env_dir/lib/python3.12/site-packages"
libs=$(mktemp -d)
trap 'rm -rf "$libs"' EXIT

# The wheel hashes library names; TorchCodec requests the same major ABI by soname.
for file in "$site"/av.libs/lib{avcodec,avdevice,avfilter,avformat,avutil,swresample,swscale}-*.so.*; do
    [[ -f "$file" ]] || { echo "Missing bundled FFmpeg library: $file" >&2; exit 1; }
    name=${file##*/}
    version=${name#*.so.}
    ln -s "$file" "$libs/${name%%-*}.so.${version%%.*}"
done
LD_LIBRARY_PATH="$libs:$site/av.libs:$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$env_dir/bin/python" "$@"
