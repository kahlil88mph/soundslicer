#!/bin/sh
# Install SoundSlicer for the current user (~/.local).
set -e
here=$(cd "$(dirname "$0")" && pwd)
prefix=${PREFIX:-$HOME/.local}
mkdir -p "$prefix/bin" "$prefix/share/applications"
ln -sf "$here/bin/soundslicer" "$prefix/bin/soundslicer"
ln -sf "$here/bin/soundslicer-cli" "$prefix/bin/soundslicer-cli"
cp "$here/soundslicer.desktop" "$prefix/share/applications/"
command -v update-desktop-database >/dev/null && update-desktop-database "$prefix/share/applications" || true
echo "Installed to $prefix/bin (make sure it is on your PATH)."
