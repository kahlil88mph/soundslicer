#!/bin/sh
# Install SoundSlicer for the current user (~/.local).
set -e
here=$(cd "$(dirname "$0")" && pwd)
prefix=${PREFIX:-$HOME/.local}
apps="$prefix/share/applications"
icons="$prefix/share/icons/hicolor"
mkdir -p "$prefix/bin" "$apps" "$icons/scalable/apps"
ln -sf "$here/bin/soundslicer" "$prefix/bin/soundslicer"
ln -sf "$here/bin/soundslicer-cli" "$prefix/bin/soundslicer-cli"
rm -f "$apps/soundslicer.desktop"  # name used by older versions
cp "$here/data/io.github.soundslicer.desktop" "$apps/"
cp "$here/data/icons/io.github.soundslicer.svg" "$icons/scalable/apps/"
command -v gtk-update-icon-cache >/dev/null && gtk-update-icon-cache -q -t "$icons" || true
command -v update-desktop-database >/dev/null && update-desktop-database "$apps" || true
echo "Installed to $prefix (make sure $prefix/bin is on your PATH)."
