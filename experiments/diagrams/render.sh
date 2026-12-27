#!/bin/sh
# Renders the diagrams: an animated GIF when the file has steps, an SVG when it does not. Needs d2 0.10 and ffmpeg.
# Usage: ./render.sh [name ...]   (no name: all of them)
cd "$(dirname "$0")" || exit 1
one() {
  n=${1%.d2}
  if grep -q '^steps' "$n.d2"; then
    t=$(mktemp -d) && d2 "$n.d2" "$t/v.mp4" >/dev/null 2>"$t/e" || { cat "$t/e"; exit 1; }
    ffmpeg -v error -y -i "$t/v.mp4" -vf "fps=8,scale='min(1000,iw)':-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none" "$n.gif"; rm -r "$t"
  else d2 "$n.d2" "$n.svg" >/dev/null; fi
}
[ "$1" = one ] && { one "$2"; exit; }
[ $# -eq 0 ] && set -- [0-9]*.d2
printf '%s\n' "$@" | xargs -P 4 -I{} "./$(basename "$0")" one {}
