#!/usr/bin/env bash
# usage: examples/native/build.sh <linux|windows|host> <output file>
# Builds the native demo as one file. `linux` and `windows` use zig, so that the result runs on other machines: on
# any x86-64 Linux with glibc 2.28 (2018) or later and OpenGL 3.3, or on Windows 10 and later. `host` uses $CC and
# $CXX, for this machine only. The sources of GLFW 3.4, Dear ImGui and stb are taken from $GLFW, $IMGUI and $STB, and
# the headers of X11 from $X11_FLAGS. `nix build .#portable` and `nix run .#native` set all of this up.
set -euo pipefail
target=$1 out=$(realpath -m "$2")
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

case $target in
  linux) cc=(zig cc -target x86_64-linux-gnu.2.28) cxx=(zig c++ -target x86_64-linux-gnu.2.28) ;;
  windows) cc=(zig cc -target x86_64-windows-gnu) cxx=(zig c++ -target x86_64-windows-gnu) ;;
  host) cc=("${CC:-cc}") cxx=("${CXX:-c++}") ;;
  *) sed -n 2,7p "$0" >&2; exit 2 ;;
esac

flags=(-O2 -DNDEBUG -I"$GLFW/include" -I"$GLFW/deps" -I"$IMGUI" -I"$IMGUI/backends" -I"$STB")
common=(context init input monitor platform vulkan window egl_context osmesa_context null_init null_monitor null_window null_joystick)
if [ "$target" = windows ]; then
  glfw=("${common[@]}" win32_module win32_time win32_thread win32_init win32_joystick win32_monitor win32_window wgl_context)
  glfw_flags=(-D_GLFW_WIN32 -DUNICODE -D_UNICODE)
  link=(-lgdi32 -luser32 -lshell32 -limm32 -lopengl32 -ldwmapi -Wl,--subsystem,windows)
else
  glfw=("${common[@]}" posix_module posix_time posix_thread posix_poll linux_joystick x11_init x11_monitor x11_window xkb_unicode glx_context)
  glfw_flags=(-D_GLFW_X11 -D_DEFAULT_SOURCE ${X11_FLAGS:-})
  link=(-ldl -lm -lpthread -lrt)
fi
[ "$target" = host ] || link+=(-s)

# Exact arithmetic keeps the runtime in step with the JS one
cpp=(-std=c++17 -DGLFW_INCLUDE_NONE -fno-fast-math -ffp-contract=off)
own=(src/runtime/native/{world,ragdoll,rig}.cpp examples/native/{player,detail,renderer,brain,main,libraries}.cpp)
theirs=("$IMGUI"/imgui{,_draw,_tables,_widgets}.cpp "$IMGUI"/backends/imgui_impl_{glfw,opengl3}.cpp)
pids=()
for file in "${glfw[@]}"; do "${cc[@]}" "${flags[@]}" "${glfw_flags[@]}" -w -c "$GLFW/src/$file.c" -o "$work/glfw_$file.o" & pids+=($!); done
for file in "${own[@]}"; do "${cxx[@]}" "${cpp[@]}" "${flags[@]}" -Wall -c "$file" -o "$work/$(basename "$file" .cpp).o" & pids+=($!); done
for file in "${theirs[@]}"; do "${cxx[@]}" "${cpp[@]}" "${flags[@]}" -w -c "$file" -o "$work/$(basename "$file" .cpp).o" & pids+=($!); done
# zig does not see that the files inside data.S have changed, so their hash goes into the command
hash=$(cat build/MODEL.BIN assets/DEFAULT.GLB assets/RIGMAP.JSON examples/native/generated/* | sha256sum | cut -c 1-16)
"${cc[@]}" -DDATA_HASH="$hash" -c examples/native/data.S -o "$work/data.o" & pids+=($!)
for pid in "${pids[@]}"; do wait "$pid"; done
mkdir -p "$(dirname "$out")"
"${cxx[@]}" -O2 "$work"/*.o "${link[@]}" -o "$out"
