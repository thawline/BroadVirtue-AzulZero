"""Compile the optional offline research extension against the pinned Ceramic tree."""
from pathlib import Path
import os
import re
import subprocess
import sys
import sysconfig
import pybind11

base = Path(__file__).resolve().parent
os.chdir(base)
deps = Path(".deps")
deps.mkdir(exist_ok=True)
src = Path(os.environ.get("CERAMIC_ROOT", ".deps/ceramic")) / "src"
py = Path(sys.base_prefix)
if sys.version_info[:2] != (3, 11):
    raise SystemExit("Use CPython 3.11 to build the native extension.")
for var, subdir in (("ZIG_GLOBAL_CACHE_DIR", "zig-global"), ("ZIG_LOCAL_CACHE_DIR", "zig-local")):
    os.environ.setdefault(var, str(base / deps / subdir))
sources = sorted(p for folder in ("state", "game", "rules")
                 for p in (src/folder).glob("*.cpp") if not p.name.startswith("py_"))
if not sources:
    raise SystemExit("Missing Ceramic. Follow README.md to check out revision 09033bf7 in .deps/ceramic.")
# Training variant: upstream counts through empty cells in all four scans.
# Patch only our build copy; fail closed if upstream ever changes.
wall = src / "state/wall.cpp"
code, changed = re.subn(r"((?:width|height)\+\+;\s*\})", r"\1 else { break; }",
                        wall.read_text(encoding="utf-8"))
if changed != 4:
    raise RuntimeError("Unexpected Ceramic revision. Expected 09033bf7.")
# Avoid clobbering the first draw if even the recycled supply is too small.
# The upstream termination predicate stops on a missing colour. Only the
# completed-row branch in that predicate is a valid terminal for our labels.
game = src / "game/game.cpp"
state = src / "state/state.cpp"
draw = game.read_text(encoding="utf-8")
finish = state.read_text(encoding="utf-8")
if draw.count("result = state.bag;") != 2 or finish.count("return is_running_out_of_tiles();") != 1:
    raise RuntimeError("Unexpected draw/termination code in Ceramic")
edits = {
    wall: code,
    game: draw.replace("result = state.bag;", "result += state.bag;"),
    state: finish.replace("return is_running_out_of_tiles();", "return false;"),
}
for p, content in edits.items():
    (deps / p.name).write_text(content, encoding="utf-8")
unity = deps / "core.cpp"
unity.write_text("using uint = unsigned int;\n#include <sstream>\n#include <algorithm>\n" +
                 "".join(f'#include "{p.name if p in edits else p.relative_to(src).as_posix()}"\n'
                         for p in sources))
extra = sys.argv[1:] == ["--endgame"]
output = deps / (("ceramic_endgame" if extra else "ceramic_rl") + sysconfig.get_config_var("EXT_SUFFIX"))
if os.name == "nt":
    import ziglang
    compiler = [Path(ziglang.__file__).parent / "zig.exe", "c++"]
    ldflags = [py / "libs/python311.lib"]
else:
    compiler = [os.environ.get("CXX", "c++"), "-fPIC"]
    ldflags = ["-undefined", "dynamic_lookup"] if sys.platform=="darwin" else []
subprocess.run([*compiler, "-std=c++17", "-O2", "-g0", "-DNDEBUG",
                *(["-DAZ22_ENDGAME"] if extra else []), "-shared", "-I", src, "-I", src/"state", "-I", src/"game",
                "-I", pybind11.get_include(), "-I", sysconfig.get_path("include"),
                unity, "bindings.cpp", *ldflags, "-o", output], check=True)
# Preserve the working extension on compiler or import errors.
check = "import ceramic_rl as c; c._supply_checks(); assert hasattr(c,'SearchTree')"
if extra:
    check = f"import sys;sys.path.append({str(base)!r});"+check+";import ceramic_endgame as e;assert e.solve(c.Episode(2,1)) is None"
subprocess.run([sys.executable,"-c",check],cwd=deps,check=True)
output.replace(base/output.name)
print("Built",output.name)
