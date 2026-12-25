#!/usr/bin/env bash
# Run inside the SGLang v1.0.0 container with the server stopped.
set -euo pipefail
usage() { echo "Usage: bash patch_hbm.sh [apply|check|revert]  (default: apply)"; }
action="${1:-apply}"
if (( $# > 1 )); then usage >&2; exit 2; fi
case "$action" in
    apply|check|revert) ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac

dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
patch="$dir/hbm/sglang-v1.0.0-flush-hbm.patch"
[[ -s "$patch" ]] || { echo "Missing patch: $patch" >&2; exit 1; }
command -v git >/dev/null || { echo "git is required" >&2; exit 1; }
python="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
root="$("$python" - <<'PY'
from importlib.util import find_spec
from importlib.metadata import version
from pathlib import Path

v = version("sglang")
if v.split("+")[0] != "1.0.0":
    raise SystemExit(f"Expected SGLang 1.0.0, found {v}")
pkg = Path(find_spec("sglang").origin).resolve().parent
if pkg.parent.name != "python" or not (pkg/"srt/entrypoints/http_server.py").is_file():
    raise SystemExit(f"Expected a python/sglang source checkout, found {pkg}")
print(pkg.parent.parent.as_posix())
PY
)"
echo "SGLang v1.0.0 source: $root"
cd -- "$root"
# Do not let Git discover an unrelated parent checkout and skip all hunks.
ceiling="$(cd .. && pwd -P)"
if command -v cygpath >/dev/null; then ceiling="$(cygpath -am "$ceiling")"; fi
export GIT_CEILING_DIRECTORIES="$ceiling"
srt=python/sglang/srt
module="$srt/managers/hbm_control.py"

verify_install() {
    git apply -R --check "$patch" || return 1
    "$python" - "$module" <<'PY'
import sys
from pathlib import Path
from sglang.srt.managers import hbm_control
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
if Path(hbm_control.__file__).resolve() != Path(sys.argv[1]).resolve():
    raise SystemExit("Imported a different SGLang installation")
if AUTH_LEVELS.get("/flush_hbm_cache") != AuthLevel.ADMIN_FORCE:
    raise SystemExit("Missing admin authentication")
print("Verified /flush_hbm_cache and ADMIN_FORCE")
PY
}

if git apply --check "$patch" 2>/dev/null; then
    echo "Not patched. Patch is applicable."
    [[ "$action" == apply ]] || exit 0
    git apply "$patch"
    if ! verify_install; then
        echo "Verification failed. Reverting this installation." >&2
        git apply -R --check "$patch"
        git apply -R "$patch"
        exit 1
    fi
elif git apply -R --check "$patch" 2>/dev/null; then
    echo "Already patched."
    if [[ "$action" == revert ]]; then
        "$python" - "$module" "$dir/hbm/hbm_control.py" <<'PY'
from pathlib import Path
import sys
installed, expected = map(Path, sys.argv[1:])
if installed.read_text(encoding="utf8") != expected.read_text(encoding="utf8"):
    raise SystemExit(f"Refusing to remove a modified {installed}")
PY
        git apply -R "$patch"
        git apply --check "$patch"
        echo "Reverted. Restart SGLang without the temporary overlay."
        exit 0
    fi
    verify_install
else
    echo "Source conflict or partial patch. No files changed." >&2
    git apply --check "$patch" || true
    exit 1
fi
echo "Start with SGLANG_ADMIN_API_KEY set and ENABLE_HBM_FLUSH=0."
