#!/usr/bin/env bash
# 停服后安装、检查或回退 HiCache 专用的 HBM 驱逐接口。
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
if AUTH_LEVELS.get("/flush_hbm_cache") != AuthLevel.ADMIN_OPTIONAL:
    raise SystemExit("Unexpected HBM route policy")
print("Verified /flush_hbm_cache")
PY
}

# Match the old patch in full before changing only the new endpoint's policy.
legacy_patch() {
    sed '/^+  "\/flush_hbm_cache":/s/admin_optional/admin_force/' "$patch"
}
set_hbm_policy() {
    "$python" - "$srt/utils/auth_levels.json" "$1" "$2" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
old, new = [f'"/flush_hbm_cache": "{v}"'.encode() for v in sys.argv[2:]]
data = p.read_bytes()
if data.count(old) != 1:
    raise SystemExit("Unexpected HBM route policy")
p.write_bytes(data.replace(old, new))
PY
}
# Upgrade only the exact GLM-only module previously shipped on main.
if [[ -f "$module" && "$(sha256sum "$module" | cut -d' ' -f1)" == "d323e0e5dc76cfccd9a4f32401ee6ab7338e4085a406e178189dcee9a80b1e50" ]]; then
    if [[ "$action" != apply ]]; then
        echo "GLM-only module detected. Run bash patch_hbm.sh before check/revert." >&2
        exit 1
    fi
    if ! git apply --check -R --exclude="$module" "$patch" 2>/dev/null; then
        legacy_patch | git apply --check -R --exclude="$module" -
        set_hbm_policy admin_force admin_optional
    fi
    backup=$(mktemp)
    cp "$module" "$backup"
    cp "$dir/hbm/hbm_control.py" "$module"
    if ! verify_install; then
        cp "$backup" "$module"
        rm -f "$backup"
        exit 1
    fi
    rm -f "$backup"
    echo "Updated HBM module for window pools."
    exit 0
fi

if [[ -f "$module" ]] && legacy_patch | git apply -R --check - 2>/dev/null; then
    echo "Previous HBM patch detected. Run apply to upgrade."
    [[ "$action" != check ]] || exit 0
    if [[ "$action" == revert ]]; then
        legacy_patch | git apply -R -
        echo "Reverted previous patch."
        exit 0
    fi
    set_hbm_policy admin_force admin_optional
    if ! verify_install; then
        set_hbm_policy admin_optional admin_force
        exit 1
    fi
elif git apply --check "$patch" 2>/dev/null; then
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
echo "Next: bash start_glm53_hicache.sh --background or bash start_dsv41_hicache.sh --background"
