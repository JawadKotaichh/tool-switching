"""Write an instrumented copy of the canonical router into the build folder.

The anchors and edits are those of the archived ``instrument.py``. That file is run
with its output redirected here, so the archived study is never written to.
"""
import hashlib
import json
from pathlib import Path
import sys
import types

sys.dont_write_bytecode = True
PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]
INSTRUMENT = ROOT / "results/deployment_aware_pi_v1/instrument.py"
INSTRUMENT_SHA256 = "5e68bbaa8ad8942cf9ff433bb1208b116e8e387a4f438b0346e1987af7b600c8"
# Reviewed canonical sources. A change here needs a new review of the instrumentation.
CANONICAL = {
    "router/native/main.cpp":
        "e2d5a9fa0d6ce594a8d8ab0501d359cf82d6a7fa2ad9039fb8bcebd506066104",
    "router/native/cbb.hpp":
        "31a4025517412035b7afdd88fc168c43b34dd9d5bf888c3f703f1d3022df94f7",
    "router/native/enriched_hgs.hpp":
        "52c44bece4f226b5adbde097db9c67d705214e35bb9edf43a141dc8c57c37ac7",
    "router/native/learned_order.hpp":
        "b0f38349e20dfbea5ef6f2b69a211e123cf20c9a21a9ff2475da53da76716c11",
    "PI-B&B/src/instance.cpp":
        "dae9486bdbfb40681798441747b69b317bc1cc5e7c8ddb950e60398add1e830d",
    "PI-B&B/src/instance.hpp":
        "864578156cdfc6cd52322cf72f5724fe682e6e4585afe6ebe11b38258192fc1f",
    "PI-B&B/src/diagnostic_json.hpp":
        "e634d421ac0828e5ccd863395cfe58eecda2441c446bc405d924ebcff1cfba78",
    "PI-B&B/src/paper_ssp/core.hpp":
        "6daf57744d1a3b7a0c81ed2c7961b81265cd66ce48be51444bb0dc64095d0b5d",
    "PI-B&B/src/paper_ssp/depth1.hpp":
        "2903b4f3eaf0b5faa07787de9cd9146bf05c962e4753d4dbeaaa8547e94000c5",
    "PI-B&B/src/paper_ssp/mlp.hpp":
        "9ca0e732dcbc1a7e94c5297eebbe73c57166e8e1ea2a56889cbf0b8ddafa3ea9",
    "PI-B&B/src/paper_ssp/students.hpp":
        "cbedb90558f8670160564869f9fef14f670fef0420920d06270eb070994aae5d",
    "PE-B&B/src/pe_bb.hpp":
        "4ad5e1ebe76142928304bd6bd671bb444c896545b64d4178d9814054e12aa333",
    "PE-B&B/src/pe_students.hpp":
        "88fd2b5aeb120cd9cf6ebdd77af94adea403e81268935c66c5c8b99baed72106",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise SystemExit(f"ssp_r2_r5_r8 generator: {message}")


def generate(build):
    require(sha(INSTRUMENT) == INSTRUMENT_SHA256, "archived instrument.py changed")
    for name, expected in CANONICAL.items():
        require(sha(ROOT / name) == expected, f"canonical source changed: {name}")
    output = Path(build).resolve()
    require(ROOT / "results" not in output.parents, "refusing to write into archived results")
    destination = output / "native/instrumented"
    destination.mkdir(parents=True, exist_ok=True)
    for old in destination.iterdir():  # only files this generator made
        old.unlink()

    def freeze(path, value):
        Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    audit = types.ModuleType("audit")
    audit.OUT, audit.ROOT, audit.freeze, audit.require, audit.sha = output, ROOT, freeze, require, sha
    previous = sys.modules.get("audit")
    sys.modules["audit"] = audit
    try:
        namespace = {"__name__": "ssp_instrument", "__file__": str(INSTRUMENT)}
        exec(compile(INSTRUMENT.read_text(encoding="utf-8"), str(INSTRUMENT), "exec"), namespace)
        namespace["generate"]()
    finally:
        if previous is None:
            del sys.modules["audit"]
        else:
            sys.modules["audit"] = previous
    own = PACKAGE / "native"
    freeze(output / "sources.json", {
        "canonical": CANONICAL,
        "generated": {p.name: sha(p) for p in sorted(destination.glob("*.?pp"))},
        "package": {p.name: sha(p) for p in sorted(own.iterdir())
                    if p.is_file() and not p.name.startswith("test_")},
        "instrument_sha256": INSTRUMENT_SHA256})


if __name__ == "__main__":
    require(len(sys.argv) == 2, "usage: generate.py BUILD_FOLDER")
    generate(sys.argv[1])
