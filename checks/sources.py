"""Only read the reviewed Mitiq 1.2.0 tutorial sources for the optional examples.

Hashes use UTF-8 with line endings normalized to LF. No download occurs.
"""

from hashlib import sha256

DIGESTS = {
    "calibration-tutorial.md": "157a29e8f48c38564bb3565d2fed648e3d8fed9ffee46188296a1707f9a8ea0b",
    "cirq-ibmq-backends.md": "ac8aa54ccf471c4ced5020f4f58d93283835b03e9955b5d1081dcc3370b5ca79",
    "ggi_summer_school_solved.md": "e26c50d42c10ca0505d65fbdb09422b83123e4a0aa8d105c40655f9815271e9a",
    "ibmq-backends.md": "fc87aba34e9cf1d6e91b4cb608e578e0e4b834f0d936072d80f2033f782d2333",
    "layerwise-folding.md": "0fbe266d8b6d660b4e8f80a3c5428f7efdd06cdd86706cca86e19124182e48da",
    "quantum_simulation_scars_ibmq.md": "39a90085c072fe824a7d1f751597f2ed5922719bcca229fae323fceccf6b4b32",
}


def reviewed(path):
    expected = DIGESTS.get(path.name)
    if not expected:
        raise ValueError(f"Unknown tutorial {path.name}")
    source = path.read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != expected:
        raise ValueError(
            f"Unexpected source for {path.name}. Use a clean Mitiq v1.2.0 checkout."
        )
    return source
