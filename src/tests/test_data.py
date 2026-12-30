"""Tests for bundled potential data and automatic lookup in ``arrayff.data``."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

import arrayff
from arrayff.data import (
    DATA_DIR,
    available_kinds,
    data_dir,
    list_potentials,
    resolve_potential,
)
from arrayff.models import EAM, MEAM, ReaxFF, UF2, UF3, build_potential


def test_data_module_lists_bundled_potentials():
    assert arrayff.data.DATA_DIR == DATA_DIR
    kinds = available_kinds()
    for expected in ("eam", "meam", "reaxff", "uf3"):
        assert expected in kinds
        assert data_dir(expected).is_dir()

    all_files = list_potentials()
    assert "Cu_zhou.eam.alloy" in all_files["eam"]
    assert "CuNi.eam.alloy" in all_files["eam"]
    assert "library.meam" in all_files["meam"]
    assert "Cu.meam" in all_files["meam"]
    assert "ffield.reax.cho" in all_files["reaxff"]
    assert "Nb.uf3" in all_files["uf3"]
    assert all_files["eam"] == list_potentials("eam")


def test_resolve_potential_local_takes_precedence(tmp_path, monkeypatch):
    local = tmp_path / "Cu_zhou.eam.alloy"
    local.write_text("local override\n")
    monkeypatch.chdir(tmp_path)
    assert (
        resolve_potential("Cu_zhou.eam.alloy", "eam").resolve()
        == local.resolve()
    )
    assert resolve_potential(local, "eam") == local


def test_resolve_potential_exact_and_stem_lookup():
    assert (
        resolve_potential("Cu_zhou.eam.alloy", "eam").name
        == "Cu_zhou.eam.alloy"
    )
    assert resolve_potential("Cu_zhou", "eam").name == "Cu_zhou.eam.alloy"
    assert resolve_potential("library", "meam").name == "library.meam"
    assert resolve_potential("Cu", "meam").name == "Cu.meam"
    assert resolve_potential("Nb", "uf3").name == "Nb.uf3"
    assert (
        resolve_potential("ffield.reax.cho", "reaxff").name == "ffield.reax.cho"
    )


def test_resolve_potential_ambiguous_stem_raises():
    # ``ffield.reax`` matches multiple ffield.reax.* files
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve_potential("ffield.reax", "reaxff")


def test_resolve_potential_blocks_path_traversal_and_reports_available():
    with pytest.raises(FileNotFoundError, match="Available built-in"):
        resolve_potential("../meam/Cu.meam", "eam")
    with pytest.raises(FileNotFoundError, match="Cu_zhou.eam.alloy"):
        resolve_potential("does_not_exist.eam.alloy", "eam")


def test_potentials_load_bundled_files_by_name():
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    e_eam = EAM("Cu_zhou").energy(cu)
    e_eam_build = build_potential(
        "eam", potential="Cu_zhou.eam.alloy"
    ).energy(cu)
    assert e_eam == pytest.approx(e_eam_build, rel=1e-12)

    e_meam = MEAM("library", "Cu", elements=("Cu",)).energy(cu)
    assert np.isfinite(e_meam)

    nb = bulk("Nb", "bcc", a=3.3, cubic=True)
    assert np.isfinite(UF3("Nb").energy(nb))
    assert np.isfinite(UF2("Nb.uf3").energy(nb))

    water = Atoms(
        "H2O",
        positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [0.0, 0.96, 0.0]],
        cell=[15.0, 15.0, 15.0],
        pbc=True,
    )
    assert np.isfinite(ReaxFF("ffield.reax.cho").energy(water))


def test_remote_catalog_lookup_offline_fail_fast_and_model_dirs(
    tmp_path, monkeypatch
):
    from arrayff.data import (
        cache_dir,
        fetch_potential,
        get_remote_potential,
        list_remote_potentials,
    )

    monkeypatch.setenv("ARRAYFF_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)

    assert cache_dir("nequip") == tmp_path / "cache" / "nequip"
    assert len(list_remote_potentials("nequip")) == 8
    assert len(list_remote_potentials("deepmd")) == 10

    # Short alias defaults to 0.2; explicit version forms resolve 0.1
    e02 = get_remote_potential("NequIP-OAM-S", "nequip")
    assert e02 is not None and e02.version == "0.2"
    for query, ver in (
        ("NequIP-OAM-S-0.1", None),
        ("NequIP-OAM-S:0.1", None),
        ("NequIP-OAM-S@0.1", None),
        ("NequIP-OAM-S", "0.1"),
    ):
        e01 = get_remote_potential(query, "nequip", version=ver)
        assert e01 is not None and e01.name == "NequIP-OAM-S-0.1"
    with pytest.raises(ValueError, match="Conflicting version"):
        get_remote_potential("NequIP-OAM-S:0.1", "nequip", version="0.2")

    # Offline default download=False fails fast with arrayff fetch hint
    with pytest.raises(FileNotFoundError, match="arrayff fetch"):
        resolve_potential("NequIP-OAM-S-0.1", "nequip")
    with pytest.raises(FileNotFoundError, match="--accept-noncommercial"):
        resolve_potential("DPA4-Nano-OMat24", "deepmd")
    with pytest.raises(PermissionError, match="CC-BY-NC-4.0"):
        fetch_potential("DPA4-Nano-OMat24", accept_noncommercial=False)

    # ARRAYFF_MODEL_DIRS resolves pre-downloaded model offline
    ext_dir = tmp_path / "local_models"
    ext_dir.mkdir()
    fake = ext_dir / "NequIP-OAM-S-0.1.nequip.zip"
    fake.write_bytes(b"offline-cached-payload")
    monkeypatch.setenv("ARRAYFF_MODEL_DIRS", str(ext_dir))
    assert (
        resolve_potential("NequIP-OAM-S-0.1", "nequip").resolve()
        == fake.resolve()
    )
    assert (
        resolve_potential("NequIP-OAM-S", "nequip", version="0.1").resolve()
        == fake.resolve()
    )


def test_remote_fetch_failover_http_range_resume_and_checksum(
    tmp_path, monkeypatch
):
    import hashlib
    import http.server
    import threading

    from arrayff.data import remote as remote_mod

    payload = b"ArrayFF-Resumable-Mirror-Payload-" * 64
    sha256 = hashlib.sha256(payload).hexdigest()
    saw_range: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            del format, args

        def do_GET(self):
            if self.path == "/fail":
                self.send_response(404)
                self.send_header("Connection", "close")
                self.end_headers()
                return
            if self.path == "/corrupt":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(b"X" * len(payload))
                return
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                saw_range.append(rng_hdr)
                start = int(rng_hdr.split("=", 1)[1].split("-", 1)[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        test_entry = remote_mod.RemotePotential(
            name="TestModel-1.0",
            kind="deepmd",
            filename="TestModel-1.0.pt",
            urls=(f"{base}/fail", f"{base}/ok"),
            cn_urls=(f"{base}/fail", f"{base}/ok"),
            version="1.0",
            family="TestModel",
            sha256=sha256,
            size_bytes=len(payload),
            license="CC-BY-NC-4.0",
            requires_noncommercial_ack=True,
        )
        monkeypatch.setattr(
            remote_mod,
            "REMOTE_POTENTIALS",
            (*remote_mod.REMOTE_POTENTIALS, test_entry),
        )
        monkeypatch.setenv("ARRAYFF_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)

        # Pre-seed partial .part file to test Range resume + mirror failover
        cdir = tmp_path / "cache" / "deepmd"
        cdir.mkdir(parents=True)
        part = cdir / "TestModel-1.0.pt.part"
        part.write_bytes(payload[:100])

        out = remote_mod.fetch_potential(
            "TestModel-1.0",
            accept_noncommercial=True,
            progress=False,
        )
        assert out.is_file()
        assert out.read_bytes() == payload
        assert not part.exists()
        assert any("bytes=100-" in h for h in saw_range)

        # Checksum mismatch rejects corrupted payload
        with pytest.raises(ValueError, match="Checksum mismatch"):
            remote_mod.fetch_potential(
                "TestModel-1.0",
                url=f"{base}/corrupt",
                force=True,
                accept_noncommercial=True,
                progress=False,
            )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_fetch_potential_checksum_mirror_failover(
    tmp_path, monkeypatch
) -> None:
    import hashlib
    import http.server
    import threading

    from arrayff.data import remote as remote_mod

    payload = b"valid-model-payload-1234567890"
    sha256 = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = (
                b"corrupt-html-error-page" if self.path == "/bad" else payload
            )
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        entry = remote_mod.RemotePotential(
            name="MirrorFailover-1.0",
            kind="deepmd",
            filename="MirrorFailover-1.0.pt",
            urls=(f"{base}/bad", f"{base}/good"),
            cn_urls=(f"{base}/bad", f"{base}/good"),
            version="1.0",
            family="MirrorFailover",
            sha256=sha256,
            size_bytes=len(payload),
            license="CC-BY-4.0",
        )
        monkeypatch.setattr(
            remote_mod,
            "REMOTE_POTENTIALS",
            (*remote_mod.REMOTE_POTENTIALS, entry),
        )
        monkeypatch.setenv("ARRAYFF_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)
        out = remote_mod.fetch_potential(
            "MirrorFailover-1.0", retries=1, progress=False
        )
        assert out.read_bytes() == payload
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_fetch_potential_resumes_after_interrupted_download(
    tmp_path, monkeypatch
) -> None:
    import hashlib
    import http.server
    import threading

    from arrayff.data import remote as remote_mod

    payload = b"resumable-model-payload-" * 20
    sha256 = hashlib.sha256(payload).hexdigest()
    split = len(payload) // 2
    state = {"calls": 0}
    saw_range: list[str] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            del format, args

        def do_GET(self) -> None:
            state["calls"] += 1
            rng = self.headers.get("Range")
            if rng:
                saw_range.append(rng)
                start = int(rng.removeprefix("bytes=").split("-")[0])
                chunk = payload[start:]
                self.send_response(206)
                self.send_header(
                    "Content-Range",
                    f"bytes {start}-{len(payload) - 1}/{len(payload)}",
                )
                self.send_header("Content-Length", str(len(chunk)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            if state["calls"] == 1:
                self.wfile.write(payload[:split])
                self.wfile.flush()
                return
            self.wfile.write(payload)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        entry = remote_mod.RemotePotential(
            name="ResumeTest-1.0",
            kind="deepmd",
            filename="ResumeTest-1.0.pt",
            urls=(f"http://127.0.0.1:{port}/file",),
            cn_urls=(f"http://127.0.0.1:{port}/file",),
            version="1.0",
            family="ResumeTest",
            sha256=sha256,
            size_bytes=len(payload),
            license="CC-BY-4.0",
        )
        monkeypatch.setattr(
            remote_mod,
            "REMOTE_POTENTIALS",
            (*remote_mod.REMOTE_POTENTIALS, entry),
        )
        monkeypatch.setenv("ARRAYFF_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.delenv("ARRAYFF_MODEL_DIRS", raising=False)

        with pytest.raises(OSError):
            remote_mod.fetch_potential(
                "ResumeTest-1.0", retries=1, progress=False
            )
        part = tmp_path / "cache" / "deepmd" / "ResumeTest-1.0.pt.part"
        assert part.is_file()
        assert part.read_bytes() == payload[:split]

        out = remote_mod.fetch_potential(
            "ResumeTest-1.0", retries=1, progress=False
        )
        assert out.read_bytes() == payload
        assert not part.exists()
        assert any(f"bytes={split}-" in h for h in saw_range)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
