"""Remote potential registry, multi-mirror resumable downloader and cache.

Pure Python standard library implementation (no PyTorch dependency) so
``arrayff fetch`` works on minimal HPC login nodes.

Environment variables
---------------------
``ARRAYFF_CACHE_DIR``:
    Read/write cache root (default: ``~/.cache/arrayff``).
``ARRAYFF_MODEL_DIRS``:
    ``os.pathsep``-separated (or semicolon-separated) extra read-only search
    directories for pre-downloaded models (e.g. ``~/.local/nequip-oam-0.1``).
``ARRAYFF_MIRROR``:
    Default mirror policy: ``"auto"`` (default), ``"cn"`` or ``"global"``.
``HF_ENDPOINT``:
    Custom Hugging Face mirror base URL honoured in ``mirror="auto"``.
``ARRAYFF_ZENODO_MIRROR``:
    Optional mirror base URL prepended for Zenodo-hosted NequIP weights.
"""

from __future__ import annotations

import dataclasses as dc
import hashlib
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, overload

from arrayff import __version__

__all__ = [
    "REMOTE_POTENTIALS",
    "RemotePotential",
    "cache_dir",
    "extra_model_dirs",
    "fetch_potential",
    "get_remote_potential",
    "list_remote_potentials",
    "verify_checksum",
]

_CHUNK_SIZE = 1 << 18  # 256 KiB
_USER_AGENT = (
    f"ArrayFF/{__version__} (+https://github.com/LiuGaoyong/ArrayFF)"
)


@dc.dataclass(frozen=True)
class RemotePotential:
    """Catalog entry describing a downloadable pretrained potential file."""

    name: str
    kind: str
    filename: str
    urls: tuple[str, ...]
    version: str = ""
    family: str = ""
    cn_urls: tuple[str, ...] = ()
    sha256: str | None = None
    md5: str | None = None
    size_bytes: int | None = None
    license: str = "CC-BY-4.0"
    homepage: str = ""
    aliases: tuple[str, ...] = ()
    requires_noncommercial_ack: bool = False
    description: str = ""


def _zenodo_url(record_id: str, filename: str) -> str:
    return f"https://zenodo.org/records/{record_id}/files/{filename}?download=1"


def _dpa4_urls(
    ms_repo: str, hf_repo: str, filename: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ms = f"https://modelscope.cn/models/{ms_repo}/resolve/master/{filename}"
    hfm = f"https://hf-mirror.com/{hf_repo}/resolve/main/{filename}"
    hf = f"https://huggingface.co/{hf_repo}/resolve/main/{filename}"
    return (hf, ms, hfm), (ms, hfm, hf)


def _build_catalog() -> tuple[RemotePotential, ...]:
    entries: list[RemotePotential] = []

    # NequIP-OAM 0.2 (default version for NequIP-OAM-{S,M,L,XL})
    for size_tag, nbytes, md5 in (
        ("S", 5_642_702, "8190d6e0a323e40cca098e537a554075"),
        ("M", 26_557_300, "49b6e7a6a0f8989cc307937612a06369"),
        ("L", 56_375_664, "6c09bee835381fed024b0aac772a7761"),
        ("XL", 259_621_869, "11edc4b7d9e612124520c48efd273728"),
    ):
        family = f"NequIP-OAM-{size_tag}"
        name = f"{family}-0.2"
        filename = f"{name}.nequip.zip"
        entries.append(
            RemotePotential(
                name=name,
                kind="nequip",
                filename=filename,
                urls=(_zenodo_url("23472045", filename),),
                cn_urls=(_zenodo_url("23472045", filename),),
                version="0.2",
                family=family,
                md5=md5,
                size_bytes=nbytes,
                license="CC-BY-4.0",
                homepage="https://zenodo.org/records/23472045",
                aliases=(family,),
                description=(
                    f"NequIP-OAM {size_tag} v0.2 universal foundation model "
                    "(OMat24 + MPtrj + sAlex)."
                ),
            )
        )

    # NequIP-OAM 0.1 (historical version)
    for size_tag, nbytes, sha256, md5 in (
        (
            "S",
            5_638_676,
            "63d4bafd872850a014fd21dedeea416b61173a17750dee0b2b8dd2b126f407aa",
            "399a98bf36fc4550bc85d48f35451c6c",
        ),
        (
            "M",
            26_554_438,
            "3b528d235a98d6daa582ab17d4bac44aa108659b8a69046ba8f4f51c257fb328",
            "e5b44583f4421be702b35d76503754cd",
        ),
        (
            "L",
            78_464_590,
            "5d01a4fab228abb3cdb6ace0033f93993729956bca6a42234a2a8816825b9a0f",
            "67144367c710a70a53a8e21acf331980",
        ),
        (
            "XL",
            259_627_903,
            "99c3799b28026f1ecf66c413292038a27a0749d4d4d7cd0b3a642f2e68df9e9c",
            "3d2369c7238eb83a23141abdcb055a8f",
        ),
    ):
        family = f"NequIP-OAM-{size_tag}"
        name = f"{family}-0.1"
        filename = f"{name}.nequip.zip"
        entries.append(
            RemotePotential(
                name=name,
                kind="nequip",
                filename=filename,
                urls=(_zenodo_url("18775904", filename),),
                cn_urls=(_zenodo_url("18775904", filename),),
                version="0.1",
                family=family,
                sha256=sha256,
                md5=md5,
                size_bytes=nbytes,
                license="CC-BY-4.0",
                homepage="https://zenodo.org/records/18775904",
                description=(
                    f"NequIP-OAM {size_tag} v0.1 universal foundation model."
                ),
            )
        )

    # DPA4-OMat24 (v20260805, CC-BY-NC-4.0)
    for tier, nbytes, sha256 in (
        (
            "Nano",
            1_997_147,
            "ded047546c2b44a50e2c850680d77279e2bf3e107c10f1c2fe39a5c344e693f6",
        ),
        (
            "Mini",
            2_701_347,
            "13edeea63448c0f8a0b38e08fd8ba196fb1e2fad5f12486b1cd23320829da268",
        ),
        (
            "Neo",
            4_583_819,
            "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989",
        ),
        (
            "Air",
            20_713_035,
            "7ac5fb696fc057229ceebc33f31f7a96b2f3616ac5b63a512acd1848f2d41a09",
        ),
        (
            "Plus",
            35_550_605,
            "6820a320dc241a4002e6c257ad21983950df178b1f80271a6e6af199adb18567",
        ),
    ):
        family = f"DPA4-{tier}-OMat24"
        name = f"{family}-v20260805"
        filename = f"{name}.pt"
        urls, cn_urls = _dpa4_urls(
            "DeepModelingCommunity/DPA4-OMat24",
            "deepmodelingcommunity/DPA4-OMat24",
            filename,
        )
        entries.append(
            RemotePotential(
                name=name,
                kind="deepmd",
                filename=filename,
                urls=urls,
                cn_urls=cn_urls,
                version="v20260805",
                family=family,
                sha256=sha256,
                size_bytes=nbytes,
                license="CC-BY-NC-4.0",
                homepage=(
                    "https://modelscope.cn/models/"
                    "DeepModelingCommunity/DPA4-OMat24"
                ),
                aliases=(family,),
                requires_noncommercial_ack=True,
                description=(
                    f"DPA-4 {tier} pretrained on OMat24 (non-commercial "
                    "CC-BY-NC-4.0)."
                ),
            )
        )

    # DPA4-OMol (v20260820, CC-BY-NC-4.0)
    for tier, nbytes, sha256 in (
        (
            "Nano",
            2_047_506,
            "cf47f6e407f2c7e57408d72bc7c23f8940c9016fcd744e9dbf2c07783fff84c0",
        ),
        (
            "Mini",
            2_751_706,
            "ae8c2574df58b527f84b5eac4631bd2f5722d99dc62c2b826bea365b02df033c",
        ),
        (
            "Neo",
            4_635_483,
            "cea42bb756ff4397005a4fe5b001069f016ed5440661a0e0fb281b2362419fb4",
        ),
        (
            "Air",
            20_828_114,
            "7967e59eb0e9454f595a2116bec5daf6672b420c08c9d4d88a665ee363b9a1b6",
        ),
        (
            "Plus",
            35_666_961,
            "79167a61dedefb6d0c242377369856e45acfb4ee76a9268ce74d1baae88bb67a",
        ),
    ):
        family = f"DPA4-{tier}-OMol25-100M"
        name = f"{family}-v20260820"
        filename = f"{name}.pt"
        urls, cn_urls = _dpa4_urls(
            "DeepModelingCommunity/DPA4-OMol",
            "deepmodelingcommunity/DPA4-OMol",
            filename,
        )
        entries.append(
            RemotePotential(
                name=name,
                kind="deepmd",
                filename=filename,
                urls=urls,
                cn_urls=cn_urls,
                version="v20260820",
                family=family,
                sha256=sha256,
                size_bytes=nbytes,
                license="CC-BY-NC-4.0",
                homepage=(
                    "https://modelscope.cn/models/"
                    "DeepModelingCommunity/DPA4-OMol"
                ),
                aliases=(family, f"DPA4-{tier}-OMol"),
                requires_noncommercial_ack=True,
                description=(
                    f"DPA-4 {tier} pretrained on OMol25-100M (non-commercial "
                    "CC-BY-NC-4.0)."
                ),
            )
        )

    return tuple(entries)


#: Immutable catalog of downloadable remote pretrained potentials.
REMOTE_POTENTIALS: tuple[RemotePotential, ...] = _build_catalog()


def _validate_kind(kind: str) -> str:
    key = kind.strip().lower()
    if not key or "/" in key or "\\" in key or key in (".", ".."):
        raise ValueError(f"invalid potential data kind {kind!r}")
    return key


def cache_dir(kind: str | None = None) -> pathlib.Path:
    """Return the read/write local cache directory (``ARRAYFF_CACHE_DIR``)."""
    raw = os.environ.get("ARRAYFF_CACHE_DIR", "").strip()
    root = (
        pathlib.Path(raw).expanduser()
        if raw
        else pathlib.Path.home() / ".cache" / "arrayff"
    )
    if kind is None:
        return root
    return root / _validate_kind(kind)


def extra_model_dirs(kind: str | None = None) -> tuple[pathlib.Path, ...]:
    """Return read-only search directories from ``ARRAYFF_MODEL_DIRS``."""
    raw = os.environ.get("ARRAYFF_MODEL_DIRS", "").strip()
    if not raw:
        return ()
    parts: list[str] = []
    for chunk in raw.split(os.pathsep):
        parts.extend(chunk.split(";"))
    out: list[pathlib.Path] = []
    key = None if kind is None else _validate_kind(kind)
    for token in parts:
        cleaned = token.strip()
        if not cleaned:
            continue
        base = pathlib.Path(cleaned).expanduser()
        if key is not None:
            sub = base / key
            if sub.is_dir():
                out.append(sub)
        if base.is_dir():
            out.append(base)
    return tuple(dict.fromkeys(out))


def _split_name_version(
    name: str, version: str | None
) -> tuple[str, str | None]:
    inline_ver: str | None = None
    base = name.strip()
    for sep in (":", "@"):
        if sep in base:
            left, _, right = base.rpartition(sep)
            if left and right:
                base = left.strip()
                inline_ver = right.strip()
                break
    explicit_ver = None if version is None else str(version).strip() or None
    if inline_ver is not None and explicit_ver is not None:
        if inline_ver.lower() != explicit_ver.lower():
            raise ValueError(
                f"Conflicting version specifications for {name!r}: "
                f"inline {inline_ver!r} vs version={explicit_ver!r}."
            )
    return base, (explicit_ver or inline_ver)


def get_remote_potential(
    name: str,
    kind: str | None = None,
    *,
    version: str | None = None,
) -> RemotePotential | None:
    """Look up a remote catalog entry by name, filename, alias, or version."""
    base, wanted_ver = _split_name_version(str(name), version)
    low = base.lower()
    kind_key = None if kind is None else _validate_kind(kind)
    pool = [
        e
        for e in REMOTE_POTENTIALS
        if kind_key is None or e.kind == kind_key
    ]

    if wanted_ver is None:
        for entry in pool:
            if low in (entry.name.lower(), entry.filename.lower()):
                return entry
        for entry in pool:
            if any(low == alias.lower() for alias in entry.aliases):
                return entry
        return None

    ver_low = wanted_ver.lower()
    # Direct match by family + version or alias + version.
    for entry in pool:
        if entry.version.lower() != ver_low:
            continue
        candidates = {
            entry.name.lower(),
            entry.filename.lower(),
            entry.family.lower(),
            *(a.lower() for a in entry.aliases),
        }
        if low in candidates:
            return entry
        # Also allow matching family via other version's aliases (e.g.
        # "NequIP-OAM-S" with version="0.1").
        if entry.family and low == entry.family.lower():
            return entry

    # Match alias on any sibling entry of the same family.
    matched_families = {
        e.family.lower()
        for e in pool
        if e.family
        and (
            low == e.family.lower()
            or any(low == a.lower() for a in e.aliases)
            or low == e.name.lower()
        )
    }
    if matched_families:
        for entry in pool:
            if (
                entry.family.lower() in matched_families
                and entry.version.lower() == ver_low
            ):
                return entry
    return None


@overload
def list_remote_potentials(
    kind: None = None,
) -> dict[str, list[RemotePotential]]: ...


@overload
def list_remote_potentials(kind: str) -> list[RemotePotential]: ...


def list_remote_potentials(
    kind: str | None = None,
) -> dict[str, list[RemotePotential]] | list[RemotePotential]:
    """List catalog entries for one ``kind`` or grouped by ``kind``."""
    if kind is not None:
        key = _validate_kind(kind)
        return [e for e in REMOTE_POTENTIALS if e.kind == key]
    grouped: dict[str, list[RemotePotential]] = {}
    for entry in REMOTE_POTENTIALS:
        grouped.setdefault(entry.kind, []).append(entry)
    return grouped


def _file_digest(path: pathlib.Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def verify_checksum(path: pathlib.Path, entry: RemotePotential) -> bool:
    """Return True if ``path`` matches ``entry``'s SHA-256 (or MD5) digest."""
    if not path.is_file():
        return False
    if entry.sha256:
        return _file_digest(path, "sha256").lower() == entry.sha256.lower()
    if entry.md5:
        return _file_digest(path, "md5").lower() == entry.md5.lower()
    if entry.size_bytes is not None:
        return path.stat().st_size == entry.size_bytes
    return True


def _resolve_urls(
    entry: RemotePotential,
    *,
    mirror: str = "auto",
    custom_url: str | None = None,
) -> list[str]:
    if custom_url:
        return [str(custom_url).strip()]

    policy = (
        os.environ.get("ARRAYFF_MIRROR", "auto").strip().lower()
        if mirror == "auto"
        else str(mirror).strip().lower()
    )
    if policy not in ("auto", "cn", "global"):
        raise ValueError(
            f"mirror must be 'auto', 'cn', or 'global'; got {mirror!r}"
        )

    ordered: list[str] = []
    if entry.kind == "nequip":
        zen_mirror = os.environ.get("ARRAYFF_ZENODO_MIRROR", "").strip()
        if zen_mirror:
            ordered.append(f"{zen_mirror.rstrip('/')}/{entry.filename}")

    hf_endpoint = os.environ.get("HF_ENDPOINT", "").strip()
    if hf_endpoint and policy == "auto":
        base_hf = hf_endpoint.rstrip("/")
        for u in entry.urls:
            if u.startswith("https://huggingface.co/"):
                ordered.append(
                    base_hf + u[len("https://huggingface.co") :]
                )

    if policy == "cn":
        ordered.extend(entry.cn_urls or entry.urls)
        ordered.extend(entry.urls)
    elif policy == "global":
        ordered.extend(entry.urls)
        ordered.extend(entry.cn_urls)
    else:
        # auto: try primary global then CN fallbacks (connection refused fails
        # in ~25ms and immediately fails over to modelscope.cn).
        ordered.extend(entry.urls)
        ordered.extend(entry.cn_urls)

    return list(dict.fromkeys(u for u in ordered if u))


def _download_one_url(
    url: str,
    part_path: pathlib.Path,
    *,
    expected_size: int | None,
    retries: int,
    timeout: float,
    progress: bool,
    stream: Any,
    label: str,
) -> None:
    attempts = max(1, int(retries))
    last_err: BaseException | None = None
    for attempt in range(attempts):
        offset = part_path.stat().st_size if part_path.is_file() else 0
        if expected_size is not None and offset > expected_size:
            part_path.unlink(missing_ok=True)
            offset = 0
        if expected_size is not None and offset == expected_size and offset > 0:
            return

        headers = {"User-Agent": _USER_AGENT}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
                status = getattr(resp, "status", 200)
                if offset > 0 and status == 200:
                    # Server ignored Range header; restart cleanly from 0.
                    offset = 0
                    mode = "wb"
                elif offset > 0 and status == 206:
                    mode = "ab"
                else:
                    offset = 0
                    mode = "wb"

                content_len = resp.headers.get("Content-Length")
                total = expected_size
                if total is None and content_len and content_len.isdigit():
                    total = offset + int(content_len)

                downloaded = offset
                last_report = 0.0
                with part_path.open(mode) as fh:
                    while True:
                        chunk = resp.read(_CHUNK_SIZE)
                        if not chunk:
                            break
                        fh.write(chunk)
                        downloaded += len(chunk)
                        if progress and stream is not None:
                            now = time.monotonic()
                            if now - last_report >= 0.25 or (
                                total is not None and downloaded >= total
                            ):
                                if total:
                                    pct = 100.0 * downloaded / total
                                    done_mib = downloaded / 1048576
                                    tot_mib = total / 1048576
                                    msg = (
                                        f"\rDownloading {label}: "
                                        f"{done_mib:.2f} / {tot_mib:.2f} MiB "
                                        f"({pct:.1f}%)"
                                    )
                                else:
                                    msg = (
                                        f"\rDownloading {label}: "
                                        f"{downloaded / 1048576:.2f} MiB"
                                    )
                                print(msg, end="", file=stream, flush=True)
                                last_report = now
                if progress and stream is not None and last_report > 0.0:
                    print(file=stream, flush=True)
                if expected_size is not None and downloaded < expected_size:
                    raise OSError(
                        f"Incomplete download ({downloaded}/{expected_size} B)"
                    )
                return
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and offset > 0:
                part_path.unlink(missing_ok=True)
            last_err = exc
            try:
                exc.close()
            except Exception:
                pass
            # Do not burn retries on deterministic 404/403 from a mirror.
            if exc.code in (401, 403, 404):
                break
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_err = exc
            # Fail fast to the next mirror on immediate connection refused.
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, ConnectionRefusedError):
                break
        if attempt + 1 < attempts:
            time.sleep(min(8.0, 0.5 * (2**attempt)))

    assert last_err is not None
    raise last_err


def fetch_potential(
    name: str,
    kind: str | None = None,
    *,
    version: str | None = None,
    dest: str | pathlib.Path | None = None,
    mirror: str = "auto",
    url: str | None = None,
    force: bool = False,
    accept_noncommercial: bool = False,
    retries: int = 5,
    timeout: float = 30.0,
    progress: bool = True,
    stream: Any = None,
) -> pathlib.Path:
    """Download a registered remote potential into local cache and verify.

    Supports multi-mirror failover, ``HTTP Range`` resume via ``.part`` files,
    exponential-backoff retries, SHA-256/MD5 checksum verification, and atomic
    commit via ``os.replace``.
    """
    entry = get_remote_potential(name, kind=kind, version=version)
    if entry is None:
        raise KeyError(
            f"Unknown remote potential {name!r}"
            + (f" (kind={kind!r})" if kind else "")
            + (f" (version={version!r})" if version else "")
        )

    if entry.requires_noncommercial_ack and not accept_noncommercial:
        raise PermissionError(
            f"Potential {entry.name!r} is licensed under {entry.license} "
            "(non-commercial use only). Re-run with "
            "--accept-noncommercial (CLI) or accept_noncommercial=True "
            "(Python API) to acknowledge the license before downloading."
        )

    target_dir = (
        pathlib.Path(dest).expanduser()
        if dest is not None
        else cache_dir(entry.kind)
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    final_path = target_dir / entry.filename

    if (
        not force
        and final_path.is_file()
        and verify_checksum(final_path, entry)
    ):
        return final_path

    # Reuse already-verified file from ARRAYFF_MODEL_DIRS when dest is default.
    if not force and dest is None:
        for extra in extra_model_dirs(entry.kind):
            cand = extra / entry.filename
            if cand.is_file() and verify_checksum(cand, entry):
                return cand

    shared_part = target_dir / f"{entry.filename}.part"
    part_path = (
        target_dir
        / f"{entry.filename}.part.{os.getpid()}.{threading.get_ident()}"
    )
    if force:
        shared_part.unlink(missing_ok=True)
        part_path.unlink(missing_ok=True)
    elif shared_part.is_file() and not part_path.is_file():
        try:
            os.replace(shared_part, part_path)
        except OSError:
            pass

    urls = _resolve_urls(entry, mirror=mirror, custom_url=url)
    out_stream = sys.stderr if stream is None else stream
    errors: list[str] = []
    checksum_errors: list[str] = []
    def _handoff_part() -> None:
        if part_path.is_file():
            try:
                os.replace(part_path, shared_part)
            except OSError:
                part_path.unlink(missing_ok=True)

    try:
        for candidate_url in urls:
            try:
                _download_one_url(
                    candidate_url,
                    part_path,
                    expected_size=entry.size_bytes,
                    retries=retries,
                    timeout=timeout,
                    progress=progress,
                    stream=out_stream,
                    label=entry.name,
                )
                if not verify_checksum(part_path, entry):
                    actual = (
                        _file_digest(part_path, "sha256")
                        if entry.sha256
                        else _file_digest(part_path, "md5")
                    )
                    expected = entry.sha256 or entry.md5
                    part_path.unlink(missing_ok=True)
                    msg = (
                        f"Checksum mismatch for {entry.filename} from "
                        f"{candidate_url}: expected {expected}, got {actual}"
                    )
                    checksum_errors.append(msg)
                    errors.append(msg)
                    continue
                os.replace(part_path, final_path)
                return final_path
            except Exception as exc:
                errors.append(f"{candidate_url}: {type(exc).__name__}: {exc}")
    except BaseException:
        _handoff_part()
        raise

    _handoff_part()

    if checksum_errors and len(checksum_errors) == len(errors):
        raise ValueError("; ".join(checksum_errors))
    raise OSError(
        f"Failed to download {entry.name!r} from all mirrors:\n  "
        + "\n  ".join(errors)
    )
