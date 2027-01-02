# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# Copyright 2024-present QwenLM team https://github.com/QwenLM/Qwen2-VL
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# PEP 604 annotations below would evaluate at def time and raise on Python 3.9.
from __future__ import annotations

__all__ = [
    "process_vision_info",
    "UnslothVisionDataCollator",
    "patch_medias_processor",
]

# Re-exported here for backwards compatibility.
from .image_alpha import has_transparency, patch_transformers_palette_alpha, picture_to_rgb
from .image_orientation import turn_upright
from .vlm_tokens import IMAGE_TOKENS, AUDIO_TOKENS, PictureRows, as_image_column, collate_image_column_rows, column_image_count, image_places, place_column_images, short_row, single_image_column, tell_column_images_placed, text_turns_as_parts, _FIXED_BUDGET_MODEL_TYPES, _processor_image_size, _shrink_to_processor_size

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch": raise
    torch = None  # Optional on Apple Silicon.
_no_grad = (lambda function: function) if torch is None else torch.no_grad()
import numpy as np
try:
    from PIL import Image
except ImportError:  # a --no-deps install can lack pillow

    class _MissingPillow:

        def __init__(self, name):
            self._name = name

        def __getattr__(self, attr):
            raise ImportError(
                f"Unsloth: images need pillow (`{self._name}.{attr}`), which is not installed. "
                "Install it with `pip install pillow`."
            )

    Image = _MissingPillow("PIL.Image")
from .pillow_gray16 import patch_pillow_gray16, scales_gray16
patch_pillow_gray16()
patch_transformers_palette_alpha()
import base64
import contextvars
import copyreg
from io import BytesIO
import math
import time
import warnings
import os
import re
import sys
from collections import deque
from functools import lru_cache
from collections.abc import Mapping


import requests
from packaging import version
from typing import Callable, Union, Tuple, List, Dict, Optional, Sequence
from itertools import takewhile
# torchvision is optional: a CPU-only install must still import this module.
try:
    import torchvision
    from torchvision import io, transforms
    from torchvision.transforms import InterpolationMode
    HAS_TORCHVISION = True
except Exception:
    torchvision = None
    HAS_TORCHVISION = False

from .log import logger

from .hf_utils import dtype_from_config, HAS_TORCH_DTYPE

UNSLOTH_ENABLE_LOGGING  = os.environ.get("UNSLOTH_ENABLE_LOGGING",  "0") == "1"

IMAGE_FACTOR = 28
MIN_PIXELS = 4 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
MAX_RATIO = 200

_WARNED_DEGENERATE_ASPECT = False

VIDEO_MIN_PIXELS = 128 * 28 * 28
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_TOTAL_PIXELS = int(float(os.environ.get('VIDEO_MAX_PIXELS', 128000 * 28 * 28 * 0.9)))
if UNSLOTH_ENABLE_LOGGING:
    logger.info(f"Unsloth: set VIDEO_TOTAL_PIXELS: {VIDEO_TOTAL_PIXELS}")
FRAME_FACTOR = 2
FPS = 2.0
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768


def resolve_file_uri_to_path(path):
    """Resolve a local file:// URI (RFC 8089) to a decoded path; anything else is returned unchanged."""
    if not isinstance(path, str) or not path.startswith("file://"):
        return path
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    parsed = urlparse(path)
    netloc = parsed.netloc
    path_part = parsed.path
    # Legacy Windows form file://C:/x parses the drive letter as the authority
    if netloc and len(netloc) == 2 and netloc[1] in (":", "|") and netloc[0].isalpha():
        path_part = f"/{netloc}{path_part}"
        netloc = ""
    if netloc and netloc != "localhost":
        return path
    return url2pathname(path_part) or path


UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR = "UNSLOTH_ALLOW_PRIVATE_URL_FETCH"
UNSLOTH_MAX_MEDIA_DOWNLOAD_MB_VAR   = "UNSLOTH_MAX_MEDIA_DOWNLOAD_MB"
_MAX_MEDIA_REDIRECTS = 5

# Spelled out because ipaddress reports is_private as False for 100.64.0.0/10 (RFC 6598).
_BLOCKED_CIDRS = (
    "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8", "169.254.0.0/16",
    "172.16.0.0/12", "192.0.0.0/24", "192.168.0.0/16", "198.18.0.0/15",
    "224.0.0.0/4", "240.0.0.0/4",
    # fec0::/10 is deprecated but still routed, and only is_site_local sees it.
    "::/128", "::1/128", "fc00::/7", "fe80::/10", "fec0::/10", "ff00::/8",
)

# Metadata services answer on fixed names too; a configured proxy resolves them instead of us.
_BLOCKED_HOSTNAMES = frozenset((
    "metadata.google.internal", "metadata.goog", "metadata",
    "instance-data", "instance-data.ec2.internal",
))


def _allow_private_url_fetch() -> bool:
    # Read per call: notebooks set the env var after `import unsloth`.
    return os.environ.get(UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR, "0") == "1"


def _max_media_download_bytes() -> int:
    try:
        megabytes = float(os.environ.get(UNSLOTH_MAX_MEDIA_DOWNLOAD_MB_VAR, 256))
    except ValueError:
        megabytes = 256.0
    # float() accepts inf and nan, but int() refuses them; inf means no cap.
    if not math.isfinite(megabytes): megabytes = 0.0
    if megabytes <= 0: return 0  # 0 disables the cap
    return int(megabytes * 1024 * 1024)


@lru_cache(maxsize = 1)
def _blocked_networks():
    import ipaddress
    return tuple(ipaddress.ip_network(cidr) for cidr in _BLOCKED_CIDRS)


def _is_blocked_ip(ip) -> bool:
    if (
        ip.is_loopback or ip.is_private or ip.is_link_local
        or ip.is_reserved or ip.is_multicast or ip.is_unspecified
        or getattr(ip, "is_site_local", False)
    ):
        return True
    for network in _blocked_networks():
        if ip.version == network.version and ip in network: return True
    mapped = getattr(ip, "ipv4_mapped", None) or getattr(ip, "sixtofour", None)
    if mapped is not None and _is_blocked_ip(mapped): return True
    return False


def _resolve_host(host: str):
    """Return None if unresolvable. Deliberately uncached: a stale answer could pass a host that now resolves elsewhere."""
    import ipaddress
    import socket

    try:
        # Without SOCK_STREAM, glibc answers once per socket type and each address is dialled three times.
        infos = socket.getaddrinfo(host, None, type = socket.SOCK_STREAM)
    except Exception:
        return None
    addresses = []
    for info in infos:
        try:
            address = ipaddress.ip_address(info[4][0].split("%", 1)[0])
        except ValueError:
            continue
        if address not in addresses: addresses.append(address)
    return tuple(addresses)


def _proxy_applies(url: str) -> bool:
    try:
        from requests.utils import get_environ_proxies
        from urllib.parse import urlparse

        proxies = get_environ_proxies(url, no_proxy = None)
        return bool(proxies.get(urlparse(url).scheme) or proxies.get("all"))
    except Exception:
        return False


def _is_blocked_hostname(host: str) -> bool:
    return host.lower().rstrip(".") in _BLOCKED_HOSTNAMES


def _is_blocked_resolution(addresses) -> bool:
    if addresses is None: return False  # unresolvable, see assert_fetchable_url
    return any(_is_blocked_ip(ip) for ip in addresses)


def _is_blocked_address(host: str) -> bool:
    if _is_blocked_hostname(host): return True
    return _is_blocked_resolution(_resolve_host(host))


def assert_fetchable_url(url: str) -> str:
    _check_fetchable_url(url)
    return url


def _host_forms(host: str) -> tuple:
    """Both spellings, since requests punycodes a non-ASCII host and a unicode-only pin would never match."""
    host = _normalize_host(host)
    wire = _wire_host(host)
    return (host,) if wire == host else (host, wire)


def _normalize_host(host: str) -> str:
    # urllib3 1.x passes IPv6 literals in brackets while 2.x strips them; a pin must match either.
    return host.rstrip(".").strip("[]").lower()


def _resolvable_host(host: str) -> str:
    """Keep the trailing dot: without it, DNS search domains could answer for a different name."""
    wire = _wire_host(_normalize_host(host))
    if host.endswith(".") and wire and not wire.endswith("."):
        return wire + "."
    return wire


def _wire_host(host: str) -> str:
    """The spelling requests sends (UTS-46); getaddrinfo's builtin IDNA can map to a different domain."""
    try:
        host.encode("ascii")
        return host
    except UnicodeEncodeError:
        pass
    try:
        # uts46 matches requests.models.prepare_url.
        import idna
        return idna.encode(host, uts46 = True).decode("ascii").lower()
    except Exception:
        # Without the idna package, requests falls back to the builtin encoding.
        try:
            return host.encode("idna").decode("ascii").lower()
        except Exception:
            return host


def _check_fetchable_url(url: str):
    """Return (host spellings, checked addresses), or _UNPINNED if the guard is off or a proxy picks the address."""
    if _allow_private_url_fetch(): return _UNPINNED
    from urllib.parse import urlparse

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"Unsloth: Refusing to fetch media over the `{parsed.scheme}` scheme. "
            f"Only http and https URLs are fetched; use a local path for local files."
        )
    # urlparse and the HTTP client disagree on the host when the authority contains a backslash.
    if "\\" in parsed.netloc:
        raise ValueError(
            f"Unsloth: Refusing to fetch media from `{url}` since its authority contains "
            f"a backslash, which HTTP clients and URL parsers disagree about."
        )
    # Only the host is screened for percent-encoding, since userinfo may carry escapes.
    if "%" in parsed.netloc.rpartition("@")[2]:
        raise ValueError(
            f"Unsloth: Refusing to fetch media from `{url}` since its host is "
            f"percent-encoded, which HTTP clients and URL parsers disagree about."
        )
    host = parsed.hostname
    if host is None:
        raise ValueError(f"Unsloth: Refusing to fetch media from a URL with no host: `{url}`")
    # Resolve once and pin the answer: a second lookup at connect time would allow DNS rebinding.
    blocked_name = _is_blocked_hostname(host)
    # Resolve the spelling that will be dialled, not the one that was typed.
    addresses = None if blocked_name else _resolve_host(_resolvable_host(host))
    if blocked_name or _is_blocked_resolution(addresses):
        raise ValueError(
            f"Unsloth: Refusing to fetch media from `{host}` since it resolves to a "
            f"loopback, private, link-local or otherwise internal address. "
            f"Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 to allow it."
        )
    # With a proxy the connection goes to the proxy, so there is no address of ours to pin.
    if _proxy_applies(url):
        # A proxy would resolve a name this machine cannot, so its address would never be checked.
        if not addresses:
            raise ValueError(
                f"Unsloth: Refusing to fetch media from `{host}` since this machine cannot "
                f"resolve it and a proxy is configured, so its address is never checked. "
                f"Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 if the proxy is trusted."
            )
        return _UNPINNED
    # Empty addresses pin to nothing: a second lookup of an unresolved name could return an internal address.
    return (_host_forms(host), tuple(str(ip) for ip in addresses or ()))


# Resolving twice allows rebinding; dial the checked IP, keep hostname for Host, SNI, certs.
_PINNED_ADDRESSES = contextvars.ContextVar("unsloth_pinned_addresses", default = None)
# The address is not ours to choose here: the guard is off, or a proxy picks it.
_UNPINNED = "unsloth_unpinned"


class _PinnedConnectionMixin:
    """Dial only the checked address; the hostname must be restored after _new_conn for SNI, certs and Host."""
    def _new_conn(self):
        pinned = _PINNED_ADDRESSES.get()
        if pinned is _UNPINNED: return super()._new_conn()
        host = self._dns_host.rstrip(".").strip("[]").lower()
        if pinned is None:
            raise ValueError(
                f"Unsloth: Refusing to connect to `{host}` for media since the checked "
                f"address for it was not carried this far, so nothing pins where this "
                f"connection lands. Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 to skip "
                f"the destination check entirely."
            )
        hosts, addresses = pinned
        if host not in hosts:
            raise ValueError(
                f"Unsloth: Refusing to connect to `{host}` for media since the checked "
                f"host was `{hosts[0]}`. Only the host the guard checked is fetched."
            )
        if not addresses:
            raise ValueError(
                f"Unsloth: Refusing to fetch media from `{host}` since it did not resolve "
                f"when it was checked. Resolving it again for the connection would leave "
                f"the address unchecked."
            )
        original = self._dns_host
        error = None
        for address in addresses:
            self._dns_host = address
            try:
                return super()._new_conn()
            except Exception as exception:
                error = exception
            finally:
                self._dns_host = original
        raise error


@lru_cache(maxsize = 1)
def _pinned_adapter_class():
    from urllib3.connection import HTTPConnection, HTTPSConnection
    from urllib3.connectionpool import HTTPConnectionPool, HTTPSConnectionPool

    class _PinnedHTTPConnection(_PinnedConnectionMixin, HTTPConnection): pass
    class _PinnedHTTPSConnection(_PinnedConnectionMixin, HTTPSConnection): pass
    class _PinnedHTTPConnectionPool(HTTPConnectionPool):
        ConnectionCls = _PinnedHTTPConnection
    class _PinnedHTTPSConnectionPool(HTTPSConnectionPool):
        ConnectionCls = _PinnedHTTPSConnection

    class _PinnedAddressAdapter(requests.adapters.HTTPAdapter):
        def init_poolmanager(self, *args, **kwargs):
            super().init_poolmanager(*args, **kwargs)
            self.poolmanager.pool_classes_by_scheme = {
                "http" : _PinnedHTTPConnectionPool,
                "https": _PinnedHTTPSConnectionPool,
            }

    # Fail closed if urllib3 ignores pool_classes_by_scheme; pools are lazy, so nothing is dialled.
    probe = _PinnedAddressAdapter()
    try:
        for scheme in ("http", "https"):
            pool = probe.poolmanager.connection_from_url(f"{scheme}://unsloth.invalid")
            if not issubclass(pool.ConnectionCls, _PinnedConnectionMixin):
                raise RuntimeError(f"this urllib3 ignores pool_classes_by_scheme for {scheme}")
    finally:
        probe.close()
    return _PinnedAddressAdapter


def _resolve_no_redirects(*args, **kwargs):
    return iter(())


def _guarded_session():
    session = requests.Session()
    # requests would read each redirect's whole body to precompute response.next, past the download cap.
    session.resolve_redirects = _resolve_no_redirects
    try:
        adapter_class = _pinned_adapter_class()
    except Exception as exception:
        if _allow_private_url_fetch(): return session
        session.close()
        raise ValueError(
            f"Unsloth: Cannot pin media fetches to the address that was checked "
            f"({exception}), so a hostname could resolve to an internal address at "
            f"connect time. Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 to fetch anyway."
        ) from exception
    for prefix in ("http://", "https://"):
        session.mount(prefix, adapter_class())
    return session


def _no_media_auth(request):
    # A set auth stops requests from filling one in from ~/.netrc.
    return request


def _netrc_names_host(host) -> bool:
    # Only an explicit `machine` line counts, never `default`; the paths match those requests reads.
    import netrc
    location = os.environ.get("NETRC")
    paths = (os.path.expanduser(location),) if location else (os.path.expanduser("~/.netrc"), os.path.expanduser("~/_netrc"))
    for path in paths:
        if not os.path.exists(path): continue
        try:
            return host != "default" and host in netrc.netrc(path).hosts
        except Exception:
            return False
    return False


def _media_auth(url):
    """A dataset names the host, so netrc `default` entries and plain-http URLs must not get saved credentials."""
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    if parts.username or parts.password:
        return requests.auth.HTTPBasicAuth(*requests.utils.get_auth_from_url(url))
    if parts.scheme != "https" or not parts.hostname:
        return _no_media_auth
    try:
        auth = requests.utils.get_netrc_auth(url)
    except Exception:
        auth = None
    if auth and _netrc_names_host(parts.hostname):
        return auth
    return _no_media_auth


def _stream_guarded_media(url: str, sink, timeout: int = 30) -> int:
    from urllib.parse import urljoin

    max_bytes = _max_media_download_bytes()
    written = 0
    current = url
    # One session for the whole chain: signed-cookie CDNs need cookies to carry across hops.
    with _guarded_session() as session:
        for _ in range(_MAX_MEDIA_REDIRECTS + 1):
            # Check and pin every hop, so a redirect cannot be rebound either.
            token = _PINNED_ADDRESSES.set(_check_fetchable_url(current))
            try:
                response = session.get(
                    current, stream = True, timeout = timeout, allow_redirects = False,
                    auth = _media_auth(current),
                )
                try:
                    if response.is_redirect or response.is_permanent_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise ValueError(f"Unsloth: Redirect without a Location header while fetching `{url}`")
                        current = urljoin(current, location)
                        continue
                    response.raise_for_status()
                    for chunk in response.iter_content(chunk_size = 1024 * 1024):
                        if not chunk: continue
                        sink.write(chunk)
                        written += len(chunk)
                        if max_bytes and written > max_bytes:
                            raise ValueError(
                                f"Unsloth: Media at `{url}` is larger than the "
                                f"{max_bytes} byte limit. Raise "
                                f"{UNSLOTH_MAX_MEDIA_DOWNLOAD_MB_VAR} to allow larger downloads."
                            )
                    return written
                finally:
                    # A leaked streaming response holds its connection.
                    response.close()
            finally:
                _PINNED_ADDRESSES.reset(token)
    raise ValueError(f"Unsloth: Too many redirects while fetching `{url}`")


def fetch_remote_media_bytes(url: str, timeout: int = 30) -> BytesIO:
    data = BytesIO()
    _stream_guarded_media(url, data, timeout = timeout)
    data.seek(0)
    return data


def fetch_remote_media_to_file(url: str, timeout: int = 30) -> str:
    """Return a temp file path; a decoder given the URL could follow a redirect to an internal host."""
    import tempfile
    from urllib.parse import urlparse

    # Keep the extension: ffmpeg and torchvision sniff the container from it.
    suffix = os.path.splitext(urlparse(url).path)[1][:16] or ".bin"
    handle = tempfile.NamedTemporaryFile(prefix = "unsloth_media_", suffix = suffix, delete = False)
    try:
        with handle as sink:
            _stream_guarded_media(url, sink, timeout = timeout)
    except BaseException:
        try: os.unlink(handle.name)
        except OSError: pass
        raise
    return handle.name


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor

def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor

def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR, min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS
) -> tuple[int, int]:
    if height <= 0 or width <= 0:
        raise ValueError(
            f"height and width must be positive integers, got height={height}, width={width}"
        )
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        # As in transformers' Qwen2-VL processor, an extreme aspect ratio must not round the short side to 0.
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def _refuse_network_share_image(path):
    # Windows os.path.isfile on UNC opens SMB; PIL opens bytes/PathLike, so check decoded form.
    try:
        name = os.fsdecode(path) if isinstance(path, (bytes, os.PathLike)) else path
    except Exception:
        name = path
    if isinstance(name, str) and _is_network_share(name) and not _allow_private_url_fetch():
        raise ValueError(
            f"Unsloth: Refusing an image path on a network share: `{path}`. "
            f"Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 to load images from shares you trust."
        )
    return path


def _decode_image(image, image_processor=None) -> Image.Image:
    # datasets Image(decode=False) rows are {"bytes": None, "path": <str>}; the path may be a URL.
    if isinstance(image, dict) and not image.get("bytes") and isinstance(image.get("path"), str):
        image = image["path"]
    if isinstance(image, bytearray):
        image = bytes(image)
    image_obj = None
    if isinstance(image, Image.Image):
        image_obj = image
    elif isinstance(image, str):
        if image.startswith("http://") or image.startswith("https://"):
            image_obj = Image.open(fetch_remote_media_bytes(image))
        elif image.startswith("file://"):
            image_obj = Image.open(_refuse_network_share_image(resolve_file_uri_to_path(image)))
        elif image.startswith("data:image"):
            if "base64," in image:
                _, base64_data = image.split("base64,", 1)
                data = base64.b64decode(base64_data)
                image_obj = Image.open(BytesIO(data))
        elif os.path.isfile(_refuse_network_share_image(image)):
            image_obj = Image.open(image)
        else:
            # Bare base64, as transformers.image_utils.load_image accepts; else surface the missing path.
            try:
                image_obj = Image.open(BytesIO(base64.decodebytes(image.encode())))
            except Exception:
                image_obj = Image.open(image)
    elif isinstance(image, bytes):
        image_obj = Image.open(BytesIO(image))
    elif isinstance(image, dict):
        if "bytes" in image and image["bytes"]:
            image_obj = Image.open(BytesIO(image["bytes"]))
        elif "path" in image and image["path"]:
            image_obj = Image.open(_refuse_network_share_image(image["path"]))
        elif "url" in image and image["url"]:
            image_obj = Image.open(fetch_remote_media_bytes(image["url"]))

    if image_obj is None:
        raise ValueError(f"Unrecognized image input. We support local path, http url, base64 and PIL.Image, bytes and dict formats. Instead we got `{type(image).__name__}`")
    if image_obj is not image:
        image_obj = turn_upright(image_obj)
    return picture_to_rgb(image_obj, image_processor)


def fetch_image(
    ele: dict,
    size_factor: int = IMAGE_FACTOR,
    image_processor = None,
) -> Image.Image:
    if "image" in ele:
        image = ele["image"]
    else:
        image = ele["image_url"]
        if isinstance(image, dict) and "url" in image:
            image = image["url"]
    image = _decode_image(image, image_processor)
    if "resized_height" in ele and "resized_width" in ele:
        resized_height, resized_width = smart_resize(
            ele["resized_height"],
            ele["resized_width"],
            factor=size_factor or 1,
        )
    elif size_factor is None and "min_pixels" not in ele and "max_pixels" not in ele:
        width, height = image.size
        if min(width, height) <= 3:  # slow processors mistake a side of 1 or 3 for the color channels
            return image.resize((width * 4, height * 4), Image.Resampling.NEAREST)
        return image
    else:
        width, height = image.size
        min_pixels = ele.get("min_pixels", MIN_PIXELS)
        max_pixels = ele.get("max_pixels", MAX_PIXELS)
        resized_height, resized_width = smart_resize(
            height,
            width,
            factor=size_factor or 1,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
    image = image.resize((resized_width, resized_height))

    return image

def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: Union[int, float],
) -> int:
    assert not ("fps" in ele and "nframes" in ele), "Only accept either `fps` or `nframes`"
    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], FRAME_FACTOR)
    else:
        fps = ele.get("fps", FPS)
        min_frames = ceil_by_factor(ele.get("min_frames", FPS_MIN_FRAMES), FRAME_FACTOR)
        max_frames = floor_by_factor(ele.get("max_frames", min(FPS_MAX_FRAMES, total_frames)), FRAME_FACTOR)
        nframes = total_frames / video_fps * fps
        if nframes > total_frames:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]")
        nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
        nframes = floor_by_factor(nframes, FRAME_FACTOR)
    if not (FRAME_FACTOR <= nframes and nframes <= total_frames):
        raise ValueError(f"nframes should in interval [{FRAME_FACTOR}, {total_frames}], but got {nframes}.")
    return nframes


# Each frame thread holds about one more decoded frame (12 MB at 4K).
_PYAV_MAX_THREADS = 8
_PYAV_FRAME_THREADED_CODECS = frozenset(("h264", "hevc", "vp9"))


class _DamagedVideo(Exception):
    pass


def _pyav_decode_threads() -> int:
    """Frame threads for one PyAV decode: this process's share of the CPUs. 1 keeps the plain decode."""
    if os.environ.get("UNSLOTH_VIDEO_DECODE_THREADS", "1") == "0":
        return 1
    from .dataset_num_proc import _ranks_on_this_host, _usable_cpus
    share = _ranks_on_this_host()
    worker = torch.utils.data.get_worker_info()
    if worker is not None:
        share *= max(1, worker.num_workers)
    elif any(getattr(sys.modules.get(name), "parent_process", lambda: None)() is not None
             for name in ("multiprocessing", "multiprocess")):
        return 1  # a datasets.map(num_proc=...) process: its siblings already fill the other cores
    return max(1, min((_usable_cpus() or 1) // share, _PYAV_MAX_THREADS))


def _read_video_pyav(
    video_path: str,
    start: float = 0.0,
    end: Union[float, None] = None,
    sample: Union[Callable, None] = None,
):
    """Frame threads conceal errors differently, so a damaged clip is decoded again without them."""
    threads = _pyav_decode_threads()
    if threads > 1:
        try:
            return _decode_video_pyav(video_path, start, end, sample, threads)
        except _DamagedVideo:
            pass
    return _decode_video_pyav(video_path, start, end, sample)


def _pyav_frames(container, stream, threads: int):
    if threads <= 1 or stream.codec_context.name not in _PYAV_FRAME_THREADED_CODECS:
        yield from container.decode(stream)
        return
    import av

    stream.codec_context.thread_type = "AUTO"
    stream.codec_context.thread_count = threads
    packets, waiting = 0, deque(maxlen=64)
    for packet in container.demux(stream):
        if packet.size and not getattr(packet, "is_discard", False):
            packets += 1
            waiting.append((packets, packet.pts))
        try:
            frames = packet.decode()
        except (av.error.FFmpegError, MemoryError) as exc:
            raise _DamagedVideo from exc
        for frame in frames:
            if frame.is_corrupt:
                raise _DamagedVideo
            for index, (_, pts) in enumerate(waiting):
                if pts == frame.pts:
                    del waiting[index]
                    break
            yield frame
    # FFmpeg drops the errors of packets still in a frame thread at the end: their frames are just missing.
    if any(n > packets - threads for n, _ in waiting):
        raise _DamagedVideo


def _decode_video_pyav(
    video_path: str,
    start: float = 0.0,
    end: Union[float, None] = None,
    sample: Union[Callable, None] = None,
    threads: int = 1,
):
    """(T, C, H, W) uint8 frames in [start, end] seconds plus info; `sample` picks frames once the count is known."""
    import av
    import numpy as np

    frames = []
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        # PyAV before 19 ends the process when it decodes a track FFmpeg has no decoder for.
        if getattr(stream, "codec_context", stream) is None:
            raise ValueError(f"FFmpeg has no decoder for the picture of {video_path}. Save it as H.264 or HEVC.")
        rate = stream.average_rate or stream.guessed_rate
        video_fps = float(rate) if rate else 0.0
        if start and stream.time_base:
            # Seek to the keyframe at or before `start`; the loop below drops the frames between it and `start`.
            try:
                container.seek(int(start / stream.time_base), stream=stream, backward=True)
            except av.error.FFmpegError:
                container.seek(0, stream=stream)
        for frame in _pyav_frames(container, stream, threads):
            when = frame.time
            if when is not None:
                if when < (start or 0.0):
                    continue
                if end is not None and when > end:
                    break
            frames.append(frame if sample is not None else frame.to_ndarray(format="rgb24"))
        if sample is not None:
            total_frames = len(frames)
            info = {"video_fps": video_fps, "total_frames": total_frames}
            if not frames:
                return torch.empty((0, 3, 0, 0), dtype=torch.uint8), info
            frames = [frames[i].to_ndarray(format="rgb24") for i in sample(total_frames, video_fps).tolist()]
            video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
            return video, info
    if not frames:
        return torch.empty((0, 3, 0, 0), dtype=torch.uint8), {"video_fps": video_fps}
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    return video, {"video_fps": video_fps}


def _has_track_without_decoder(video_path: str) -> bool:
    """torchvision's read_video decodes the first picture and sound track; sound without a decoder ends the process."""
    # Opening a file object here would move its position for read_video.
    if not isinstance(video_path, (str, os.PathLike)) or "://" in str(video_path):
        return False
    try:
        import av
        with av.open(video_path) as container:
            first = (*container.streams.video[:1], *container.streams.audio[:1])
            return any(getattr(stream, "codec_context", stream) is None for stream in first)
    except Exception:
        return False


def _read_video_torchvision(
    ele: dict,
) -> tuple[torch.Tensor, float]:
    video_path = resolve_file_uri_to_path(ele["video"])
    if HAS_TORCHVISION and version.parse(torchvision.__version__) < version.parse("0.19.0"):
        if "http://" in video_path or "https://" in video_path:
            warnings.warn("torchvision < 0.19.0 does not support http/https video path, please upgrade to 0.19.0.")
    st = time.time()
    info = None
    if _torchvision_read_video() is not None and not _has_track_without_decoder(video_path):
        try:
            video, audio, info = io.read_video(
                video_path,
                start_pts=ele.get("video_start", 0.0),
                end_pts=ele.get("video_end", None),
                pts_unit="sec",
                output_format="TCHW",
            )
        except TypeError as exc:
            # PyAV 19 removed av.open(metadata_errors=...), which read_video passes.
            if "metadata_errors" not in str(exc):
                raise
    if info is None:
        # No torchvision, no io.read_video (e.g. torchvision 0.29), or PyAV 19.
        video, info = _read_video_pyav(
            video_path, ele.get("video_start", 0.0), ele.get("video_end", None),
            sample=lambda total_frames, video_fps: _sample_frame_indices(ele, total_frames, video_fps),
        )
    try:
        video_fps = info["video_fps"]
    except Exception as e:
        print('error getting video_fps there is probably a path issue', e)
        video_fps = 2.0
    sampled = "total_frames" in info
    total_frames, video_fps = (info["total_frames"] if sampled else video.size(0)), video_fps
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: torchvision:  {video_path=}, {total_frames=}, {video_fps=}, time={time.time() - st:.3f}s")
    indices = _sample_frame_indices(ele, total_frames, video_fps)
    if not sampled:
        video = video[indices]
    return video, _sampled_fps(indices.tolist(), total_frames, video_fps)


def _sample_frame_indices(ele: dict, total_frames: int, video_fps: float) -> torch.Tensor:
    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
    return torch.linspace(0, total_frames - 1, nframes).round().long()


class _SampledFps(float):
    source = None  # (frames taken, clip length in frames, file fps)


def _sampled_fps(indices: list, total_frames: int, video_fps: float) -> _SampledFps:
    rate = _SampledFps(len(indices) / max(total_frames, 1e-6) * video_fps)
    if video_fps > 0 and indices[-1] > indices[0]:
        # Counted from the first frame: a part cut out with `video_start` starts at 0.
        rate.source = [i - indices[0] for i in indices], total_frames, video_fps
    return rate


def is_decord_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("decord") is not None


def calculate_video_frame_range(
    ele: dict,
    total_frames: int,
    video_fps: float,
) -> tuple[int, int, int]:
    """`video_start`/`video_end` are in seconds; returns (start_frame, end_frame, frame_count), end inclusive."""
    if video_fps <= 0:
        raise ValueError("video_fps must be a positive number")
    if total_frames <= 0:
        raise ValueError("total_frames must be a positive integer")

    video_start = ele.get("video_start", None)
    video_end = ele.get("video_end", None)
    if video_start is None and video_end is None:
        return 0, total_frames - 1, total_frames

    max_duration = total_frames / video_fps
    if video_start is not None:
        video_start_clamped = max(0.0, min(video_start, max_duration))
        start_frame = math.ceil(video_start_clamped * video_fps)
    else:
        start_frame = 0
    if video_end is not None:
        video_end_clamped = max(0.0, min(video_end, max_duration))
        end_frame = math.floor(video_end_clamped * video_fps)
        end_frame = min(end_frame, total_frames - 1)
    else:
        end_frame = total_frames - 1

    if start_frame >= end_frame:
        raise ValueError(
            f"Invalid time range: Start frame {start_frame} (at {video_start_clamped if video_start is not None else 0}s) "
            f"exceeds end frame {end_frame} (at {video_end_clamped if video_end is not None else max_duration}s). "
            f"Video duration: {max_duration:.2f}s ({total_frames} frames @ {video_fps}fps)"
        )

    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: calculate video frame range: {start_frame=}, {end_frame=}, {total_frames=} from {video_start=}, {video_end=}, {video_fps=:.3f}")
    return start_frame, end_frame, end_frame - start_frame + 1


def _read_video_decord(
    ele: dict,
) -> tuple[torch.Tensor, float]:
    import decord
    video_path = resolve_file_uri_to_path(ele["video"])
    st = time.time()
    vr = decord.VideoReader(video_path)
    total_frames, video_fps = len(vr), vr.get_avg_fps()
    start_frame, end_frame, total_frames = calculate_video_frame_range(
        ele,
        total_frames,
        video_fps,
    )
    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
    idx = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
    video = vr.get_batch(idx).asnumpy()
    video = torch.from_numpy(video).permute(0, 3, 1, 2)  # asnumpy() returns a fresh array
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: decord:  {video_path=}, {total_frames=}, {video_fps=}, time={time.time() - st:.3f}s")
    return video, _sampled_fps(idx, total_frames, video_fps)


def is_torchcodec_available() -> bool:
    try:
        import importlib.util
        if importlib.util.find_spec("torchcodec") is None:
            return False
        from torchcodec.decoders import VideoDecoder
        return True
    except (ImportError, AttributeError, Exception):
        return False


def _read_video_torchcodec(
    ele: dict,
) -> tuple[torch.Tensor, float]:
    from torchcodec.decoders import VideoDecoder
    TORCHCODEC_NUM_THREADS = int(os.environ.get('TORCHCODEC_NUM_THREADS', 8))
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: set TORCHCODEC_NUM_THREADS: {TORCHCODEC_NUM_THREADS}")
    video_path = resolve_file_uri_to_path(ele["video"])
    st = time.time()
    decoder = VideoDecoder(video_path, num_ffmpeg_threads=TORCHCODEC_NUM_THREADS)
    video_fps = decoder.metadata.average_fps
    total_frames = decoder.metadata.num_frames
    start_frame, end_frame, total_frames = calculate_video_frame_range(
        ele,
        total_frames,
        video_fps,
    )
    nframes = smart_nframes(ele, total_frames=total_frames, video_fps=video_fps)
    idx = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
    video = decoder.get_frames_at(indices=idx).data
    # Ensure channel-first layout (T, C, H, W). torchcodec returns NHWC.
    if hasattr(video, "ndim") and video.ndim == 4:
        if video.shape[-1] in (1, 3, 4) and video.shape[1] not in (1, 3, 4):
            video = video.permute(0, 3, 1, 2).contiguous()
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: torchcodec:  {video_path=}, {total_frames=}, {video_fps=}, time={time.time() - st:.3f}s")
    return video, _sampled_fps(idx, total_frames, video_fps)


def _resize_video(video: torch.Tensor, height: int, width: int) -> torch.Tensor:
    if HAS_TORCHVISION:
        return transforms.functional.resize(
            video, [height, width], interpolation=InterpolationMode.BICUBIC, antialias=True,
        )
    # Bit-identical to torchvision's tensor resize: float bicubic + antialias, round, clamp.
    out = torch.nn.functional.interpolate(
        video.float(), size=(height, width), mode="bicubic", align_corners=False, antialias=True,
    )
    if not video.is_floating_point():
        out = out.round_().clamp_(torch.iinfo(video.dtype).min, torch.iinfo(video.dtype).max)
    return out.to(video.dtype)


def _torchvision_read_video():
    return getattr(io, "read_video", None) if HAS_TORCHVISION else None


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _read_video_cv2(
    ele: dict,
) -> tuple[torch.Tensor, float]:
    """Reads through OpenCV, which mlx-vlm depends on: Apple Silicon has no other decoder."""
    import cv2

    video_path = resolve_file_uri_to_path(ele["video"])
    st = time.time()

    def _count_frames():
        cap = cv2.VideoCapture(video_path)
        try:
            n = 0
            while cap.grab():
                n += 1
            return n
        finally:
            cap.release()

    def _decode(expected_total):
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise ValueError(f"Unsloth: OpenCV could not open video `{video_path}`.")
            video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            total = expected_total or int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                # Streams without an index report 0 (or -1): count by decoding.
                total = _count_frames()
            try:
                start_frame, end_frame, span = calculate_video_frame_range(ele, total, video_fps)
                nframes = smart_nframes(ele, total_frames=span, video_fps=video_fps)
            except ValueError:
                # The request may only be invalid against the container's estimate: recount once, then judge.
                counted = _count_frames() if expected_total is None else total
                if counted == total:
                    raise
                return _decode(counted)
            idx = torch.linspace(start_frame, end_frame, nframes).round().long().tolist()
            wanted = {}
            for i in idx:
                wanted[i] = wanted.get(i, 0) + 1
            frames, seen = [], 0
            while seen <= idx[-1] and cap.grab():
                if seen in wanted:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    frames.extend([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)] * wanted[seen])
                seen += 1
            if expected_total is None and seen == total and cap.grab():
                # The container under-reported its length: count the rest so the caller resamples the whole clip.
                seen += 1
                while cap.grab():
                    seen += 1
                return [], idx, seen, span, video_fps
            return frames, idx, seen, span, video_fps
        finally:
            cap.release()

    frames, idx, seen, span, video_fps = _decode(None)
    if len(frames) < len(idx) and seen > 0:
        # CAP_PROP_FRAME_COUNT is a container estimate; resample on the frames that decoded.
        frames, idx, seen, span, video_fps = _decode(seen)
    if len(frames) < len(idx):
        raise ValueError(f"Unsloth: OpenCV decoded {len(frames)} of {len(idx)} frames from `{video_path}`.")
    video = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: cv2:  {video_path=}, {span=}, {video_fps=}, time={time.time() - st:.3f}s")
    return video, _sampled_fps(idx, span, video_fps)


VIDEO_READER_BACKENDS = {
    "decord": _read_video_decord,
    "torchvision": _read_video_torchvision,
    "torchcodec": _read_video_torchcodec,
    "pyav": _read_video_torchvision,
    "cv2": _read_video_cv2,
}

FORCE_UNSLOTH_VIDEO_READER = os.getenv("FORCE_UNSLOTH_VIDEO_READER", None)


@lru_cache(maxsize=1)
def get_video_reader_backend() -> str:
    if FORCE_UNSLOTH_VIDEO_READER is not None:
        video_reader_backend = FORCE_UNSLOTH_VIDEO_READER
    elif is_decord_available():
        video_reader_backend = "decord"
    elif is_torchcodec_available():
        video_reader_backend = "torchcodec"
    elif _torchvision_read_video() is not None and (_module_available("av") or not _module_available("cv2")):
        # read_video decodes through PyAV.
        video_reader_backend = "torchvision"
    elif _module_available("av"):
        video_reader_backend = "pyav"
    elif _module_available("cv2"):
        video_reader_backend = "cv2"
    elif HAS_TORCHVISION:
        video_reader_backend = "torchvision"
    else:
        raise ValueError("Unsloth: No video reader backend available, please install decord, torchcodec, torchvision, av or opencv-python to process video inputs.")
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: unsloth_zoo/vision_utils using {video_reader_backend} to read video.")
    return video_reader_backend


def _ffmpeg_protocol(source: str) -> str:
    """Protocol ffmpeg would pick, or "" for a path: `name:` needs no `//`; a one-letter prefix is a Windows drive."""
    match = re.match(r"([A-Za-z0-9+.-]+)(:|,)", source)
    if not match or len(match.group(1)) < 2:
        return ""
    name = match.group(1).lower()
    if match.group(2) == ",":
        return name if name == "subfile" and ":" in source[match.end():] else ""
    return name


_LOCAL_SHARE_HOSTS = ("", "localhost", "wsl$", "wsl.localhost")
_WINDOWS = os.name == "nt"


def _is_network_share(path: str) -> bool:
    """On Windows, UNC paths and file: URLs naming a remote host open SMB; elsewhere `//x` is an ordinary path."""
    if not _WINDOWS:
        return False
    p = path.replace("\\", "/")
    if p[:5].lower() == "file:":
        p = p[5:]
        if p.startswith("//"):
            host = p[2:].split("/", 1)[0]
            if host.lower() not in _LOCAL_SHARE_HOSTS:
                return True
            p = p[2 + len(host):]
    if p.startswith(("//?/", "//./")):
        rest = p[4:]
        if rest.upper().startswith("UNC/"):
            p = "//" + rest[4:]
        else:
            # A drive or a volume GUID is local; GLOBALROOT/Device/Mup reaches the redirector.
            return re.match(r"([A-Za-z]:|Volume\{[0-9A-Fa-f-]+\})(/|$)", rest) is None
    return p.startswith("//") and p[2:].split("/", 1)[0].lower() not in _LOCAL_SHARE_HOSTS


# Playlists make ffmpeg open their entries itself, bypassing our checks; no real video starts like this.
_PLAYLIST_HEADS = (b"#EXTM3U", b"<", b"ffconcat", b"\xef\xbb\xbf", b" ", b"\t", b"\r", b"\n")


def _refuse_playlist(path: str, source: str) -> None:
    with open(path, "rb") as handle:
        _refuse_playlist_head(handle.read(64), source)


def _refuse_playlist_head(head: bytes, source: str) -> None:
    if head.startswith(_PLAYLIST_HEADS):
        raise ValueError(f"Unsloth: Refusing a playlist or document as a video URL: `{source}`")


def _data_uri_head(source: str) -> bytes:
    import base64
    from urllib.parse import unquote_to_bytes

    header, _, payload = source.partition(",")
    # As FFmpeg's data_uri.c: any parameter that case-insensitively prefixes "base64" selects base64.
    params = header.split(";")[1:]
    if params and params[-1] == "":
        params.pop()  # a trailing ';' ends the loop before an empty parameter
    if any("base64".startswith(p.lower()) for p in params):
        # Trim ourselves: newer CPython (3.13.17, 3.15) non-strict b64decode raises on data after padding.
        chunk = re.sub(r"[^A-Za-z0-9+/=]", "", payload[:256]).split("=", 1)[0]
        chunk = chunk[: len(chunk) - (len(chunk) % 4 == 1)]
        return base64.b64decode(chunk + "=" * (-len(chunk) % 4), validate = False)
    return unquote_to_bytes(payload[:256])


def fetch_video(ele: dict, image_factor: int = IMAGE_FACTOR, return_video_sample_fps: bool = False, clip_frames: Optional[int] = None, image_processor = None) -> Union[torch.Tensor, list[Image.Image]]:
    """With `clip_frames`, read that many frames and keep the size, unless `ele` sets its own rate or size."""
    keep_size = bool(clip_frames) and all(ele.get(k) is None for k in (
        "min_pixels", "max_pixels", "total_pixels", "resized_height", "resized_width",
    ))
    if isinstance(ele["video"], str):
        if clip_frames and all(ele.get(k) is None for k in ("fps", "nframes", "min_frames", "max_frames")):
            even = ceil_by_factor(clip_frames, FRAME_FACTOR)
            ele = dict(ele, min_frames = even, max_frames = even)
        # Pick the decoder first: if none is installed, a temp file would strand.
        video_reader_backend = get_video_reader_backend()
        # The decoders follow redirects unchecked, so download through the guard and decode the local file.
        downloaded = None
        source = ele["video"]
        scheme = _ffmpeg_protocol(source)
        if scheme in ("http", "https"):
            downloaded = fetch_remote_media_to_file(source)
            ele = dict(ele)
            ele["video"] = downloaded
            try:
                _refuse_playlist(downloaded, source)
            except BaseException:
                try: os.unlink(downloaded)
                except OSError: pass
                raise
        elif scheme == "data":
            _refuse_playlist_head(_data_uri_head(source), source)
        elif scheme not in ("", "file"):
            # rtsp://, tcp://, ftp:// ... would be dialled by ffmpeg with no address checks.
            raise ValueError(f"Unsloth: Refusing a video URL with an unsupported scheme: `{source}`")
        elif _is_network_share(resolve_file_uri_to_path(source)) and not _allow_private_url_fetch():
            # Resolved first: file://C:/x is a drive, file:///%5chost/... decodes to a UNC path.
            raise ValueError(
                f"Unsloth: Refusing a video path on a network share: `{source}`. "
                f"Set {UNSLOTH_ALLOW_PRIVATE_URL_FETCH_VAR}=1 to load videos from shares you trust."
            )
        else:
            # ffmpeg opens a local playlist's entries itself, including file://host/share.
            local_path = resolve_file_uri_to_path(source)
            if os.path.isfile(local_path):
                _refuse_playlist(local_path, source)
        try:
            try:
                video, sample_fps = VIDEO_READER_BACKENDS[video_reader_backend](ele)
            except Exception as e:
                if video_reader_backend in ("torchvision", "pyav") or not (
                    _torchvision_read_video() is not None or _module_available("av")
                ):
                    raise
                if UNSLOTH_ENABLE_LOGGING:
                    logger.warning(f"Unsloth: video_reader_backend {video_reader_backend} error, use torchvision as default, msg: {e}")
                video, sample_fps = VIDEO_READER_BACKENDS["torchvision"](ele)
        finally:
            if downloaded is not None:
                try: os.unlink(downloaded)
                except OSError: pass

        if keep_size:
            return (video, sample_fps) if return_video_sample_fps else video

        nframes, _, height, width = video.shape
        min_pixels = ele.get("min_pixels", VIDEO_MIN_PIXELS)
        total_pixels = ele.get("total_pixels", VIDEO_TOTAL_PIXELS)
        max_pixels = max(min(VIDEO_MAX_PIXELS, total_pixels / nframes * FRAME_FACTOR), int(min_pixels * 1.05))
        max_pixels_supposed = ele.get("max_pixels", max_pixels)

        if max_pixels_supposed > max_pixels:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: The given max_pixels[{max_pixels_supposed}] exceeds limit[{max_pixels}].")

        max_pixels = min(max_pixels_supposed, max_pixels)

        if "resized_height" in ele and "resized_width" in ele:
            resized_height, resized_width = smart_resize(
                ele["resized_height"],
                ele["resized_width"],
                factor=image_factor,
            )
        else:
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=image_factor,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        video = _resize_video(video, resized_height, resized_width)
        if return_video_sample_fps:
            return video, sample_fps
        return video
    else:
        assert isinstance(ele["video"], (list, tuple))
        process_info = ele.copy()
        process_info.pop("type", None)
        process_info.pop("video", None)
        images = [
            fetch_image(
                {"image": video_element, **process_info}, size_factor=None if keep_size else image_factor,
                image_processor=image_processor,
            )
            for video_element in ele["video"]
   ]
        nframes = len(images) if clip_frames else ceil_by_factor(len(images), FRAME_FACTOR)
        if len(images) < nframes:
            images.extend([images[-1]] * (nframes - len(images)))
        if return_video_sample_fps:
            return images, process_info.pop("fps", 2.0)
        return images

def collapse_fps(fps, tol=1e-4):
    if fps is None:
        return None
    if isinstance(fps, (int, float)):
        return float(fps)
    vals = [float(v) for v in fps]
    if not vals:
        return None
    f0 = vals[0]
    return float(f0) if all(math.isclose(v, f0, rel_tol=tol, abs_tol=tol) for v in vals[1:]) else vals


def _video_metadata_support():
    """(processor accepts video_metadata, rate is read from it rather than from fps=)."""
    try:
        from transformers.processing_utils import VideosKwargs
        from transformers.video_utils import VideoMetadata
    except Exception:
        return False, False
    takes = "video_metadata" in getattr(VideosKwargs, "__annotations__", {})
    return takes, takes and hasattr(VideoMetadata, "sampled_fps")

_PROCESSOR_TAKES_VIDEO_METADATA, _VIDEO_RATE_FROM_METADATA = _video_metadata_support()


def _fixed_frame_count(video_processor):
    """Only the stock sampler honours num_frames; GLM4V and others override sample_frames and leave it unused."""
    if not getattr(video_processor, "do_sample_frames", False):
        return None
    num_frames = getattr(video_processor, "num_frames", None)
    if not num_frames:
        return None
    try:
        from transformers.video_processing_utils import BaseVideoProcessor
    except Exception:
        return None
    if getattr(type(video_processor), "sample_frames", None) is not BaseVideoProcessor.sample_frames:
        return None
    return int(num_frames)


def _second_sampling_loses_frames(video_processor, rates):
    """The clips are already sampled; a processor with its own lower rate (Qwen3-VL, GLM-4V) would drop frames."""
    own_rate = getattr(video_processor, "fps", None)
    if not own_rate or not getattr(video_processor, "do_sample_frames", False):
        return False
    if any(float(rate) > max(float(own_rate), FPS) for rate in rates):
        return True
    # transformers 4.x hands `fps=` to the sampler, which cannot take one rate per clip.
    return not _VIDEO_RATE_FROM_METADATA and isinstance(collapse_fps(rates), list)


def _processor_picks(video_processor, videos, rates, asked_rate):
    import inspect
    try:
        from transformers.video_utils import VideoMetadata
        sampler = video_processor.sample_frames
        names = inspect.signature(sampler).parameters
        args = {k: getattr(video_processor, k) for k in names if k != "metadata" and hasattr(video_processor, k)}
        if asked_rate is not None and "fps" in names:
            args["fps"] = asked_rate
        picks = []
        for video, rate in zip(videos, rates):
            n, rate = len(video), float(rate)
            metadata = VideoMetadata(total_num_frames = n, fps = rate, duration = n / rate, frames_indices = list(range(n)))
            picks.append([int(i) for i in sampler(metadata = metadata, **args)])
        return picks
    except Exception:
        return None


def video_processor_kwargs(processor, videos, fps):
    """transformers 5 ignores `fps=` here and reads the rate from `video_metadata`, else it assumes 24 fps."""
    flat = [v for per_example in videos for v in per_example]
    fps = list(fps) if isinstance(fps, (list, tuple)) else ([fps] * len(flat) if fps is not None else [])
    if not _PROCESSOR_TAKES_VIDEO_METADATA or len(fps) != len(flat):
        return videos, {"fps": collapse_fps(fps)}
    video_processor = getattr(processor, "video_processor", None)
    cap = _fixed_frame_count(video_processor)
    # Processors without num_frames_per_video stack the clips, so every clip needs exactly `cap` frames.
    stacks = "num_frames_per_video" not in (getattr(video_processor, "model_input_names", None) or ())
    kwargs = {}
    if not _VIDEO_RATE_FROM_METADATA:
        kwargs["fps"] = collapse_fps(fps)
    as_is = bool(cap) or _second_sampling_loses_frames(video_processor, fps)
    exact, picks = as_is or not getattr(video_processor, "do_sample_frames", False), None
    if not exact and any(getattr(rate, "source", None) for rate in fps):
        # It picks by the average rate but writes times from the same numbers: pick here, then hand over the true times.
        picks = _processor_picks(video_processor, flat, fps, kwargs.get("fps"))
        exact = as_is = picks is not None
    metadata, new_videos, i = [], [], 0
    for per_example in videos:
        kept = []
        for video in per_example:
            n = int(video.shape[0]) if hasattr(video, "shape") else len(video)
            indices = list(range(n))
            if cap and (n > cap or (n < cap and stacks)):
                indices = torch.linspace(0, n - 1, cap).round().long().tolist()
            elif picks is not None:
                indices = picks[i]
            if indices != list(range(n)):
                video = video[indices] if hasattr(video, "shape") else [video[j] for j in indices]
            rate, source = float(fps[i]), getattr(fps[i], "source", None)
            i += 1
            entry = {
                "total_num_frames": n,
                "fps": rate,
                "duration": n / rate if rate > 0 else None,
                "frames_indices": indices,
            }
            if exact and source is not None and len(source[0]) == n:
                picked, total_frames, file_fps = source
                entry.update(total_num_frames = total_frames, fps = file_fps, frames_indices = [picked[j] for j in indices])
            metadata.append(entry)
            kept.append(video)
        new_videos.append(kept)
    kwargs["video_metadata"] = metadata
    if as_is:
        kwargs["do_sample_frames"] = False
    return new_videos, kwargs


def extract_vision_info(conversations: Union[List[Dict], List[List[Dict]]]) -> List[Dict]:
    vision_infos = []
    if len(conversations) == 0:
        return vision_infos
    if isinstance(conversations[0], dict):
        conversations = [conversations]
    for conversation in conversations:
        for message in conversation:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if ele["type"] in ("image", "image_url", "video"):
                        vision_infos.append(ele)
    return vision_infos


def _check_audio_sampling_rate(sampling_rate, target_sampling_rate):
    if (
        sampling_rate is not None
        and target_sampling_rate is not None
        and sampling_rate != target_sampling_rate
    ):
        raise ValueError(
            f"Unsloth: audio sampling_rate = {sampling_rate} does not match the feature "
            f"extractor's {target_sampling_rate}, so the clip would be processed at the wrong speed. "
            f'Resample first, e.g. dataset = dataset.cast_column("audio", Audio(sampling_rate={target_sampling_rate})).'
        )


def _fix_audio_feature_extractor_padding_side(processor):
    # The loader's padding_side="left" reaches the audio feature extractor, whose masks assume right padding.
    for sub in _audio_sub_processors(processor):
        if getattr(sub, "padding_side", None) == "left":
            sub.padding_side = "right"


def _audio_sub_processors(processor):
    # Granite-Speech / Phi-4-multimodal name it `audio_processor`.
    subs = (getattr(processor, k, None) for k in ("feature_extractor", "audio_processor"))
    return [sub for sub in subs if sub is not None]


def _audio_call_kwarg(processor):
    """None if `processor.__call__` takes no audio (Voxtral, Whisper)."""
    import inspect
    try:
        params = inspect.signature(processor.__call__).parameters
    except (AttributeError, TypeError, ValueError):
        return "audio"
    return next((k for k in ("audio", "audios") if k in params), None)


@lru_cache(maxsize=1)
def _audio_decoder_types():
    # Empty if datasets < 4 or the torchcodec dependency is missing (issue 7226).
    try:
        from datasets.features._torchcodec import AudioDecoder
    except (ImportError, AttributeError, RuntimeError):
        return ()
    return (AudioDecoder,)


def _is_audio_mapping(audio):
    # isinstance(dict) alone would send AudioDecoder objects to the raw-waveform path (issue 7226).
    if isinstance(audio, Mapping):
        return True
    if isinstance(audio, _audio_decoder_types()):
        return True
    return (
        callable(getattr(audio, "get", None)) and
        callable(getattr(audio, "keys", None)) and
        callable(getattr(audio, "__contains__", None))
    )


def _audio_get(audio, key, default=None):
    # An unpatched AudioDecoder has __getitem__ but no .get.
    getter = getattr(audio, "get", None)
    if callable(getter):
        return getter(key, default)
    try:
        return audio[key]
    except (KeyError, TypeError, IndexError):
        return default


def _resolve_audio_dict(audio, sampling_rate=None):
    # Audio(decode=False) payloads have no array, so fall back to path or url.
    _check_audio_sampling_rate(_audio_get(audio, "sampling_rate"), sampling_rate)
    value = _audio_get(audio, "array")
    if value is None:
        value = _audio_get(audio, "path") or _audio_get(audio, "url")
    return value


def extract_audio_info(
    conversations: Union[List[Dict], List[List[Dict]]],
    sampling_rate: int = None,
) -> List:
    audio_inputs = []
    if len(conversations) == 0:
        return audio_inputs
    if isinstance(conversations[0], dict):
        conversations = [conversations]
    for conversation in conversations:
        for message in conversation:
            content = message.get("content")
            if isinstance(content, list):
                for ele in content:
                    if not (isinstance(ele, dict) and ele.get("type") == "audio"):
                        continue
                    # Compare with None: truthiness raises on a numpy waveform. Qwen2-Audio uses audio_url.
                    audio = next((
                        v for v in (ele.get(k) for k in ("audio", "url", "path", "audio_url"))
                        if v is not None and not (isinstance(v, str) and not v)
                    ), None)
                    if _is_audio_mapping(audio):
                        audio = _resolve_audio_dict(audio, sampling_rate)
                    if audio is None:
                        raise ValueError(
                            "Unsloth: an audio content part has no `audio`, `url`, `path` or `audio_url` data, "
                            "so the clip cannot be loaded and the example would train as text only."
                        )
                    audio_inputs.append(audio)
    return audio_inputs


def process_vision_info(
    conversations: Union[List[Dict], List[List[Dict]]],
    size_factor: int = IMAGE_FACTOR,
    return_video_kwargs: bool = False,
    keep_image_size: bool = False,
    clip_frames: Optional[int] = None,
    image_processor = None,
) -> Tuple[Union[List[Image.Image], None], Union[List[Union[torch.Tensor, List[Image.Image]]], None]]:
    vision_infos = extract_vision_info(conversations)
   
    image_inputs = []
    video_inputs = []
    video_sample_fps_list = []

    for vision_info in vision_infos:
        if "image" in vision_info or "image_url" in vision_info:
            image_inputs.append(fetch_image(
                vision_info, size_factor=None if keep_image_size else size_factor, image_processor=image_processor,
            ))
        elif "video" in vision_info:
            video_input, video_sample_fps = fetch_video(
                vision_info, image_factor=size_factor, return_video_sample_fps=True, clip_frames=clip_frames,
                image_processor=image_processor,
            )
            video_sample_fps_list.append(video_sample_fps)
            video_inputs.append(video_input)
        else:
            raise ValueError("image, image_url or video should in content.")
    if len(image_inputs) == 0:
        image_inputs = None
    if len(video_inputs) == 0:
        video_inputs = None
    if return_video_kwargs:
        return image_inputs, video_inputs, {'fps': video_sample_fps_list}
    return image_inputs, video_inputs


def _process_videos_only(messages, size_factor, clip_frames=None, image_processor=None):
    parts = [
        part for message in messages if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "video" and part.get("video") is not None
    ]
    if not parts:
        return [], None
    _, videos, video_kwargs = process_vision_info(
        [{"content": parts}], size_factor=size_factor, return_video_kwargs=True, clip_frames=clip_frames,
        image_processor=image_processor,
    )
    return videos, video_kwargs


def _declared_placeholder_tokens(defaults, tokenizer, processor, names):
    # Some processors (Inkling 2, Audio Flamingo 3) keep the placeholder on the processor only.
    tokens = list(defaults)
    for owner in (tokenizer, processor):
        for name in names:
            token = getattr(owner, name, None)
            if isinstance(token, str) and token and token not in tokens:
                tokens.append(token)
    return tokens


def get_padding_tokens_ids(tokenizer):
    global IMAGE_TOKENS, AUDIO_TOKENS

    processor = tokenizer
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    placeholder_tokens = _declared_placeholder_tokens(
        IMAGE_TOKENS + AUDIO_TOKENS, tokenizer, processor, ("image_token", "video_token", "audio_token"),
    )

    padding_token_ids = tokenizer.convert_tokens_to_ids(placeholder_tokens)
    # Tokens missing from this tokenizer map to unk, which must not be masked from the loss.
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if unk_id is not None:
        padding_token_ids = [x for x in padding_token_ids if x != unk_id]
    if hasattr(tokenizer, "pad_token_id"):
        padding_token_ids.append(tokenizer.pad_token_id)

    padding_token_ids = list(x for x in padding_token_ids if x is not None)
    padding_token_ids = list(set(padding_token_ids))
    padding_token_ids = torch.IntTensor(padding_token_ids)
    return padding_token_ids


def _get_dtype(dtype):
    __DTYPE_MAP = {
        "float32": torch.float32,
        torch.float32: torch.float32,
        "float16": torch.float16,
        torch.float16: torch.float16,
        "bfloat16": torch.bfloat16,
        torch.bfloat16: torch.bfloat16,
    }
    if   dtype is None: return None
    elif dtype in __DTYPE_MAP: return __DTYPE_MAP[dtype]
    else:
        print(f"Unsloth: {dtype} is not recognized, so we'll default to None")
        return None

try:
    LANCZOS = Image.Resampling.LANCZOS
except ImportError:
    LANCZOS = None  # no pillow: resize is never reached, every image path needs PIL first
from .dataset_utils import _ChatStops, _response_tokenizer, _tell_chat_stops
from .dataset_utils import train_on_responses_only as _train_on_responses_only
from .sharegpt_turns import _ChatReader, _read_pair


def _resolve_processor_model_name(processor, model = None):
    for obj in (processor, getattr(model, "config", None), model):
        if obj is None:
            continue
        for attr in ("name_or_path", "_name_or_path"):
            name = getattr(obj, attr, None)
            if isinstance(name, str) and len(name) > 0:
                return name
    if processor is not None:
        return processor.__class__.__name__
    return "this model"


def _raise_chat_template_error(error, processor, model = None):
    name = _resolve_processor_model_name(processor, model)
    msg = str(error)
    lowered = msg.lower()
    if "chat template" in lowered or "chat_template" in lowered:
        raise RuntimeError(
            f"Unsloth: The processor for `{name}` has no chat template, so vision "
            "conversations cannot be formatted.\n"
            "Use an instruction-tuned checkpoint (e.g. the `-Instruct` / `-it` "
            "variant of this model), or set a chat template before training via "
            "`processor.chat_template = ...` -- the collator calls "
            "`processor.apply_chat_template`, so setting it on a separate tokenizer "
            "has no effect (you may also pass `chat_template=` to "
            "`apply_chat_template`).\n"
            f"(original error: {msg})"
        ) from error
    raise RuntimeError(error) from error


def _adopt_tokenizer_chat_template(processor) -> bool:
    """MiniMax-M3 VL processors skip chat_template.jinja; use the inner tokenizer's."""
    inner = getattr(processor, "tokenizer", None)
    if getattr(processor, "chat_template", None) is None and \
        inner is not None and inner is not processor and \
        isinstance(getattr(inner, "chat_template", None), str):
        processor.chat_template = inner.chat_template
        return True
    return False
pass


_FIRST_TURN = "messages[0]['content']|trim"
_FIRST_TURN_TEXT = (
    "{%- macro turn_text(content) %}{% if content is string %}{{ content }}{% elif content is iterable %}"
    "{% for part in content %}{% if part['type'] == 'image' %}{{ '<|image|>' }}{% elif part['type'] == 'text' %}"
    "{{ part['text'] }}{% endif %}{% endfor %}{% endif %}{% endmacro %}"
)


def _patch_first_turn_chat_template(processor) -> bool:
    """Llama 3.2 Vision writes a system turn, and the first user turn beside tools, as the Python list of its parts."""
    template = getattr(processor, "chat_template", None)
    if not isinstance(template, str) or _FIRST_TURN not in template or "'<|image|>'" not in template \
        or "messages[0]['content'] is string" in template:
        return False
    processor.chat_template = _FIRST_TURN_TEXT + template.replace(_FIRST_TURN, "turn_text(messages[0]['content'])|trim")
    return True
pass


def _renders_content_list_as_repr(rendered, text) -> bool:
    """Nemotron Omni templates render a content list as its Python repr."""
    return isinstance(rendered, str) and text in rendered and \
        ("'type': 'text'" in rendered or '"type": "text"' in rendered)
pass


_STRING_CONTENT_DEFAULTS = {"image": "<image>", "video": "<video>", "audio": "<audio>"}


def _media_placeholder(processor, kind) -> str:
    """Falls back to the remote module's DEFAULT_<KIND>_TOKEN (Phi-4-reasoning-vision)."""
    import sys
    for obj in (processor, getattr(processor, "tokenizer", None)):
        token = getattr(obj, f"{kind}_token", None) if obj is not None else None
        if isinstance(token, str) and token:
            return token
    module = sys.modules.get(type(processor).__module__)
    token = getattr(module, f"DEFAULT_{kind.upper()}_TOKEN", None)
    if isinstance(token, str) and token:
        return token
    return _STRING_CONTENT_DEFAULTS[kind]
pass


def _flatten_message_content(messages, placeholders):
    flat = []
    for message in messages:
        content = message.get("content") if isinstance(message, Mapping) else None
        if not isinstance(content, (list, tuple)):
            flat.append(message)
            continue
        pieces = []
        for part in content:
            if isinstance(part, str):
                pieces.append(part)
                continue
            if not isinstance(part, Mapping):
                continue
            kind = part.get("type")
            if kind in placeholders:
                pieces.append(placeholders[kind])
            elif kind == "text" or (kind is None and "text" in part):
                text = part.get("text")
                if text is not None:
                    pieces.append(str(text))
            elif kind in ("image_url", "input_image"):
                pieces.append(placeholders["image"])
            elif kind in ("input_audio", "audio_url"):
                pieces.append(placeholders["audio"])
            elif kind == "video_url":
                pieces.append(placeholders["video"])
        flat.append({**message, "content": "\n".join(pieces)})
    return flat
pass


# Without keep_list, Unsloth turns text-only chats into strings for string-only templates (unsloth#26857), not media chats.
_LIST_PROBE_TEXT = {"type": "text", "text": "Hello!", "keep_list": True}


def _template_drops_audio(processor) -> bool:
    """Granite Speech templates drop audio parts or print their repr; the audio token must be in a string turn."""
    token = getattr(processor, "audio_token", None)
    if not isinstance(token, str) or not token or not _audio_sub_processors(processor):
        return False
    try:
        with_audio = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "Hello!"}]}], tokenize = False,
        )
        text_only = processor.apply_chat_template(
            [{"role": "user", "content": [_LIST_PROBE_TEXT]}], tokenize = False,
        )
        as_string = processor.apply_chat_template(
            [{"role": "user", "content": f"{token}\nHello!"}], tokenize = False,
        )
    except Exception:
        return False
    if not isinstance(with_audio, str) or token not in str(as_string):
        return False
    return with_audio == text_only or _renders_content_list_as_repr(with_audio, "Hello!")
pass


def _template_needs_string_content(processor) -> bool:
    try:
        processor.apply_chat_template([{"role": "user", "content": [_LIST_PROBE_TEXT]}], tokenize = False)
        return _template_drops_audio(processor)
    except TypeError:
        pass
    except Exception:
        return False
    try:
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": "Hello!"}], tokenize = False,
        )
    except Exception:
        return False
    return isinstance(rendered, str) and "Hello!" in rendered
pass


class _StringContentChatTemplate:
    """Module-level (not a closure) so patched processors stay picklable for spawn DataLoader workers."""
    __slots__ = ("original", "placeholders")
    _unsloth_string_content = True

    def __init__(self, original, placeholders):
        self.original = original
        self.placeholders = placeholders

    def __getstate__(self):
        return (self.original, self.placeholders)

    def __setstate__(self, state):
        self.original, self.placeholders = state

    def __call__(self, conversation, *args, **kwargs):
        if isinstance(conversation, (list, tuple)) and len(conversation) and \
            isinstance(conversation[0], (list, tuple)):
            conversation = [_flatten_message_content(c, self.placeholders) for c in conversation]
        elif isinstance(conversation, (list, tuple)):
            conversation = _flatten_message_content(conversation, self.placeholders)
        return self.original(conversation, *args, **kwargs)
pass


def _patch_string_content_chat_template(processor) -> bool:
    """Phi-4-reasoning-vision / LLaVA templates concatenate string content: flatten content lists."""
    original = getattr(processor, "apply_chat_template", None)
    if original is None or getattr(original, "_unsloth_string_content", False):
        return False
    if not _template_needs_string_content(processor):
        return False
    placeholders = {kind: _media_placeholder(processor, kind) for kind in _STRING_CONTENT_DEFAULTS}
    processor.apply_chat_template = _StringContentChatTemplate(original, placeholders)
    return True
pass


def _processor_takes_images(processor) -> bool:
    """Step-3.7 names its image component `image_preprocessor`."""
    import inspect
    try:
        params = inspect.signature(type(processor).__call__).parameters
    except (TypeError, ValueError):
        return False
    return "images" in params
pass


def _flatten_images(images):
    flat = []
    for item in images if isinstance(images, (list, tuple)) else [images]:
        if isinstance(item, (list, tuple)):
            flat.extend(_flatten_images(item))
        elif item is not None:
            flat.append(item)
    return flat
pass


def _restore_image_padding(processor):
    """A shipped `"do_pad": null` means no padding since transformers 5.18."""
    image_processor = getattr(processor, "image_processor", None)
    if getattr(type(image_processor), "do_pad", None) is True and getattr(image_processor, "do_pad", True) is None:
        image_processor.do_pad = True


def patch_medias_processor(processor):
    """Let Kimi K2.5 / K2.7 `medias=` processors take `images=`; also restores unset image padding."""
    _restore_image_padding(processor)
    import inspect
    from transformers.feature_extraction_utils import BatchFeature
    cls = type(processor)
    if getattr(cls, "_unsloth_medias_patched", False):
        return True
    try:
        params = inspect.signature(cls.__call__).parameters
    except (TypeError, ValueError):
        return False
    if "medias" not in params or "images" in params:
        return False
    if not hasattr(processor, "tokenizer") or \
        not hasattr(getattr(processor, "media_processor", None) or getattr(processor, "image_processor", None), "preprocess"):
        return False
    original_call = cls.__call__

    def __call__(self, messages = None, medias = None, text = None, return_tensors = "pt", images = None, videos = None, **kwargs):
        if messages is not None or medias is not None or text is None:
            if images is not None or videos is not None:
                raise ValueError("Unsloth: pass images through `medias=` when calling with `messages=` or `medias=`.")
            return original_call(self, messages = messages, medias = medias, text = text, return_tensors = return_tensors, **kwargs)
        if videos is not None:
            raise NotImplementedError(
                f"Unsloth: {cls.__name__} videos must go through `medias=` (video chunks); "
                "the `videos=` call is not supported."
            )
        texts = [text] if isinstance(text, str) else list(text)
        images = _flatten_images(images) if images is not None else []
        pad = getattr(self, "image_token", None) or "<|media_pad|>"
        n_pad = sum(t.count(pad) for t in texts)
        if n_pad != len(images):
            raise ValueError(
                f"Unsloth: {cls.__name__} got {len(images)} images for {n_pad} `{pad}` placeholders in the text."
            )
        tok_keys = ("padding", "truncation", "max_length", "add_special_tokens", "pad_to_multiple_of",
                    "padding_side", "return_attention_mask")
        tok_kwargs = {k: kwargs[k] for k in tok_keys if k in kwargs and kwargs[k] is not None}
        if len(texts) > 1:
            tok_kwargs.setdefault("padding", True)
        data = dict(self.tokenizer(texts if not isinstance(text, str) else text,
                                   return_tensors = return_tensors, **tok_kwargs))
        ids = data["input_ids"]
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        pad_id = self.tokenizer.convert_tokens_to_ids(pad)
        kept = sum(row.count(pad_id) for row in (ids if ids and isinstance(ids[0], list) else [ids]))
        if kept != n_pad:
            raise ValueError(
                f"Unsloth: truncation to max_length = {tok_kwargs.get('max_length')} removed {n_pad - kept} of "
                f"{n_pad} `{pad}` image placeholders. Increase max_seq_length or shorten the conversation."
            )
        if images:
            media_processor = getattr(self, "media_processor", None) or self.image_processor
            medias = [{"type": "image", "image": image} for image in images]
            data.update(media_processor.preprocess(medias, return_tensors = return_tensors).data)
        return BatchFeature(data = data, tensor_type = return_tensors)
    pass
    __call__.__wrapped__ = original_call
    cls.__call__ = __call__
    cls._unsloth_medias_patched = True
    return True
pass


def _media_feature_token_ids(model):
    """Token ids a model forward matches one-to-one with media features."""
    config = getattr(model, "config", None)
    ids = set()
    subs = (getattr(config, k, None) for k in ("text_config", "vision_config", "audio_config", "thinker_config"))
    for cfg in (config, *subs):
        for key in ("image_token_id", "image_token_index", "video_token_id", "video_token_index",
                    "audio_token_id", "audio_token_index", "media_placeholder_token_id",
                    "img_context_token_id"):
            value = getattr(cfg, key, None)
            if isinstance(value, int) and value >= 0:
                ids.add(value)
    # InternVL remote code sets it on the model at runtime; the forward reads that attribute.
    value = getattr(model, "img_context_token_id", None)
    if isinstance(value, int) and value >= 0:
        ids.add(value)
    return sorted(ids)
pass


def _tensorize_ragged_batch(batch):
    for key in list(batch.keys()):
        value = batch[key]
        if torch.is_tensor(value) or not isinstance(value, (list, tuple)) or len(value) == 0:
            continue
        items = [torch.as_tensor(v) if isinstance(v, np.ndarray) else v for v in value]
        if all(torch.is_tensor(v) for v in items):
            batch[key] = torch.stack(items) if len({tuple(v.shape) for v in items}) == 1 else list(items)
            continue
        try:
            batch[key] = torch.tensor(items)
        except (ValueError, TypeError, RuntimeError):
            batch[key] = items
    return batch
pass


def _probe_assistant_single_content(processor, model = None, modality = "image"):
    """Any list-form failure (TypeError, repr, Apertus 1.5 Jinja TemplateError) tries a string."""
    user = {"role": "user", "content": [{"type": modality}, {"type": "text", "text": "Hello!"}]}
    try:
        rendered = processor.apply_chat_template([
            user,
            {"role": "assistant", "content": [{"type": "text", "text": "How can I help you?"}]},
        ])
        if _renders_content_list_as_repr(rendered, "How can I help you?"):
            raise TypeError("assistant content rendered as a list repr")
        return False
    except Exception as list_error:
        try:
            processor.apply_chat_template([
                user, {"role": "assistant", "content": "How can I help you?"},
            ])
        except Exception as e:
            _raise_chat_template_error(
                e if isinstance(list_error, TypeError) else list_error, processor, model
            )
        print(
            f"Unsloth: {processor.__class__.__name__} only accepts 1 "\
            "text field for assistant roles!\n"\
            "We will auto fix the data collator to support it!"
        )
        return True
pass


# Audio towers that add a fixed 1500 positions, so features must stay padded to the processor's 30 s.
_FULL_LENGTH_AUDIO_MODEL_TYPES = frozenset({"audioflamingo3", "musicflamingo"})


def _text_only_padding(kwargs):
    """Move top-level padding into text_kwargs, so the audio feature extractor keeps its own."""
    text_kwargs = {"padding": kwargs.pop("padding")}
    if kwargs.get("pad_to_multiple_of") is not None:
        text_kwargs["pad_to_multiple_of"] = kwargs.pop("pad_to_multiple_of")
    kwargs["text_kwargs"] = text_kwargs
    return kwargs


def _generation_prompt_fuses_answer(processor, chat_template_kwargs = None) -> bool:
    """PaddleOCR-VL: the prompt's trailing space fuses with the answer's first token (unslothai/notebooks#149)."""
    tokenizer = getattr(processor, "tokenizer", processor)
    user = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    kwargs = dict(chat_template_kwargs or {}, tokenize = False)
    try:
        with_prompt = processor.apply_chat_template(user, add_generation_prompt = True, **kwargs)
        without = processor.apply_chat_template(user, add_generation_prompt = False, **kwargs)
        if not isinstance(with_prompt, str) or not isinstance(without, str) \
            or not with_prompt.startswith(without):
            return False
        prompt = with_prompt[len(without):]
        if not prompt[-1:].isspace():
            return False
        prompt_ids = tokenizer(prompt, add_special_tokens = False)["input_ids"]
        fused_ids = tokenizer(prompt + "Answer", add_special_tokens = False)["input_ids"]
        return fused_ids[:len(prompt_ids)] != prompt_ids
    except Exception:
        return False
pass


class _ImageSide:
    __slots__ = ("dimension",)

    def __init__(self, dimension):
        self.dimension = dimension

    def __getstate__(self):
        return (self.dimension,)  # never falsy: pickle skips __setstate__ for a false state (dimension 0)

    def __setstate__(self, state):
        self.dimension = state[0]

    def __call__(self, image):
        if self.dimension == "max":
            return max(image.size[0], image.size[1])
        if self.dimension == "min":
            return min(image.size[0], image.size[1])
        return image.size[self.dimension]
pass


def _array_to_pil(image):
    if torch is not None and torch.is_tensor(image):
        image = image.detach().cpu().numpy()
    if image.dtype == np.uint8 and image.ndim in (2, 3):
        # Channel order follows transformers' infer_channel_dimension_format, which rejects 4 channels (RGBA).
        if image.ndim == 3 and (image.shape[0] in (1, 3) or (image.shape[0] == 4 and image.shape[-1] not in (1, 3, 4))):
            # Merging planes skips the slow strided CHW -> HWC copy.
            planes = [Image.fromarray(np.ascontiguousarray(plane)) for plane in image]
            return planes[0] if len(planes) == 1 else Image.merge("RGB" if len(planes) == 3 else "RGBA", planes)
        if image.ndim == 3 and image.shape[-1] == 1:
            image = image[..., 0]
        if image.ndim == 2 or image.shape[-1] in (3, 4):
            return Image.fromarray(np.ascontiguousarray(image))
    from transformers.image_transforms import to_pil_image
    if image.ndim == 2:
        image = image[..., None]
    return to_pil_image(image)
pass


def _renders_segment_ids(processor):
    """Qwen4VLProcessor: only its tokenize = True ids keep special-token strings in content as plain bytes."""
    import inspect

    tokenizer = getattr(processor, "tokenizer", None)
    if not callable(getattr(tokenizer, "tokenize_segment", None)):
        return False
    try:
        return "input_ids" in inspect.signature(type(processor).__call__).parameters
    except (TypeError, ValueError):
        return False


def _tell_image_column(message):
    logger.warning(f"Unsloth: {message}")


def _collator_settings(collator):
    return {
        name: getattr(collator, name) for name in copyreg._slotnames(type(collator))
        if name != "train_on_responses_only" and name[0] != "_" and hasattr(collator, name)
    }


def _same_setting(value, seen):
    # Pickling breaks number identity: compare ints and floats by value.
    return value is seen or (type(value) is type(seen) and type(value) in (int, float) and value == seen)


def _own_collator(collator):
    """Not copy.copy: a subclass may drop attributes in __copy__ or __getstate__."""
    own = object.__new__(type(collator))
    for name in copyreg._slotnames(type(collator)):
        if hasattr(collator, name):
            setattr(own, name, getattr(collator, name))
    if hasattr(collator, "__dict__"):
        own.__dict__ = collator.__dict__
    if hasattr(type(own), "_followed") and getattr(own, "_followed", None) is None:
        own._followed = (collator, _collator_settings(collator))
    return own


class UnslothVisionDataCollator:
    # All Unsloth Zoo code licensed under LGPLv3
    __slots__ = (
        "padding_token_ids", "_feature_token_ids", "_picture_rows", "dtype", "ignore_index",
        "processor", "formatting_func", "image_size",
        "max_seq_length", "truncation", "train_on_responses_only",
        "num_proc", "assistant_single_content", "patch_size",
        "resize_dimension", "snap_to_patch_size",
        "completion_only_loss", "pad_to_multiple_of", "size_func",
        "_seen_supervised", "_warned_unsupervised", "audio_call_kwarg",
        "chat_template_kwargs", "split_generation_prompt", "_full_length_audio", "_processor_sizes_images", "_chat_stops",
        "_followed", "_chat_reader",
    )

    def __init__(
        self,
        model,
        processor,
        max_seq_length  = None,
        formatting_func = None,
        resize = "min",
                        # "min" uses the model's image_size, "max" disables resizing; an int or a pair sets the size.
        ignore_index = -100,
        train_on_responses_only = False,
        instruction_part = None,
        response_part    = None,
        force_match      = True,
        num_proc         = None,
        completion_only_loss = True,
        pad_to_multiple_of = None,
        resize_dimension = 0, # 0 = width, 1 = height, "max" / "min" = the larger / smaller side
        snap_to_patch_size = False,
        last_response_only = False,
        chat_template_kwargs = None,
        mask_out_tokens = None, # e.g. ["</think>"]: see train_on_responses_only
    ):
        has_images = getattr(processor, "image_processor", None) is not None or _processor_takes_images(processor)
        audio_call_kwarg = _audio_call_kwarg(processor)
        if not has_images:
            if not _audio_sub_processors(processor):
                raise TypeError(
                    f"Unsloth: UnslothVisionDataCollator requires an image or audio processor, but got "
                    f"{type(processor).__name__}, which is text only. Pass the processor returned by "
                    "FastVisionModel.from_pretrained, not AutoTokenizer. If you loaded a local folder, it is "
                    "missing preprocessor_config.json: copy it from the original model repo."
                )
            if audio_call_kwarg is None:
                raise TypeError(
                    f"Unsloth: UnslothVisionDataCollator does not support {type(processor).__name__}: "
                    "its __call__ takes no `audio=` argument (e.g. Voxtral needs audio to go through "
                    "processor.apply_chat_template(..., tokenize=True, return_dict=True))."
                )
        self.audio_call_kwarg = audio_call_kwarg or "audio"
        self._seen_supervised = False
        self._warned_unsupervised = False
        patch_medias_processor(processor)

        self.padding_token_ids = get_padding_tokens_ids(processor)
        self._feature_token_ids = _media_feature_token_ids(model)
        self.dtype = _get_dtype(
            dtype_from_config(model.config)
            if HAS_TORCH_DTYPE else
            model.get_input_embeddings().weight.dtype
        )
        self.ignore_index = ignore_index
        self.processor = processor
        self._full_length_audio = (
            getattr(getattr(model, "config", None), "model_type", None) in _FULL_LENGTH_AUDIO_MODEL_TYPES
        )
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        _fix_audio_feature_extractor_padding_side(processor)
        self.formatting_func = formatting_func
        self.completion_only_loss = completion_only_loss
        self.pad_to_multiple_of = pad_to_multiple_of
        self.snap_to_patch_size = snap_to_patch_size
        try:
            self.patch_size = model.config.vision_config.patch_size
        except Exception:
            if hasattr(model.config, 'vision_config') and hasattr(model.config.vision_config, 'model_type'):
                lower_name = model.config.vision_config.model_type.lower()
                if 'gemma3n' in lower_name or 'pixtral' in lower_name:
                    self.patch_size = 16 # gemma3n has no patch size but expects images of 256, 512 or 768
                else:
                    self.patch_size = IMAGE_FACTOR // 2
            else:
                self.patch_size = IMAGE_FACTOR // 2

        # Configs like InternVL3 store patch_size as (height, width).
        if isinstance(self.patch_size, (tuple, list)):
            if len(self.patch_size) == 0:
                self.patch_size = IMAGE_FACTOR // 2
            elif all(p == self.patch_size[0] for p in self.patch_size):
                self.patch_size = int(self.patch_size[0])
            else:
                logger.warning(
                    f"Unsloth: non-square vision patch_size {tuple(self.patch_size)} "
                    f"detected; using the least common multiple as the size factor."
                )
                self.patch_size = math.lcm(*(int(p) for p in self.patch_size))
        elif self.patch_size is None:
            self.patch_size = IMAGE_FACTOR // 2
        else:
            self.patch_size = int(self.patch_size)

        self._processor_sizes_images = resize == "min" and not snap_to_patch_size \
            and getattr(model.config, "model_type", None) in _FIXED_BUDGET_MODEL_TYPES \
            and _processor_image_size(getattr(processor, "image_processor", None), 1024, 768) is not None
        if self._processor_sizes_images:
            self.image_size = None
        elif resize == "min":
            try:
                image_size = model.config.vision_config.image_size
                # InternVL3 stores [height, width]; a tuple makes _resize_images_inplace do a fixed-size resize.
                if isinstance(image_size, (tuple, list)):
                    image_size = tuple(int(x) for x in image_size) if len(image_size) else None
                self.image_size = image_size
            except Exception:
                print("Unsloth: Model does not have a default image size - using 512")
                self.image_size = 512

        elif resize == "max":
            self.image_size = None
        elif isinstance(resize, (tuple, list)):
            assert(len(resize) == 2)
            assert(isinstance(resize[0], int) and isinstance(resize[1], int))
            self.image_size = tuple(resize)
        elif type(resize) is int:
            self.image_size = resize
        else:
            raise TypeError(
                "Unsloth: resize accepts 'min', 'max', a tuple of 2 numbers or 1 number\n"\
                "For example (224, 224) or just 224. The default is 'min' which auto resizes images!"
            )
        if resize_dimension not in [0, 1, 'max', 'min']:
            raise TypeError(
                "Unsloth: resize_dimension accepts 0, 1, 'max' or 'min'\n"\
                "For example 0 resizes the first dimension, 1 the second, 'max' resizes based on the max of height width, 'min' the min size"
            )
        else:
            # Picklable, unlike a lambda: spawn DataLoader workers pickle the collator.
            self.size_func = _ImageSide(resize_dimension)
        self.resize_dimension = resize_dimension

        if max_seq_length is None:
            if hasattr(model, "max_seq_length"): max_seq_length = model.max_seq_length
        self.max_seq_length = max(max_seq_length, 0) if type(max_seq_length) is int else None
        self.truncation = self.max_seq_length is not None

        if train_on_responses_only:
            assert(isinstance(instruction_part, str) and isinstance(response_part, str))
            self.train_on_responses_only = _train_on_responses_only(
                None,
                instruction_part   = instruction_part,
                response_part      = response_part,
                force_match        = force_match,
                tokenizer          = processor,
                return_function    = True,
                num_proc           = num_proc,
                last_response_only = last_response_only,
                mask_out_tokens    = mask_out_tokens,
            )
        else:
            self.train_on_responses_only = None

        _adopt_tokenizer_chat_template(processor)
        _patch_first_turn_chat_template(processor)
        _patch_string_content_chat_template(processor)

        self.assistant_single_content = _probe_assistant_single_content(
            processor, model, "image" if has_images else "audio",
        )
        self.split_generation_prompt = _generation_prompt_fuses_answer(processor, self.chat_template_kwargs)
        self._chat_stops = _ChatStops(
            _response_tokenizer(processor)[0], lambda messages: self._apply_chat_template(messages, tokenize = False), model,
        )
        _tell_chat_stops(self._chat_stops)
        return

    def _get_padding_token_ids_on_device(self, device):
        if self.padding_token_ids.device != device:
            self.padding_token_ids = self.padding_token_ids.to(device)
        return self.padding_token_ids

    def _apply_chat_template(self, messages, example = None, **kwargs):
        # Per-row chat_template_kwargs override the collator's, as in dataset_utils.
        row_kwargs = example.get("chat_template_kwargs") if isinstance(example, dict) else None
        # A row's `tools` may be schemas or their JSON string.
        tools = example.get("tools") if isinstance(example, dict) else None
        if isinstance(tools, str):
            import json
            tools = json.loads(tools) if tools.strip() else None
        tool_kwargs = {"tools": tools} if tools else {}  # never tools = []: some templates render an empty tool block
        merged = {**(getattr(self, "chat_template_kwargs", None) or {}), **tool_kwargs, **(row_kwargs or {}), **kwargs}
        text = self.processor.apply_chat_template(messages, **merged)
        # getattr: subclasses may skip __init__.
        stops = getattr(self, "_chat_stops", None)
        if stops is not None and isinstance(text, str):
            # The collator's own template is the one the stops were found with.
            end = stops.end(messages, {**merged, "chat_template": (row_kwargs or {}).get("chat_template")})
            if end is not None: text += end[0]
        return text

    def _follow(self):
        """A trainer's own copy takes over what is changed later on the collator it was made from."""
        collator, seen = self._followed
        settings = _collator_settings(collator)
        for name, value in settings.items():
            if name not in seen or not _same_setting(value, seen[name]):
                setattr(self, name, value)
        self._followed = (collator, settings)

    def __call__(self, examples):
        if getattr(self, "_followed", None) is not None:
            self._follow()
        batch = self._collate(examples)
        response_masker = getattr(self, "train_on_responses_only", None)
        if response_masker:
            labels = batch["labels"]
            response_labels = response_masker(batch)["labels"].to(labels)
            # The masker writes -100, but this collator's ignore_index may differ.
            masked = response_labels.eq(-100) | labels.eq(self.ignore_index)
            labels.copy_(response_labels.masked_fill(masked, self.ignore_index))
            self._check_supervised(labels, batch.get("attention_mask"))
        return batch

    def _collate(self, examples):
        if self.formatting_func is not None:
            examples = [self.formatting_func(example) for example in examples]
        examples = [self._read_chat(example) for example in examples]
        return collate_image_column_rows(self._collate_rows, examples, self._known_picture_rows, _tell_image_column)

    def _read_chat(self, example):
        if not isinstance(example, Mapping): return example
        options = getattr(self, "chat_template_kwargs", None) or {}
        template = options.get("chat_template") or getattr(self.processor, "chat_template", None) or ""
        if isinstance(template, Mapping): template = "\n".join(map(str, template.values()))
        read = getattr(self, "_chat_reader", None)
        # A trainer's copy renders with its own settings, and a template can be set later.
        if read is None or read.template != template or read.render.__self__ is not self:
            self._chat_reader = read = _ChatReader(self._render_turns, template)
        names = ("prompt", "completion") if "prompt" in example and "completion" in example else \
            [name for name in ("messages", "conversations") if name in example][:1]
        old = [example[name] for name in names]
        new = _read_pair(lambda turns: read(turns, row = example), *old) if len(old) == 2 else \
            [read(turns, row = example) if isinstance(turns, list) else turns for turns in old]
        return example if all(a is b for a, b in zip(old, new)) else {**example, **dict(zip(names, new))}

    def _render_turns(self, turns, row):
        turns = self._clean_none_keys([dict(turn) for turn in turns])
        if getattr(self, "assistant_single_content", False): turns = self._collapse_assistant_content(turns)
        return self._render_row(turns, example = row, tokenize = False)

    def _collate_rows(self, examples):
        if "prompt" in examples[0] and "completion" in examples[0]:
            return self._collate_prompt_completion(examples)

        # Masker may be attached later by train_on_responses_only(trainer).
        if getattr(self, "split_generation_prompt", False) and getattr(self, "train_on_responses_only", None):
            split = self._split_at_generation_prompt(examples)
            if split is not None:
                return self._collate_prompt_completion(split, keep_earlier_answers = True)

        texts  = []
        images = []
        videos = []
        audios = []
        video_kwargs = {'fps': []}
        segment_ids = [] if _renders_segment_ids(self.processor) else None
        for example in examples:
            messages = self._select_messages_or_raw(example)
            if messages is not example: example = self._read_image_column(example, messages)
            messages = self._place_column_images(example, messages)

            if len(messages) != 0:
                messages = self._validate_and_normalize_first_message(messages)

                if self.assistant_single_content:
                    messages = self._collapse_assistant_content(messages)
                messages = self._clean_none_keys(messages)

            message = self._render_row(
                messages,
                example = example,
                tokenize = False,
                add_generation_prompt = False,
            )
            texts.append(message)
            if segment_ids is not None:
                segment_ids.append(self._segment_ids(messages, example))
            image, video, video_kwarg = self._extract_images_videos_for_example(example, messages)
            image = self._resize_images_inplace(image)
            # One slot per row, even if empty: Gemma 3/4, Idefics3, LFM2-VL require len(images) == len(text).
            images.append(image)

            if len(video) > 0:
                videos.append(video)
                if video_kwarg is None:
                    video_kwarg = {"fps": []}
                video_kwargs['fps'].extend(video_kwarg['fps'])

            audio = self._extract_audio_for_example(example, messages)
            audios.extend(audio)

        # With audio, _merge_kwargs would pass max_length/truncation to audio_kwargs and truncate the waveform.
        proc_kwargs = dict(
            text=texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=False,
        )
        if segment_ids is not None:
            proc_kwargs["input_ids"] = segment_ids
            del proc_kwargs["text"]
        if not audios:
            proc_kwargs["truncation"] = self.truncation
            proc_kwargs["max_length"] = self.max_seq_length
        has_images = any(len(x) > 0 for x in images)
        if has_images:
            proc_kwargs["images"] = images
        if videos:
            videos, extra = video_processor_kwargs(self.processor, videos, video_kwargs["fps"])
            proc_kwargs["videos"] = videos
            proc_kwargs.update(extra)
        if self.pad_to_multiple_of is not None:
            proc_kwargs["pad_to_multiple_of"] = self.pad_to_multiple_of
        if audios:
            proc_kwargs[getattr(self, "audio_call_kwarg", "audio")] = audios
            if self._full_length_audio:
                _text_only_padding(proc_kwargs)
        batch = self._call_processor(proc_kwargs, has_images)

        if audios and self.truncation and self.max_seq_length:
            seq_len = batch["input_ids"].shape[1]
            if seq_len > self.max_seq_length:
                batch = self._truncate_sequence_tensors(batch, seq_len)

        # token_type_ids cannot be removed: Gemma 3 needs it for bidirectional attention.
        if 'pixel_values' in batch:
            batch = self._cast_pixel_values_dtype_inplace(batch)
        if 'pixel_values_videos' in batch:
            batch = self._cast_pixel_values_dtype_inplace(batch, 'pixel_values_videos')

        labels = batch["input_ids"].clone()
        padding_ids = self._get_padding_token_ids_on_device(labels.device)
        labels[torch.isin(labels, padding_ids)] = self.ignore_index
        # LLaVA IMAGE_TOKEN_INDEX (-200) sentinel is never a target.
        labels[labels < 0] = self.ignore_index
        self._mask_targets_after_padding(labels, batch.get("attention_mask"))
        batch["labels"] = labels
        return batch

    def _mask_targets_after_padding(self, labels, attention_mask):
        """Mask targets predicted from a pad position, since unpadded rows lose them at the loss shift."""
        if not torch.is_tensor(attention_mask) or attention_mask.dim() != 2 or attention_mask.shape != labels.shape:
            return
        labels[:, 1:].masked_fill_(attention_mask[:, :-1].to(labels.device) == 0, self.ignore_index)

    def _check_supervised(self, labels, attention_mask = None):
        """All labels masked means zero loss: raise on an untruncated first batch, else warn once."""
        if not torch.is_tensor(labels) or labels.dim() != 2 or labels.shape[0] == 0:
            return
        # train_on_responses_only masks with -100 whatever ignore_index is.
        trained = (labels != self.ignore_index) & (labels != -100)
        empty = int((trained.sum(dim = 1) == 0).sum())
        if empty < labels.shape[0]:
            self._seen_supervised = True
        if empty == 0:
            return
        msg = (
            f"Unsloth: {empty} of {labels.shape[0]} examples in this batch have no trainable "
            "token after train_on_responses_only: the response marker was not found in the "
            "rendered chat, or the answer was truncated away. Check instruction_part / "
            "response_part against processor.apply_chat_template, or raise max_seq_length."
        )
        # getattr: subclasses may skip __init__ (slots stay unset until assigned).
        max_len = getattr(self, "max_seq_length", None)
        truncated = bool(max_len) and torch.is_tensor(attention_mask) and attention_mask.dim() == 2 \
            and bool((attention_mask.sum(dim = 1) >= max_len).any())
        # Per-worker flag: raise only when untruncated, i.e. the marker is missing for every worker.
        if empty == labels.shape[0] and not truncated and not getattr(self, "_seen_supervised", False):
            raise ValueError(msg)
        if not getattr(self, "_warned_unsupervised", False):
            self._warned_unsupervised = True
            logger.warning(msg)

    def _split_at_generation_prompt(self, examples):
        split = []
        for example in examples:
            messages = self._select_messages_or_raw(example)
            if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
                return None
            row = dict(example) if isinstance(example, dict) else {}
            end = len(messages) - (messages[-1].get("role") == "assistant")
            row["prompt"], row["completion"] = messages[:end], messages[end:]
            split.append(row)
        # The split keeps the start of a long chat: truncation_side = "left" asks for its end.
        cuts_start = self.max_seq_length is not None and \
            getattr(getattr(self.processor, "tokenizer", self.processor), "truncation_side", "right") == "left"
        if cuts_start and not all(self._has_one_answer(row) for row in split): return None
        return split if any(row["completion"] for row in split) else None

    @staticmethod
    def _has_one_answer(row):
        return bool(row["completion"]) and not any(m.get("role") == "assistant" for m in row["prompt"])

    def _select_messages_or_raw(self, example):
        if "messages" in example:
            return example["messages"]
        elif "conversations" in example:
            return example["conversations"]
        else:
            return example

    def _image_markers(self):
        """Not all of IMAGE_TOKENS: "<img>" is plain text to Gemma."""
        tokenizer = getattr(self.processor, "tokenizer", None)
        markers = {_media_placeholder(self.processor, "image")}
        markers.update(getattr(owner, "boi_token", None) for owner in (self.processor, tokenizer))
        ids = getattr(self, "_feature_token_ids", None)
        if ids and hasattr(tokenizer, "convert_ids_to_tokens"):
            markers.update(token for token in tokenizer.convert_ids_to_tokens(ids) if token in IMAGE_TOKENS)
        markers.add("<|image_1|>")  # Phi's numbered images
        return [marker for marker in markers if isinstance(marker, str) and marker]

    def _place_column_images(self, example, messages):
        images = example.get("images") if isinstance(example, Mapping) else None
        if images is None or messages is example: return messages
        images, markers = as_image_column(images), self._image_markers()
        if getattr(images, "ndim", 0) in (2, 3) and image_places(messages, markers) not in (None, len(images)):
            raise ValueError(
                f"Unsloth: the `images` column of this row is one array of shape {tuple(images.shape)}, not a list of "
                "pictures. Put it into a list: `images = [array]`."
            )
        count = column_image_count(images)
        placed = place_column_images(messages, count, markers) if count else messages
        if placed is not messages:
            worker = torch.utils.data.get_worker_info()
            if worker is None or worker.id == 0: tell_column_images_placed()
        return placed

    def _read_image_column(self, example, messages):
        images = single_image_column(example, messages, self._image_markers)
        if images is None or not self._trains_on_a_picture(example, messages): return example
        images = self._known_picture_rows().read(images, self._load_column_images, _tell_image_column)
        return example if images is None else {**example, "images": images}

    def _known_picture_rows(self):
        known = getattr(self, "_picture_rows", None)
        if known is None: self._picture_rows = known = PictureRows()
        return known

    def _trains_on_a_picture(self, example, messages):
        """Tried once per kind of row: Llama 3.2's template stops at a picture with a system turn, for example."""
        row, key = short_row(example, messages, self._image_markers(), Image.new("RGB", (64, 64)))
        def trial():
            ids = getattr(self, "_feature_token_ids", None)
            tokenizer = getattr(self.processor, "tokenizer", None)
            if ids and hasattr(tokenizer, "convert_tokens_to_ids"):
                token = tokenizer.convert_tokens_to_ids(_media_placeholder(self.processor, "image"))
                if token != getattr(tokenizer, "unk_token_id", None): ids = [*ids, token]
            batch = self._collate_rows([row])["input_ids"]
            if ids and not any(token < 0 or token in ids for token in batch.flatten().tolist()):
                raise ValueError("its processor leaves no token for the image in the text")

        return self._known_picture_rows().takes(key, trial, _tell_image_column)

    def _read_prompt_completion_images(self, example, messages):
        images = example.get("images") if isinstance(example, Mapping) else None
        if images is None: return example
        images = as_image_column(images)
        count = column_image_count(images)
        if not count or place_column_images(messages, count, self._image_markers()) is messages: return example
        try:
            images = self._load_column_images(images)
        except Exception as e:
            logger.warning(f"Unsloth: could not read the images of a row, so it trains on its text only: {e}")
            images = None
        return {**example, "images": images}

    def _takes_one_image(self, text):
        if not any(marker in text for marker in self._image_markers()): return False
        try:
            self._call_processor(dict(text = [text], images = [[Image.new("RGB", (64, 64))]], return_tensors = "pt"), True)
            return True
        except Exception:
            return False

    @staticmethod
    def _only_calls(turn):
        """A tool call can be a whole turn, with content [] or None."""
        content = turn.get("content") if isinstance(turn, Mapping) else ""
        return (content is None or isinstance(content, list) and not content) and bool(turn.get("tool_calls"))

    @staticmethod
    def _calls_without_text(turn):
        """Like `_only_calls` but also for blank text; `_render_row` empties what `_only_calls` matches, so keep it narrow."""
        content = turn.get("content") or []
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        return bool(turn.get("tool_calls")) and all(
            isinstance(part, Mapping) and part.get("type") == "text" and not (part.get("text") or "").strip() for part in parts
        )

    def _render_row(self, messages, **kwargs):
        try:
            return self._render_turns_or_parts(messages, **kwargs)
        except Exception:
            # Not every template reads None, and Mistral's reads content[0], which [] does not have.
            calls = [turn for turn in messages if self._only_calls(turn)] if isinstance(messages, list) else []
            if not calls: raise
            content = [] if any(turn.get("content") is None for turn in calls) else ""
            try:
                return self._render_row([{**turn, "content": content} if self._only_calls(turn) else turn for turn in messages], **kwargs)
            except Exception:
                pass
            raise

    def _render_turns_or_parts(self, messages, **kwargs):
        try:
            return self._apply_chat_template(messages, **kwargs)
        except Exception:
            # Pixtral's and Granite's templates only read lists of parts; as in TRL, plain turns become parts.
            parts = text_turns_as_parts(messages, keep = ("assistant",) if getattr(self, "assistant_single_content", False) else ())
            if all(new is old for new, old in zip(parts, messages)): raise
            try:
                rendered = self._apply_chat_template(parts, **kwargs)
            except Exception:
                rendered = ""
            # Pixtral's skips a system turn that is a list: better the error than a lost image marker.
            texts = str([part.get("content") for part in parts])
            if not rendered or any(rendered.count(marker) < texts.count(marker) for marker in self._image_markers()): raise
            return rendered

    def _validate_and_normalize_first_message(self, messages):
        if len(messages) == 0:
            return messages
        message = messages[0]
        assert isinstance(message, dict)
        if "role" not in message and "content" not in message:
            raise TypeError(
                "Unsloth: Failed to use vision data collator!\n"
                "Maybe use `standardize_data_formats` first!"
            )
        content = message.get("content")
        if isinstance(content, str):
            message["content"] = [{"type": "text", "text": content}]
        elif isinstance(content, (list, tuple)):
            part = content[0]
            assert "type" in part
        else:
            raise TypeError(
                "Unsloth: Failed to use vision data collator!\n"
                "Your messages must be like:\n"
                "[{'role':'user', 'content':[{'type':'text', 'text':'Hello!'}]}]"
            )
        return messages

    def _call_processor(self, proc_kwargs, has_images):
        # Newer transformers no longer refuse Mllama's mixed rows, but return too few aspect ratios for them.
        if (
            has_images and "text" in proc_kwargs and "videos" not in proc_kwargs and "audio" not in proc_kwargs
            and any(len(row) == 0 for row in proc_kwargs["images"])
            and any(cls.__name__ == "MllamaProcessor" for cls in type(self.processor).__mro__)
        ):
            return self._call_processor_mixed_rows(proc_kwargs)
        try:
            return self.processor(**proc_kwargs)
        except ValueError as e:
            # Mllama rejects batches mixing image and text-only rows.
            if (
                has_images and "at least one image per sample" in str(e)
                and "videos" not in proc_kwargs and "audio" not in proc_kwargs
            ):
                return self._call_processor_mixed_rows(proc_kwargs)
            # BatchFeature can't stack Nemotron Omni pixels; error text differs on 4.x vs 5.x.
            if not has_images or not any(m in str(e) for m in ("Unable to convert output", "Unable to create tensor")):
                raise
            proc_kwargs = dict(proc_kwargs, return_tensors = None)
            batch = _tensorize_ragged_batch(self.processor(**proc_kwargs))
            if not torch.is_tensor(batch.get("input_ids")):
                raise ValueError(
                    f"Unsloth: {type(self.processor).__name__} returned unpadded input_ids for a "
                    "batch, so it cannot collate more than one example; use "
                    "per_device_train_batch_size = 1."
                ) from e
            return batch

    def _call_processor_mixed_rows(self, proc_kwargs):
        # Text-only rows get Mllama's empty image slot: zeros, with the first aspect_ratio_mask tile set.
        from transformers.feature_extraction_utils import BatchFeature
        texts, images = proc_kwargs["text"], proc_kwargs["images"]
        base = {k: v for k, v in proc_kwargs.items() if k not in ("text", "images")}
        img_rows = [i for i, row in enumerate(images) if len(row) > 0]
        txt_rows = [i for i, row in enumerate(images) if len(row) == 0]
        out_i = self.processor(text = [texts[i] for i in img_rows], images = [images[i] for i in img_rows], **base)
        out_t = self.processor(text = [texts[i] for i in txt_rows], **base)

        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        side = proc_kwargs.get("padding_side") or getattr(tokenizer, "padding_side", "right")
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        len_i, len_t = out_i["input_ids"].shape[1], out_t["input_ids"].shape[1]
        length = max(len_i, len_t)

        token_keys = ("input_ids", "attention_mask", "cross_attention_mask", "token_type_ids", "mm_token_type_ids")

        def pad_seq(key, t, group_len, value):
            # Pixel tensors can share shape[1] with the token width, so pad by key, not by shape.
            if key not in token_keys or group_len == length:
                return t
            fill = torch.full((t.shape[0], length - group_len, *t.shape[2:]), value, dtype = t.dtype, device = t.device)
            return torch.cat([fill, t] if side == "left" else [t, fill], dim = 1)

        order = torch.tensor([(img_rows + txt_rows).index(i) for i in range(len(texts))])
        merged = {}
        for key in dict.fromkeys(list(out_i.keys()) + list(out_t.keys())):
            value = pad_id if key == "input_ids" else 0
            if key in out_i and key in out_t:
                a, b = pad_seq(key, out_i[key], len_i, value), pad_seq(key, out_t[key], len_t, value)
            elif key in out_i:
                a = pad_seq(key, out_i[key], len_i, value)
                b = torch.zeros((len(txt_rows), *a.shape[1:]), dtype = a.dtype, device = a.device)
                if key == "aspect_ratio_mask":
                    b[..., 0] = 1
            else:
                b = pad_seq(key, out_t[key], len_t, value)
                a = torch.zeros((len(img_rows), *b.shape[1:]), dtype = b.dtype, device = b.device)
            merged[key] = torch.cat([a, b], dim = 0)[order]
        return BatchFeature(data = merged)

    def _collapse_assistant_content(self, messages):
        for message in messages:
            if message["role"] == "assistant":
                if isinstance(content := message.get("content"), list):
                    text_parts = [item["text"] for item in content if isinstance(item, dict) and item.get("type") == "text"]
                    if text_parts:
                        message["content"] = "".join(text_parts)
                    elif len(content) > 0 and isinstance(content[0], dict) and "text" in content[0]:
                        message["content"] = content[0]["text"]
        return messages

    def _segment_ids(self, messages, example, add_generation_prompt = False):
        ids = self._apply_chat_template(
            messages, example = example, tokenize = True, add_generation_prompt = add_generation_prompt,
        )
        if hasattr(ids, "keys") and "input_ids" in ids:
            ids = ids["input_ids"]
        if torch.is_tensor(ids):
            ids = ids.tolist()
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return list(ids)

    def _render_chat(self, prompt_messages, completion_messages=None, add_generation_prompt=False, continue_final_message=False, example=None):
        return self._render_row(
            prompt_messages + (completion_messages or []), example=example, tokenize=False, add_generation_prompt=add_generation_prompt, continue_final_message=continue_final_message
        )

    def _prompt_in_chat(self, prompt_text, chat_text, prompt):
        """Mistral's template shows the tools only before a last user turn, so the prompt changes once an answer follows."""
        same = sum(1 for _ in takewhile(lambda x: x[0] == x[1], zip(prompt_text, chat_text)))
        lost, rest = prompt_text[same:], chat_text[same:]
        content = prompt[-1].get("content") if prompt else None
        parts = content if isinstance(content, list) else [{"text": content}]
        texts = [part["text"].strip() for part in parts if isinstance(part, Mapping) and isinstance(part.get("text"), str)]
        start = max((lost.rfind(text) for text in texts + self._image_markers() if text), default = -1)
        if start >= 0:
            turn_end = lost[start:]
            at = rest.rfind(turn_end, 0, len(lost))
            while at >= 0:
                end = at + len(turn_end)
                if lost.endswith(rest[:end]): return chat_text[:same + end]
                at = rest.rfind(turn_end, 0, end - 1)
        return chat_text[:same]

    def _leaves_out_calls(self, p, c, rendered, example):
        silent = [{key: value for key, value in c[0].items() if key != "tool_calls"}, *c[1:]]
        try:
            return self._render_chat(p, silent, example=example) == rendered
        except Exception:
            return False  # Mistral's refuses a turn with neither content nor calls

    def _load_column_images(self, images):
        # Idefics2-style processors fetch URLs unguarded, so decode here with the SSRF guard.
        image_processor = self._image_processor()
        loaded = []
        for img in images:
            if img is None: continue
            if isinstance(img, (str, bytes, bytearray, dict)):
                img = _decode_image(img, image_processor)
            elif isinstance(img, Image.Image) and has_transparency(img):
                img = picture_to_rgb(img, image_processor)
            loaded.append(img)
        return loaded

    def _image_processor(self):
        return getattr(getattr(self, "processor", None), "image_processor", None)

    def _clip_frames(self):
        return _fixed_frame_count(getattr(getattr(self, "processor", None), "video_processor", None))

    def _extract_images_videos_for_example(self, example, messages):
        # images=None means no column value: fall back to images embedded in the messages.
        if example.get("images") is not None:
            image = self._load_column_images(as_image_column(example["images"]))
            video, video_kwarg = _process_videos_only(
                messages, self.patch_size*2, self._clip_frames(), self._image_processor(),
            )
        else:
            image, video, video_kwarg = process_vision_info(
                messages,
                size_factor=self.patch_size*2,
                return_video_kwargs=True,
                keep_image_size=True,
                clip_frames=self._clip_frames(),
                image_processor=self._image_processor(),
            )
            if image is None: image = []
            if video is None: video = []
        return image, video, video_kwarg

    def _extract_audio_for_example(self, example, messages):
        target_sr = next((
            sr for sr in (getattr(sub, "sampling_rate", None) for sub in _audio_sub_processors(self.processor))
            if sr is not None
        ), None)
        audio_val = example.get("audio")
        if audio_val is None:
            clips = extract_audio_info(messages, sampling_rate=target_sr)
        elif _is_audio_mapping(audio_val):
            clip = _resolve_audio_dict(audio_val, target_sr)
            if clip is None:
                raise ValueError(
                    "Unsloth: the `audio` column dict has no `array`, `path` or `url` data, "
                    "so the clip cannot be loaded and the example would train as text only."
                )
            clips = [clip]
        elif isinstance(audio_val, (list, tuple)):
            if len(audio_val) == 0:
                clips = []
            # A flat list of samples is one clip, not a list of clips; strings are path or url clips.
            elif (
                not _is_audio_mapping(audio_val[0])
                and not isinstance(audio_val[0], (list, tuple, str))
                and getattr(audio_val[0], "ndim", 0) == 0
            ):
                clips = [audio_val]
            else:
                clips = []
                for clip in audio_val:
                    if _is_audio_mapping(clip):
                        clip = _resolve_audio_dict(clip, target_sr)
                        if clip is None:
                            raise ValueError(
                                "Unsloth: an `audio` column entry has no `array`, `path` or `url` data, "
                                "so the clip cannot be loaded and the example would train as text only."
                            )
                    if clip is not None:
                        clips.append(clip)
        else:
            clips = [audio_val]
        return self._normalize_audio_clips(clips)

    def _normalize_audio_clips(self, clips):
        normalized = []
        for clip in clips:
            if torch.is_tensor(clip):
                clip = clip.detach().cpu().numpy()
            elif isinstance(clip, (list, tuple)):
                if len(clip) > 0 and isinstance(clip[0], str):
                    raise ValueError(
                        "Unsloth: an audio clip cannot be a list of strings. Pass each "
                        "path or url as its own clip or content part."
                    )
                # Catches stereo-as-nested-lists in the mono guard below
                try:
                    clip = np.asarray(clip)
                except Exception as e:
                    raise ValueError(
                        f"Unsloth: could not interpret an audio clip list as a waveform: {e}"
                    ) from e
            if getattr(clip, "ndim", 1) > 1:
                # torchaudio.load returns [channels, frames]; accept mono (1, N)
                if clip.shape[0] == 1:
                    clip = clip.reshape(-1)
                else:
                    raise ValueError(
                        f"Unsloth: audio clips must be mono 1D waveforms, got shape {tuple(clip.shape)}. "
                        "Convert stereo to mono first, e.g. waveform.mean(axis=0)."
                    )
            normalized.append(clip)
        return normalized

    def _truncate_sequence_tensors(self, batch, seq_len):
        # Slice by key: matching shape[-1] == seq_len alone can clip input_features or input_features_mask.
        new_len = self.max_seq_length
        keys = [
            k for k in ("input_ids", "attention_mask", "token_type_ids", "mm_token_type_ids")
            if k in batch and isinstance(batch[k], torch.Tensor) and batch[k].shape[-1] == seq_len
        ]
        tok = getattr(self.processor, "tokenizer", self.processor)
        audio_tokens = _declared_placeholder_tokens(AUDIO_TOKENS, tok, self.processor, ("audio_token",))
        # Missing audio strings map to unk; counting unk would trip the alignment check on truncated text.
        unk_id = getattr(tok, "unk_token_id", None)
        audio_ids = torch.tensor(
            [i for i in tok.convert_tokens_to_ids(audio_tokens)
             if isinstance(i, int) and i >= 0 and i != unk_id],
            device=batch["input_ids"].device,
        )
        n_audio = int(torch.isin(batch["input_ids"], audio_ids).sum())
        if self._tokenizer_padding_side() == "left":
            # Keep each row's first new_len content tokens; a plain slice can leave short rows only left padding.
            lengths = batch["attention_mask"].sum(-1)
            starts = seq_len - torch.clamp(lengths, min=new_len)
            gather_idx = starts.unsqueeze(1) + torch.arange(new_len, device=starts.device)
            for k in keys:
                batch[k] = torch.gather(batch[k], 1, gather_idx)
        else:
            for k in keys:
                batch[k] = batch[k][..., :new_len]
        if int(torch.isin(batch["input_ids"], audio_ids).sum()) != n_audio:
            raise ValueError(
                f"Unsloth: max_seq_length = {new_len} cuts into the expanded audio tokens, which "
                "breaks audio alignment at model forward. Increase max_seq_length or shorten the audio."
            )
        return batch

    def _extract_images_for_pc(self, example, p_msgs, c_msgs):
        imgs = None
        vids = None
        vids_kwarg = None
        try:
            msg_list = (p_msgs or []) + (c_msgs or [])
            column = example.get("images")
            # len(), not truthiness: bool() raises on a with_format("torch") column stacked as (N, C, H, W).
            if column is not None and len(column) > 0:
                imgs = self._load_column_images(column)
                vids, vids_kwarg = _process_videos_only(
                    msg_list, self.patch_size*2, self._clip_frames(), self._image_processor(),
                )
            elif msg_list:
                imgs, vids, vids_kwarg = process_vision_info(
                    msg_list,
                    size_factor=self.patch_size*2,
                    return_video_kwargs=True,
                    keep_image_size=True,
                    clip_frames=self._clip_frames(),
                    image_processor=self._image_processor(),
                )
                if imgs is None: imgs = []
                if vids is None: vids = []
        except Exception as e:
            logger.warning(f"Unsloth: _extract_images_for_pc failed to extract images/videos: {e}")
            imgs = []
            vids = []
        
        return imgs, vids, vids_kwarg

    def _resize_images_inplace(self, image):

        def quantize_to_factor(x):
            return max(factor, int(factor * (
                math.ceil(x/factor) if x >= image_size - 1e-6 else math.floor(x/factor+0.5)
            )))

        if image is not None and getattr(self, "_processor_sizes_images", False):
            return self._shrink_to_processor_size(image)
        if image is None or self.image_size is None or (isinstance(self.image_size, (tuple, list)) and len(self.image_size) == 0):
            return image or []
        image_size = self.image_size
        is_tuple = type(image_size) is tuple
        snap = self.snap_to_patch_size
        if snap:
            factor = self.patch_size * 2

        for i, img in enumerate(image):
            if isinstance(img, (np.ndarray, torch.Tensor)):
                img = image[i] = self._array_to_rgb(img)
            if scales_gray16(img): img = image[i] = img.convert("RGB")  # scale a 16-bit scan before the resize
            if is_tuple:
                image[i] = img.resize(image_size, LANCZOS)
                continue
            side = self.size_func(img)
            if side > image_size and hasattr(img, "resize"):
                w, h = img.size
                # max(1, _) avoids zero-side crash on degenerate aspect ratios.
                new_w = max(1, (w * image_size + side // 2) // side)
                new_h = max(1, (h * image_size + side // 2) // side)
                if snap:
                    new_w, new_h = quantize_to_factor(new_w), quantize_to_factor(new_h)

                # Qwen2-VL smart_resize rejects aspect > MAX_RATIO; warn once.
                global _WARNED_DEGENERATE_ASPECT
                if (not _WARNED_DEGENERATE_ASPECT
                        and max(new_w, new_h) > MAX_RATIO * min(new_w, new_h)):
                    _WARNED_DEGENERATE_ASPECT = True
                    warnings.warn(
                        f"Unsloth: {w}x{h} -> ({new_w}, {new_h}) aspect "
                        f"{max(new_w, new_h) // min(new_w, new_h)} > "
                        f"MAX_RATIO={MAX_RATIO}. Qwen2-VL/2.5-VL will reject; "
                        "filter degenerate-aspect images from your dataset.",
                        UserWarning,
                        stacklevel = 2,
                    )

                image[i] = img.resize((new_w, new_h), LANCZOS)

        return image

    def _array_to_rgb(self, array):
        image = _array_to_pil(array)
        return picture_to_rgb(image, self._image_processor()) if has_transparency(image) else image

    def _shrink_to_processor_size(self, images):
        """Resize larger images early so a batch does not hold every photo at full size."""
        image_processor = self.processor.image_processor
        for i, img in enumerate(images):
            if isinstance(img, (np.ndarray, torch.Tensor)):
                img = images[i] = self._array_to_rgb(img)
            if not hasattr(img, "resize"): continue
            images[i] = _shrink_to_processor_size(image_processor, img)
        return images

    def _cast_pixel_values_dtype_inplace(self, batch, key='pixel_values'):
        pixel_values = batch[key]
        if type(pixel_values) is list:
            for j, pixel_value_j in enumerate(pixel_values):
                if type(pixel_value_j) is list:
                    for k, pixel_value_k in enumerate(pixel_value_j):
                        if pixel_value_k.dtype != self.dtype:
                            pixel_value_j[k] = pixel_value_k.to(self.dtype)
                else:
                    if pixel_value_j.dtype != self.dtype:
                        pixel_values[j] = pixel_value_j.to(self.dtype)
            batch[key] = pixel_values
        else:
            if batch[key].dtype != self.dtype:
                batch[key] = batch[key].to(self.dtype)
        return batch

    def _tokenizer_padding_side(self) -> str:
        tok = getattr(self.processor, "tokenizer", self.processor)
        side = getattr(tok, "padding_side", "right")
        return "left" if side == "left" else "right"

    def _pad_token_id_or_fail(self) -> int:
        tok = getattr(self.processor, "tokenizer", self.processor)
        pad_id = getattr(tok, "pad_token_id", None)
        if pad_id is None:
            raise ValueError("Tokenizer must define `pad_token_id` for prompt–completion collation.")
        return pad_id

    @_no_grad
    def _flush_to_side(
        self,
        attention_mask: torch.Tensor,
        input_ids:     torch.Tensor,
        side:          str,
        pad_token_id:  int,
        extra_tensors: Sequence[torch.Tensor] | None = None,
        extra_pad_values: Sequence[int | float | bool] | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
        B, L = input_ids.shape
        device = input_ids.device

        if attention_mask.all():
            if extra_tensors:
                return attention_mask, input_ids, tuple(extra_tensors)
            return attention_mask, input_ids, ()

        keep = attention_mask.to(device=device, dtype=torch.bool)
        k    = keep.sum(dim=1)
        rank = keep.to(device=device, dtype=torch.int64).cumsum(dim=1) - 1

        if side == "left":
            dst = (L - k).unsqueeze(1) + rank
        elif side == "right":
            dst = rank
        else:
            raise ValueError("side must be 'left' or 'right'")

        new_ids  = input_ids.new_full((B, L), pad_token_id)
        new_attn = attention_mask.new_zeros((B, L))

        ridx, csrc = keep.nonzero(as_tuple=True)
        cdst = dst[ridx, csrc].to(torch.long)

        new_ids[ridx,  cdst] = input_ids[ridx, csrc]
        if new_attn.dtype == torch.bool:
            new_attn[ridx, cdst] = True
        else:
            new_attn[ridx, cdst] = 1

        new_extras: list[torch.Tensor] = []
        if extra_tensors is not None:
            if extra_pad_values is None:
                extra_pad_values = [0] * len(extra_tensors)
            assert len(extra_pad_values) == len(extra_tensors), "extra_pad_values must match extra_tensors"
            for m, padv in zip(extra_tensors, extra_pad_values):
                out = m.new_full(m.shape, padv)
                out[ridx, cdst] = m[ridx, csrc]
                new_extras.append(out)

        max_k = int(k.max().item())
        if 0 < max_k < L:
            if side == "left":
                sl = slice(L - max_k, L)
            else:
                sl = slice(0, max_k)
            new_ids  = new_ids[:,  sl]
            new_attn = new_attn[:, sl]
            if new_extras:
                new_extras = [e[:, sl] for e in new_extras]

        return new_attn, new_ids, tuple(new_extras)

    @staticmethod
    def _left_truncation_index(lengths, L, max_len):
        # Keep each row's start like TRL; [-max_len:] cut the prompt and its image tokens.
        starts = L - lengths.clamp(min=max_len)
        return starts.unsqueeze(1) + torch.arange(max_len, device=lengths.device)

    def _truncate_by_side(self, input_ids, attention_mask, completion_mask, side, max_len, token_type_ids=None):
        _, L = input_ids.shape
        if L <= max_len:
            return [input_ids, attention_mask, completion_mask] + ([token_type_ids] if token_type_ids is not None else [])
        if side == "left":
            idx = self._left_truncation_index(attention_mask.sum(-1), L, max_len)
            take = lambda t: torch.gather(t, 1, idx)
        else:
            take = lambda t: t[:, :max_len]

        input_ids       = take(input_ids)
        attention_mask  = take(attention_mask)
        completion_mask = take(completion_mask)

        if token_type_ids is not None:
            token_type_ids = take(token_type_ids)
        return [input_ids, attention_mask, completion_mask] + ([token_type_ids] if token_type_ids is not None else [])

    def _raise_if_truncation_cut_media(self, before, after, pad_id):
        # Feature slots only: a cut delimiter alone (<|vision_end|>) still aligns at forward.
        feature_ids = getattr(self, "_feature_token_ids", None)
        if feature_ids:
            media = torch.tensor(feature_ids, device = before.device)
        else:
            media = self._get_padding_token_ids_on_device(before.device)
            # Processor-only placeholders (Step-3.7 `<im_patch>`) are absent from the tokenizer lists.
            declared = [getattr(self.processor, f"{kind}_token_id", None) for kind in ("image", "video", "audio")]
            declared = [x for x in declared if isinstance(x, int)]
            if declared:
                media = torch.cat((media, torch.tensor(declared, dtype = media.dtype, device = media.device)))
        media = media[media != pad_id]
        # Negative ids are processor-inserted sentinels (Phi-4-reasoning-vision -200).
        count = lambda ids: int((torch.isin(ids, media) | (ids < 0)).sum())
        cut = count(before) - count(after)
        if cut > 0:
            raise ValueError(
                f"Unsloth: max_seq_length = {self.max_seq_length} truncated {cut} image / audio placeholder "
                "tokens out of a prompt / completion batch, so the batch no longer matches its media "
                "features. Increase max_seq_length or shorten the prompt."
            )

    def _pad_to_multiple(self, input_ids, attention_mask, completion_mask, side, pad_id, multiple, token_type_ids=None, token_type_pad_id=0):
        B, L = input_ids.shape
        L2 = ((L + multiple - 1) // multiple) * multiple
        if L2 == L:
            return [input_ids, attention_mask, completion_mask] + ([token_type_ids] if token_type_ids is not None else [])
        pad_len = L2 - L

        pad_ids = torch.full((B, pad_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        zeros_att = torch.zeros((B, pad_len), dtype=attention_mask.dtype, device=attention_mask.device)
        zeros_comp = torch.zeros((B, pad_len), dtype=completion_mask.dtype, device=completion_mask.device)

        if token_type_ids is not None:
            pad_token_type_ids = torch.full((B, pad_len), token_type_pad_id, dtype=token_type_ids.dtype, device=token_type_ids.device)

        if side == "left":
            input_ids = torch.cat((pad_ids, input_ids), dim=1)
            attention_mask = torch.cat((zeros_att, attention_mask), dim=1)
            completion_mask = torch.cat((zeros_comp, completion_mask), dim=1)
            if token_type_ids is not None:
                token_type_ids = torch.cat((pad_token_type_ids, token_type_ids), dim=1)
        else:
            input_ids = torch.cat((input_ids, pad_ids), dim=1)
            attention_mask = torch.cat((attention_mask, zeros_att), dim=1)
            completion_mask = torch.cat((completion_mask, zeros_comp), dim=1)
            if token_type_ids is not None:
                token_type_ids = torch.cat((token_type_ids, pad_token_type_ids), dim=1)
        return [input_ids, attention_mask, completion_mask] + ([token_type_ids] if token_type_ids is not None else [])

    def _count_final_space_tokens(self, text):
        if not text[-1:].isspace(): return 0
        tokenizer = getattr(self.processor, "tokenizer", self.processor)
        line = text[text.rstrip().rfind("\n") + 1:]
        count = lambda part: len(tokenizer(part, add_special_tokens = False)["input_ids"])
        return max(count(line) - count(line.rstrip()), 0)

    def _collate_prompt_completion(self, examples, keep_earlier_answers = False):
        prompt_texts, completion_texts, images, videos, audios = [], [], [], [], []
        video_kwargs = {'fps': []}
        prompt_ids, completion_ids = ([], []) if _renders_segment_ids(self.processor) else (None, None)

        for ex in examples:
            p, c = ex["prompt"], ex["completion"]
            # Longer chats stop at a picture that cannot be read, as they do when they are not split.
            long_chat = keep_earlier_answers and not self._has_one_answer(ex)

            is_p_msgs = isinstance(p, list) and (len(p) == 0 or isinstance(p[0], dict))
            is_c_msgs = isinstance(c, list) and (len(c) == 0 or isinstance(c[0], dict))

            if is_p_msgs:
                turns = p + c if is_c_msgs else p
                ex = self._read_image_column(ex, turns)
                if not long_chat: ex = self._read_prompt_completion_images(ex, turns)
                turns = self._place_column_images(ex, turns)
                p, c = turns[:len(p)], turns[len(p):] if is_c_msgs else c
                self._validate_and_normalize_first_message(p)
                if self.assistant_single_content:
                    self._collapse_assistant_content(p)
                p = self._clean_none_keys(p)
                p_txt = self._render_chat(p, add_generation_prompt=True, continue_final_message=False, example=ex)
            else:
                p_txt = str(p)
                ex = self._read_image_column(ex, ({"content": p_txt},))
                self._place_column_images(ex, ({"content": p_txt},))  # nothing to place; stops at one bare array

            if is_c_msgs:
                needs_calls = not keep_earlier_answers and bool(c) and self._calls_without_text(c[0])
                if needs_calls and self._only_calls(c[0]):
                    c = [{**c[0], "content": "" if self.assistant_single_content else []}, *c[1:]]
                elif not keep_earlier_answers or (c and c[0].get("content")):  # a chat may end in an empty answer
                    self._validate_and_normalize_first_message(c)
                if self.assistant_single_content:
                    self._collapse_assistant_content(c)
                c = self._clean_none_keys(c)
                pc_txt = self._render_chat(prompt_messages=p, completion_messages=c, example=ex)
                if needs_calls and self._leaves_out_calls(p, c, pc_txt, ex):
                    raise ValueError(
                        "Unsloth: this chat template leaves out `tool_calls`, and the answer of this row starts with a turn "
                        "that is only a tool call. Use a chat template with tool calls, or write the call as text."
                    )
                # Some templates append common items, so split at the shared prefix; see trl/data_utils.py.
                if not pc_txt.startswith(p_txt):
                    p_txt = self._prompt_in_chat(p_txt, pc_txt, p if is_p_msgs else [])
                c_txt = pc_txt[len(p_txt):]
            else:
                c_txt = str(c)

            if prompt_ids is not None and is_p_msgs and is_c_msgs:
                p_ids = self._segment_ids(p, ex, add_generation_prompt = True)
                pc_ids = self._segment_ids(p + c, ex)
                n = len(p_ids) if pc_ids[:len(p_ids)] == p_ids else \
                    sum(1 for _ in takewhile(lambda x: x[0] == x[1], zip(p_ids, pc_ids)))
                prompt_ids.append(pc_ids[:n])
                completion_ids.append(pc_ids[n:])
            else:
                # A string prompt or completion has no segments; the whole batch takes the text path.
                prompt_ids = completion_ids = None

            column = as_image_column(ex.get("images"))
            if column is not ex.get("images") and self._takes_one_image(p_txt):
                ex = {**ex, "images": column}
            if long_chat:
                imgs, vids, vids_kwarg = self._extract_images_videos_for_example(ex, p + c)
            else:
                imgs, vids, vids_kwarg = self._extract_images_for_pc(ex, p if is_p_msgs else None, c if is_c_msgs else None)
            imgs = self._resize_images_inplace(imgs)

            prompt_texts.append(p_txt)
            completion_texts.append(c_txt)
            images.append(imgs or [])

            if vids:
                videos.append(vids)
                if vids_kwarg is None:
                    vids_kwarg = {"fps": []}
                video_kwargs['fps'].extend(vids_kwarg['fps'])

            if is_c_msgs and extract_audio_info(c):
                raise ValueError(
                    "Unsloth: audio inside `completion` is not supported yet. "
                    "Move the audio content parts into `prompt`."
                )
            audio = self._extract_audio_for_example(ex, p if is_p_msgs else [])
            audios.extend(audio)

        completion_kwargs = dict(
            padding=True,
            padding_side="right",
            return_tensors="pt",
            add_special_tokens=False,
        )
        prompt_kwargs = dict(
            padding=True,
            padding_side="left",
            return_tensors="pt",
            add_special_tokens=False,
        )
        pc_has_images = any(len(x) > 0 for x in images)
        if pc_has_images:
            prompt_kwargs["images"] = images
        if len(videos) > 0:
            videos, extra = video_processor_kwargs(self.processor, videos, video_kwargs["fps"])
            prompt_kwargs["videos"] = videos
            prompt_kwargs.update(extra)
        if audios:
            prompt_kwargs[getattr(self, "audio_call_kwarg", "audio")] = audios
            if self._full_length_audio:
                _text_only_padding(prompt_kwargs)

        if prompt_ids is not None:
            proc_prompts = self._call_processor(dict(prompt_kwargs, input_ids = prompt_ids), pc_has_images)
            proc_completions = self.processor(input_ids = completion_ids, **completion_kwargs)
        else:
            proc_prompts = self._call_processor(dict(prompt_kwargs, text = prompt_texts), pc_has_images)
            proc_completions = self.processor(text=completion_texts, **completion_kwargs)
            # MllamaProcessor prepends <|begin_of_text|> to every text; drop it so the answer does not train on BOS
            tokenizer = getattr(self.processor, "tokenizer", None)
            bos, bos_id = getattr(tokenizer, "bos_token", None), getattr(tokenizer, "bos_token_id", None)
            c_ids = proc_completions["input_ids"]
            if bos is not None and bos_id is not None and c_ids.shape[1] > 0 and (c_ids[:, 0] == bos_id).all() \
                    and not any(t.startswith(bos) for t in completion_texts):
                proc_completions = {k: v[:, 1:] if torch.is_tensor(v) and v.dim() == 2 and v.shape == c_ids.shape else v
                                    for k, v in proc_completions.items()}

        p_ids, c_ids = proc_prompts["input_ids"], proc_completions["input_ids"]
        p_m, c_m = proc_prompts["attention_mask"], proc_completions["attention_mask"]
        # Gemma 3n emits token_type_ids, Gemma 4 mm_token_type_ids; an unrouted key stays at prompt width.
        tt_key = "token_type_ids" if "token_type_ids" in proc_prompts else "mm_token_type_ids"
        p_tt, c_tt = proc_prompts.get(tt_key, None), proc_completions.get(tt_key, None)

        input_ids = torch.cat((p_ids, c_ids), dim=1)
        untruncated_ids = input_ids
        attention_mask = torch.cat((p_m, c_m), dim=1)
        p_answers = torch.zeros_like(p_m)
        if keep_earlier_answers:
            # The response masker finds the earlier answers of a chat, but would also train the prompt's final space.
            for i, ex in enumerate(examples):
                if not self._has_one_answer(ex):
                    spaces = self._count_final_space_tokens(prompt_texts[i]) if ex["completion"] else 0
                    p_answers[i, :p_m.shape[1] - spaces] = 1
        completion_mask = torch.cat((p_answers, c_m), dim=1)
        if p_tt is not None or c_tt is not None:
            # A side missing the key is text-only: type 0 in both vocabularies
            if p_tt is None: p_tt = torch.zeros_like(p_ids)
            if c_tt is None: c_tt = torch.zeros_like(c_ids)
            token_type_ids = torch.cat((p_tt, c_tt), dim=1)
        else:
            token_type_ids = None

        pad_id = self._pad_token_id_or_fail()
        flush_side = self._tokenizer_padding_side()
        pre_flush = (attention_mask, input_ids)
        if token_type_ids is not None:
            attention_mask, input_ids, (completion_mask, token_type_ids) = self._flush_to_side(
                attention_mask, input_ids, flush_side, pad_id, (completion_mask, token_type_ids)
            )

            if self.max_seq_length is not None:
                input_ids, attention_mask, completion_mask, token_type_ids = self._truncate_by_side(
                    input_ids, attention_mask, completion_mask, flush_side, self.max_seq_length, token_type_ids=token_type_ids
                )

            if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
                input_ids, attention_mask, completion_mask, token_type_ids = self._pad_to_multiple(
                    input_ids, attention_mask, completion_mask, flush_side, pad_id, self.pad_to_multiple_of, token_type_ids=token_type_ids
                )
        else:
            attention_mask, input_ids, (completion_mask,) = self._flush_to_side(
                attention_mask, input_ids, flush_side, pad_id, (completion_mask,)
            )

            if self.max_seq_length is not None:
                input_ids, attention_mask, completion_mask = self._truncate_by_side(
                    input_ids, attention_mask, completion_mask, flush_side, self.max_seq_length
                )

            if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
                input_ids, attention_mask, completion_mask = self._pad_to_multiple(
                    input_ids, attention_mask, completion_mask, flush_side, pad_id, self.pad_to_multiple_of
                )

        # Mllama: completion tokens see the images the last prompt token sees (prompts are left padded).
        cross_mask = proc_prompts.get("cross_attention_mask", None)
        if cross_mask is not None:
            cross_mask = torch.cat((cross_mask, cross_mask[:, -1:].expand(-1, c_ids.shape[1], *cross_mask.shape[2:])), dim=1)
            _, _, (cross_mask,) = self._flush_to_side(*pre_flush, flush_side, pad_id, (cross_mask,))
            max_len = self.max_seq_length
            if max_len is not None and cross_mask.shape[1] > max_len:
                # Same rows as _truncate_by_side, or the mask shifts against input_ids.
                if flush_side == "left":
                    idx = self._left_truncation_index(pre_flush[0].sum(-1), cross_mask.shape[1], max_len)
                    cross_mask = cross_mask[torch.arange(cross_mask.shape[0], device = idx.device).unsqueeze(1), idx]
                else:
                    cross_mask = cross_mask[:, :max_len]
            if cross_mask.shape[1] < input_ids.shape[1]:
                fill = cross_mask.new_zeros((cross_mask.shape[0], input_ids.shape[1] - cross_mask.shape[1], *cross_mask.shape[2:]))
                cross_mask = torch.cat((fill, cross_mask) if flush_side == "left" else (cross_mask, fill), dim=1)

        # Cross-attention models (Mllama) do not align placeholder tokens with features.
        if (pc_has_images or videos or audios) and cross_mask is None and self.max_seq_length is not None \
            and untruncated_ids.shape[1] > self.max_seq_length:
            self._raise_if_truncation_cut_media(untruncated_ids, input_ids, pad_id)

        labels = input_ids.clone()
        labels[attention_mask == 0] = self.ignore_index
        padding_ids = self._get_padding_token_ids_on_device(labels.device)
        labels[torch.isin(labels, padding_ids)] = self.ignore_index
        labels[labels < 0] = self.ignore_index
        self._mask_targets_after_padding(labels, attention_mask)
        if self.completion_only_loss:
            labels[completion_mask == 0] = self.ignore_index

        out = dict(proc_prompts)
        out["input_ids"] = input_ids
        out["attention_mask"] = attention_mask
        out["labels"] = labels
        if token_type_ids is not None:
            out[tt_key] = token_type_ids
        if cross_mask is not None:
            out["cross_attention_mask"] = cross_mask
        if 'pixel_values' in out:
            out = self._cast_pixel_values_dtype_inplace(out)
        if 'pixel_values_videos' in out:
            out = self._cast_pixel_values_dtype_inplace(out, 'pixel_values_videos')

        return out

    def _clean_none_keys(self, messages):
        """Remove None-valued keys added by Arrow serialization"""
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        keys_to_remove = [k for k, v in item.items() if v is None]
                        for k in keys_to_remove:
                            del item[k]
        return messages
