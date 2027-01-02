"""A thin client for a locally running OECD QSAR Toolbox Web API, with a stand-in mode.

Why a client of our own rather than a dependency
------------------------------------------------
``PyQSARToolbox`` has one release and no track record, and the thing it wraps is a Windows-only
desktop application whose Web API binds to ``127.0.0.1`` on a port the Toolbox WebSuite picks at
run time. Taking a dependency on it would put a package this project cannot run in CI into the
install graph for a service this project cannot reach. A few hundred lines of ``httpx`` against
a documented base URL costs less and fails more clearly.

What is verified and what is not
--------------------------------
The base URL pattern ``http://{host}:{port}/api/v6{route}`` and the route
``/about/toolbox/version`` are documented and are what :meth:`ToolboxClient.version` uses for
its health check. **The remaining routes here are defaults, not verified paths.** The public
documentation describes the client *methods* - search by CAS, SMILES and name, list profilers,
profile a chemical, apply a QSAR model, ask whether a chemical is in a model's domain - without
publishing the HTTP paths behind them, and the only authority for those is the Swagger document
the local Toolbox serves. So every route is a template this package does not assert: point
``routes`` at what your own instance serves, and :meth:`ToolboxClient.check_routes` tells you
which of the defaults that instance actually answers rather than letting a 404 surface later as
an empty result.

Nothing here is called by the pipeline unless a host and port are configured. The Toolbox is
bound to localhost, so this reaches no public service and no outbound request leaves the
machine.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from insilico_derm.logging_utils import get_logger

LOG = get_logger(__name__)

#: The documented base-URL shape. ``v6`` is part of the path, not a header.
BASE_URL_TEMPLATE = "http://{host}:{port}/api/v6"

#: Route templates. Only ``version`` is documented; see the module docstring. Override any of
#: them through ``ToolboxClient(routes=...)``.
DEFAULT_ROUTES: dict[str, str] = {
    "version": "/about/toolbox/version",
    "search_cas": "/search/cas/{cas}",
    "search_smiles": "/search/smiles/{smiles}",
    "search_name": "/search/name/{name}",
    "profilers": "/profiling/profilers",
    "profile": "/profiling/{profiler_guid}/{chem_id}",
    "qsar_models": "/qsar/models",
    "qsar_apply": "/qsar/apply/{qsar_guid}/{chem_id}",
    "qsar_domain": "/qsar/domain/{qsar_guid}/{chem_id}",
}

#: Routes this package treats as confirmed against the published documentation.
VERIFIED_ROUTES: frozenset[str] = frozenset({"version"})


class ToolboxUnavailable(RuntimeError):
    """Raised when the Toolbox Web API cannot be reached or answers unusably."""


@dataclass(slots=True)
class ToolboxRecord:
    """One Toolbox answer about one structure, flattened for the report.

    ``in_domain`` is deliberately ``str`` and not ``bool``: the Toolbox answers the domain
    question with a sentence, and collapsing "in domain for the structural analogues but
    outside the parametric range" to ``False`` would discard the half of it that tells a
    reviewer what to do next.
    """

    ligand: str
    chem_id: str = ""
    endpoint: str = ""
    model: str = ""
    value: str = ""
    in_domain: str = ""
    category: str = ""
    analogues: str = ""
    source: str = "oecd_qsar_toolbox"
    result_source: str = "api"
    status: str = "ok"
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ligand": self.ligand,
            "qsar_source": self.source,
            "chem_id": self.chem_id,
            "qsar_model": self.model,
            "endpoint": self.endpoint,
            "value": self.value,
            "in_domain_statement": self.in_domain,
            "category": self.category,
            "analogues": self.analogues,
            "result_source": self.result_source,
            "status": self.status,
            "reason": self.reason,
            "provenance": "QSAR_IMPORTED" if self.status == "ok" else "NOT_APPLICABLE",
        }


def httpx_available() -> bool:
    """True when ``httpx`` can be imported."""
    try:
        import httpx  # noqa: F401
    except ImportError:
        return False
    return True


class ToolboxClient:
    """Talk to a local Toolbox Web API, or read a directory of stand-in responses.

    With ``fixture_dir`` set, no request is made at all: each route's response is read from
    ``<fixture_dir>/<route>.json``. That is what CI uses, and every record it produces is
    marked ``result_source='fixture'``.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int | None = None,
        routes: Mapping[str, str] | None = None,
        fixture_dir: str | Path | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.host = host
        self.port = port
        self.routes = {**DEFAULT_ROUTES, **(dict(routes) if routes else {})}
        self.fixture_dir = Path(fixture_dir) if fixture_dir is not None else None
        self.timeout_s = timeout_s

    @property
    def base_url(self) -> str:
        if self.port is None:
            raise ToolboxUnavailable(
                "no Toolbox port was configured. The Web API binds to localhost on a port the "
                "Toolbox WebSuite assigns at run time: read it from the WebSuite window and "
                "set toolbox_port, or supply stand-in responses with toolbox_fixture_dir"
            )
        return BASE_URL_TEMPLATE.format(host=self.host, port=self.port)

    def _fixture(self, route: str) -> Any:
        assert self.fixture_dir is not None
        path = self.fixture_dir / f"{route}.json"
        if not path.exists():
            raise ToolboxUnavailable(
                f"no stand-in Toolbox response for route {route!r} at {path}"
            )
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ToolboxUnavailable(f"{path} is not valid JSON: {exc}") from exc

    def get(self, route: str, **parameters: Any) -> Any:
        """Call one named route, or read its stand-in response."""
        if route not in self.routes:
            raise ToolboxUnavailable(
                f"unknown route {route!r}; configured routes are "
                f"{', '.join(sorted(self.routes))}"
            )
        if self.fixture_dir is not None:
            return self._fixture(route)
        if not httpx_available():
            raise ToolboxUnavailable(
                "httpx is not installed; pip install 'insilico-derm[qsar]'"
            )
        import httpx

        url = self.base_url + self.routes[route].format(**parameters)
        try:
            response = httpx.get(url, timeout=self.timeout_s)
        except Exception as exc:  # pragma: no cover - network failure surface
            raise ToolboxUnavailable(
                f"the Toolbox Web API at {self.base_url} could not be reached: {exc}. It only "
                f"runs while the Toolbox WebSuite is open on this machine."
            ) from exc
        if response.status_code == 404 and route not in VERIFIED_ROUTES:
            raise ToolboxUnavailable(
                f"route {route!r} answered 404 at {url}. This package ships that path as an "
                f"unverified default: check what your Toolbox serves and override it through "
                f"the routes setting."
            )
        if response.status_code >= 400:
            raise ToolboxUnavailable(
                f"the Toolbox Web API answered {response.status_code} for {route!r}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise ToolboxUnavailable(
                f"the Toolbox Web API returned a non-JSON body for {route!r}"
            ) from exc

    def version(self) -> str:
        """The Toolbox version, through the one documented route. Also the health check."""
        payload = self.get("version")
        if isinstance(payload, Mapping):
            for key in ("version", "Version", "toolboxVersion"):
                if key in payload:
                    return str(payload[key])
        return str(payload)

    def check_routes(self, names: Sequence[str] | None = None) -> dict[str, str]:
        """Report which configured routes this instance answers.

        Worth running once against a new Toolbox build: it turns the unverified defaults into
        a known-good set before a campaign depends on them, rather than after.
        """
        out: dict[str, str] = {}
        for name in names or sorted(self.routes):
            if name in VERIFIED_ROUTES or name == "version":
                probe: dict[str, Any] = {}
            else:
                probe = {
                    key: "probe"
                    for key in ("cas", "smiles", "name", "profiler_guid", "chem_id", "qsar_guid")
                    if "{" + key + "}" in self.routes[name]
                }
            try:
                self.get(name, **probe)
            except ToolboxUnavailable as exc:
                out[name] = f"unavailable: {exc}"
            else:
                out[name] = "answers"
        return out


def _records_from_payload(
    payload: Any, *, ligand: str, result_source: str
) -> list[ToolboxRecord]:
    """Flatten whatever the Toolbox returned into rows, keeping what is not understood.

    Field names differ between Toolbox builds, so known keys are mapped and everything else is
    kept in ``extra`` rather than dropped: a build that renames a field then loses nothing, and
    the rename is visible in the table instead of appearing as a blank column.
    """
    if isinstance(payload, Mapping):
        rows: list[Mapping[str, Any]] = [payload]
    elif isinstance(payload, list):
        rows = [row for row in payload if isinstance(row, Mapping)]
    else:
        return []
    out: list[ToolboxRecord] = []
    for row in rows:
        lowered = {str(k).strip().lower(): v for k, v in row.items()}

        def pick(*keys: str, fields: Mapping[str, Any] = lowered) -> str:
            for key in keys:
                value = fields.get(key)
                if value not in (None, ""):
                    return str(value).strip()
            return ""

        known = {
            "chemid", "chem_id", "endpoint", "endpointname", "model", "modelname", "caption",
            "value", "result", "prediction", "domain", "applicabilitydomain", "in_domain",
            "category", "categoryname", "analogues", "analogs", "names",
        }
        out.append(
            ToolboxRecord(
                ligand=ligand,
                chem_id=pick("chemid", "chem_id"),
                endpoint=pick("endpoint", "endpointname"),
                model=pick("model", "modelname", "caption"),
                value=pick("value", "result", "prediction"),
                in_domain=pick("domain", "applicabilitydomain", "in_domain"),
                category=pick("category", "categoryname"),
                analogues=pick("analogues", "analogs"),
                result_source=result_source,
                extra={k: v for k, v in lowered.items() if k not in known},
            )
        )
    return out


def query_toolbox(
    ligands: Mapping[str, str],
    *,
    client: ToolboxClient,
    route: str = "search_smiles",
) -> list[ToolboxRecord]:
    """Ask the Toolbox about each ``{name: smiles}``, keeping a row per structure either way.

    A structure the Toolbox cannot answer for keeps its row with the reason. One failure does
    not end the loop: a structure the Toolbox has never seen is a normal outcome, and for a
    polymeric species it is the expected one.
    """
    result_source = "fixture" if client.fixture_dir is not None else "api"
    out: list[ToolboxRecord] = []
    for name, smiles in ligands.items():
        try:
            payload = client.get(route, smiles=smiles, name=name, cas=name)
        except ToolboxUnavailable as exc:
            out.append(
                ToolboxRecord(
                    ligand=name, result_source=result_source, status="skipped", reason=str(exc)
                )
            )
            continue
        records = _records_from_payload(payload, ligand=name, result_source=result_source)
        if not records:
            out.append(
                ToolboxRecord(
                    ligand=name, result_source=result_source, status="skipped",
                    reason="the Toolbox returned no record for this structure",
                )
            )
            continue
        out.extend(records)
    return out


def toolbox_frame(records: Iterable[ToolboxRecord]) -> pd.DataFrame:
    """The ``qsar_toolbox_records`` table."""
    rows = [r.as_dict() for r in records]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def toolbox_warnings(records: Sequence[ToolboxRecord]) -> list[str]:
    """Sentences the report needs about Toolbox-derived rows."""
    out: list[str] = []
    if not records:
        return out
    fixtures = [r for r in records if r.result_source == "fixture" and r.status == "ok"]
    if fixtures:
        out.append(
            f"{len(fixtures)} QSAR Toolbox rows came from stand-in responses supplied for "
            f"testing, not from a Toolbox instance. They exercise the reporting path and are "
            f"not evidence about these structures."
        )
    skipped = [r for r in records if r.status == "skipped"]
    if skipped and len(skipped) == len(records):
        out.append(
            f"The QSAR Toolbox returned nothing for any structure: {skipped[0].reason}. No "
            f"category or read-across analogue is available for this run."
        )
    with_category = [r for r in records if r.status == "ok" and r.category]
    if with_category:
        out.append(
            f"{len(with_category)} rows carry a Toolbox category. A category and its analogues "
            f"are what a read-across argument rests on, and they carry more information than "
            f"the endpoint call beside them: the analogues are named in the table so the "
            f"argument can be checked rather than taken on trust."
        )
    undomained = [r for r in records if r.status == "ok" and not r.in_domain]
    if undomained:
        out.append(
            f"{len(undomained)} Toolbox rows arrived with no applicability-domain statement. "
            f"The Toolbox answers that question with a sentence rather than a flag, and its "
            f"absence is not an in-domain verdict."
        )
    return out
