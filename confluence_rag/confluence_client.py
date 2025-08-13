from __future__ import annotations

import base64
import time
from typing import Dict, Generator, Iterable, List, Optional

import requests

from .config import get_settings


class ConfluenceClient:
    def __init__(self, base_url: Optional[str] = None, auth: Optional[str] = None) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.confluence_base_url).rstrip("/")
        self.auth = auth or settings.confluence_auth

        # Prepare headers
        if ":" in self.auth:
            # basic: email:api_token
            b64 = base64.b64encode(self.auth.encode()).decode()
            self.headers = {"Authorization": f"Basic {b64}", "Accept": "application/json"}
        else:
            # bearer PAT
            self.headers = {"Authorization": f"Bearer {self.auth}", "Accept": "application/json"}

    def _get(self, path: str, params: Optional[dict] = None) -> dict:
        # Support both relative and absolute URLs
        if path.startswith("http://") or path.startswith("https://"):
            url = path
        else:
            url = f"{self.base_url}{path}"
        r = requests.get(url, headers=self.headers, params=params, timeout=30)
        r.raise_for_status()
        return r.json()

    def search_cql(self, cql: str, limit: int = 50) -> Generator[dict, None, None]:
        """Iterate all CQL results following the server-provided next link.

        Uses /rest/api/search and follows _links.next across pages, which is the
        most reliable way to paginate beyond the default page size.
        """
        path = "/rest/api/search"
        params: Optional[dict] = {"cql": cql, "start": 0, "limit": limit}
        while True:
            data = self._get(path, params=params)
            results = data.get("results", [])
            if not results:
                break
            for row in results:
                yield row

            next_link = (data.get("_links", {}) or {}).get("next")
            if not next_link:
                break
            # follow next; clear params as next link encodes the query
            path = next_link
            params = None

    def fetch_page(self, content_id: str) -> dict:
        # Expand to include storage body, version info, labels, and properties
        return self._get(
            f"/rest/api/content/{content_id}",
            params={
                "expand": "body.storage,version,metadata.labels,metadata.properties,_links,space",
            },
        )

    def cql_since(self, since_iso: str, spaces: Iterable[str], labels: Iterable[str]) -> str:
        conditions: List[str] = ["type=page", f'lastmodified > "{since_iso}"']
        if spaces:
            space_list = ",".join([f'"{s}"' for s in spaces])
            conditions.append(f"space in ({space_list})")
        if labels:
            label_list = ",".join([f'"{l}"' for l in labels])
            conditions.append(f"label in ({label_list})")
        return f"{' AND '.join(conditions)} ORDER BY lastmodified desc"

    def cql_all(self, spaces: Iterable[str], labels: Iterable[str]) -> str:
        conditions: List[str] = ["type=page"]
        if spaces:
            space_list = ",".join([f'"{s}"' for s in spaces])
            conditions.append(f"space in ({space_list})")
        if labels:
            label_list = ",".join([f'"{l}"' for l in labels])
            conditions.append(f"label in ({label_list})")
        return f"{' AND '.join(conditions)} ORDER BY lastmodified desc"

