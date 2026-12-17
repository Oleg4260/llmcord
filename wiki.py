"""Optional DokuWiki integration: all wiki pages get added to the system prompt."""

import asyncio
import logging
from typing import Any, Optional

import httpx

Page = dict[str, str] # {"id": ..., "content": ...}

PARALLEL_DOWNLOADS = 10
PAGE_ATTEMPTS = 3
REQUEST_TIMEOUT = 30.0


class Wiki:
    """Pages of a DokuWiki, loaded in the background. Config keys (all optional): use_wiki, wiki_url, wiki_token."""

    def __init__(self) -> None:
        self.pages: list[Page] = []
        self.ready = asyncio.Event() # Cleared while pages are loading
        self._refresh_task: Optional[asyncio.Task] = None
        self._refresh_pending = False
        self._url: Optional[str] = None
        self._token: Optional[str] = None

    @staticmethod
    def enabled(config: dict[str, Any]) -> bool:
        return bool(config.get("use_wiki", False))

    def request_refresh(self, config: dict[str, Any]) -> None:
        self._url, self._token = config.get("wiki_url"), config.get("wiki_token")
        self._refresh_pending = True
        self.ready.clear()
        if self._refresh_task is None or self._refresh_task.done():
            self._refresh_task = asyncio.create_task(self._refresh_loop())

    async def get_pages(self, config: dict[str, Any]) -> list[Page]:
        if not self.enabled(config):
            return []
        if self._refresh_task is None: # use_wiki was enabled after startup
            self.request_refresh(config)
        if not self.ready.is_set():
            logging.info("Waiting for the wiki to finish loading...")
        await self.ready.wait()
        return self.pages

    async def _refresh_loop(self) -> None:
        try:
            # Refreshes requested during a download cause one more download after it
            while self._refresh_pending:
                self._refresh_pending = False
                await self._load()
        finally:
            self.ready.set() # Also on failure, so nothing waits forever

    async def _load(self) -> None:
        if not self._url or not self._token:
            logging.error("use_wiki is enabled, but wiki_url or wiki_token is missing in the config.")
            return
        try:
            self.pages = await self._download_all_pages(self._url, self._token)
            logging.info(f"Wiki fetched successfully, {len(self.pages)} pages loaded.")
        except Exception as e:
            logging.error(f"Could not fetch wiki pages, keeping the {len(self.pages)} pages loaded before: {e}")

    @staticmethod
    async def _download_all_pages(base_url: str, token: str) -> list[Page]:
        # Pages that fail to download are skipped, but a failed page list raises
        endpoint = f"{base_url.rstrip('/')}/lib/exe/jsonrpc.php"
        headers = {"Authorization": f"Bearer {token}"}
        limit = asyncio.Semaphore(PARALLEL_DOWNLOADS)

        async with httpx.AsyncClient(headers=headers, timeout=REQUEST_TIMEOUT) as client:
            async def rpc_call(method: str, params: list) -> Any:
                async with limit:
                    resp = await client.post(endpoint, json={"jsonrpc": "2.0", "method": method, "params": params, "id": 1})
                resp.raise_for_status()
                data = resp.json()
                if data.get("error"):
                    raise ValueError(f"JSON-RPC error: {data['error']}")
                return data.get("result")

            async def download_page(page_id: str) -> Optional[Page]:
                for attempt in range(PAGE_ATTEMPTS):
                    try:
                        content = await rpc_call("wiki.getPage", [page_id])
                        return {"id": page_id, "content": content} if content else None
                    except Exception as e:
                        if attempt == PAGE_ATTEMPTS - 1:
                            logging.warning(f"Could not download wiki page {page_id}: {e}")
                        else:
                            await asyncio.sleep(1)
                return None

            page_list = await rpc_call("dokuwiki.getPagelist", ["", {"depth": 0, "hash": False}])
            if not isinstance(page_list, list):
                raise ValueError(f"Unexpected page list from the wiki: {page_list!r}")

            page_ids = [p["id"] for p in page_list if isinstance(p, dict) and p.get("id")]
            pages = await asyncio.gather(*(download_page(page_id) for page_id in page_ids))
            return [page for page in pages if page]
