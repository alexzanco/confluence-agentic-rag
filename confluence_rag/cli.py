from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Optional

import typer
from sqlalchemy import text

import json
from .agent import answer_query
from .chunking import html_to_sections
from .config import get_settings
from .confluence_client import ConfluenceClient
from .db import session_scope, get_engine
from .embedding import embed_texts


app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command("serve:ui")
def serve_ui(port: int = 8501):
    """Run the Streamlit prototype UI."""
    import subprocess
    import sys

    # Run by file path for compatibility
    subprocess.run([sys.executable, "-m", "streamlit", "run", "confluence_rag/ui_app.py", "--server.port", str(port)])


def upsert_page_and_sections(page: dict):
    with session_scope() as s:
        pid = page["id"]
        title = page.get("title", "Untitled")
        space_key = page.get("space", {}).get("key", "")
        version = page.get("version", {}).get("number", 1)
        last_modified = page.get("version", {}).get("when") or page.get("history", {}).get("lastUpdated", {}).get("when")
        if last_modified:
            last_modified = datetime.fromisoformat(last_modified.replace("Z", "+00:00"))
        else:
            last_modified = datetime.now(timezone.utc)
        links = page.get("_links", {})
        base = links.get("base") or get_settings().confluence_base_url
        webui = links.get("webui") or f"/pages/{pid}"
        url = f"{base}{webui}"

        labels = page.get("metadata", {}).get("labels", {}).get("results", [])
        label_names = [l.get("name") for l in labels if l.get("name")]
        properties = page.get("metadata", {}).get("properties") or {}

        labels_json = json.dumps(label_names) if label_names is not None else None
        tags_json = None
        topics_json = None
        properties_json = json.dumps(properties) if properties else None

        s.execute(
            text(
                """
                INSERT INTO pages(page_id, space, title, url, version, last_modified, labels, tags, topics, properties)
                VALUES (
                  :page_id,
                  :space,
                  :title,
                  :url,
                  :version,
                  :last_modified,
                  CAST(:labels AS jsonb),
                  CAST(:tags AS jsonb),
                  CAST(:topics AS jsonb),
                  CAST(:properties AS jsonb)
                )
                ON CONFLICT (page_id) DO UPDATE SET
                  space = EXCLUDED.space,
                  title = EXCLUDED.title,
                  url = EXCLUDED.url,
                  version = EXCLUDED.version,
                  last_modified = EXCLUDED.last_modified,
                  labels = EXCLUDED.labels,
                  properties = EXCLUDED.properties
                """
            ),
            {
                "page_id": pid,
                "space": space_key,
                "title": title,
                "url": url,
                "version": version,
                "last_modified": last_modified,
                "labels": labels_json,
                "tags": tags_json,
                "topics": topics_json,
                "properties": properties_json,
            },
        )

        storage_html = page.get("body", {}).get("storage", {}).get("value", "")
        sections = html_to_sections(storage_html)
        texts = [sec.text for sec in sections]
        embeddings = embed_texts(texts) if texts else []

        for sec, emb in zip(sections, embeddings):
            sid = uuid.uuid5(uuid.NAMESPACE_URL, f"{pid}#{sec.anchor}")
            s.execute(
                text(
                    """
                    INSERT INTO sections(id, page_id, anchor, h_level, title, html, text, embedding)
                    VALUES (:id, :page_id, :anchor, :h_level, :title, :html, :text, :embedding)
                    ON CONFLICT (id) DO UPDATE SET
                      page_id = EXCLUDED.page_id,
                      anchor = EXCLUDED.anchor,
                      h_level = EXCLUDED.h_level,
                      title = EXCLUDED.title,
                      html = EXCLUDED.html,
                      text = EXCLUDED.text,
                      embedding = EXCLUDED.embedding
                    """
                ),
                {
                    "id": str(sid),
                    "page_id": pid,
                    "anchor": sec.anchor,
                    "h_level": sec.h_level,
                    "title": sec.title,
                    "html": sec.html,
                    "text": sec.text,
                    "embedding": emb,
                },
            )


@app.command("sync:all")
def sync_all():
    """Full backfill of pages based on configured spaces/labels."""
    settings = get_settings()
    client = ConfluenceClient()
    cql = client.cql_all(settings.confluence_spaces, settings.confluence_labels)
    count = 0
    for row in client.search_cql(cql):
        pid = row.get("content", {}).get("id") or row.get("id")
        if not pid:
            continue
        # print(f"Syncing page: {pid}")
        page = client.fetch_page(pid)
        upsert_page_and_sections(page)
        count += 1
        if count % 25 == 0:
            typer.echo(f"Synced {count} pages so far… last={pid}")

    typer.echo(f"Completed sync:all, total pages={count}")


@app.command("sync:since")
def sync_since():
    """Delta sync since last_sync_at in sync_state table."""
    settings = get_settings()
    client = ConfluenceClient()
    # read last_sync
    with session_scope() as s:
        row = s.execute(text("SELECT last_sync_at FROM sync_state WHERE id = TRUE")).first()
        last_sync = row[0] if row and row[0] else None

    since_iso = (last_sync or datetime.fromtimestamp(0, tz=timezone.utc)).isoformat()
    cql = client.cql_since(since_iso, settings.confluence_spaces, settings.confluence_labels)
    latest_seen: Optional[datetime] = last_sync

    for row in client.search_cql(cql):
        pid = row.get("content", {}).get("id") or row.get("id")
        if not pid:
            continue
        page = client.fetch_page(pid)
        upsert_page_and_sections(page)
        lm = page.get("version", {}).get("when")
        if lm:
            dt = datetime.fromisoformat(lm.replace("Z", "+00:00"))
            if latest_seen is None or dt > latest_seen:
                latest_seen = dt

    if latest_seen:
        with session_scope() as s:
            s.execute(text("UPDATE sync_state SET last_sync_at = :ts WHERE id = TRUE"), {"ts": latest_seen})
    typer.echo("Completed sync:since")


@app.command("query")
def query_cmd(q: str):
    """CLI query returning JSON Answer model."""
    ans = answer_query(q)
    typer.echo(json.dumps(ans.model_dump(), ensure_ascii=False, indent=2))


@app.command("db:clean")
def db_clean(confirm: bool = typer.Option(False, help="Confirm destructive operation")):
    """Delete all data from pages, sections, and reset sync_state."""
    if not confirm:
        typer.echo("Refusing to clean without --confirm")
        raise typer.Abort()
    with session_scope() as s:
        # Order matters due to FK
        s.execute(text("DELETE FROM sections"))
        s.execute(text("DELETE FROM pages"))
        s.execute(text("UPDATE sync_state SET last_sync_at = NULL WHERE id = TRUE"))
    typer.echo("Database cleaned and sync_state reset")


@app.command("db:migrate")
def db_migrate(migration: str = "db/migrations/001_init.sql"):
    """Apply a SQL migration file to the configured database."""
    from pathlib import Path

    sql = Path(migration).read_text(encoding="utf-8")
    engine = get_engine()
    # Execute entire SQL at once to preserve DO $$ ... $$ blocks
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)
    typer.echo(f"Applied migration: {migration}")


def main():
    app()


if __name__ == "__main__":
    main()

