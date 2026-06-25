"""Utilities for interacting with lakeFS.

(uploading objects and committing branches).
"""

import os

import lakefs
from dotenv import find_dotenv, load_dotenv
from lakefs.client import Client
from lakefs.exceptions import BadRequestException

_cached_client = None

def get_lakefs_client() -> Client:
    global _cached_client
    if _cached_client is None:
        config = get_lakefs_config()
        _cached_client = Client(
            host=config["endpoint"],
            username=config["access_key_id"],
            password=config["secret_access_key"],
        )
    return _cached_client


def get_lakefs_config() -> dict:
    """Read lakeFS configuration from environment variables."""
    load_dotenv(find_dotenv())

    source_branch = os.getenv("LAKEFS_SOURCE_BRANCH", "main")
    champion_branch = os.getenv("LAKEFS_CHAMPION_BRANCH", "dev")

    config = {
        "endpoint": os.getenv("LAKEFS_ENDPOINT"),
        "access_key_id": os.getenv("LAKEFS_ACCESS_KEY_ID"),
        "secret_access_key": os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
        "repo": os.getenv("LAKEFS_REPO"),
        "branch": source_branch,
        "source_branch": source_branch,
        "champion_branch": champion_branch,
        "registered_model_prefix": os.getenv("REGISTERED_MODEL_PREFIX"),
    }

    missing = [key for key, value in config.items() if not value]

    if missing:
        raise ValueError(f"Missing lakeFS environment variables: {missing}")

    return config


def ensure_lakefs_branch(branch: str, source_branch: str | None = None) -> None:
    """Ensure a lakeFS branch exists, creating it from a source if not."""
    config = get_lakefs_config()
    client = get_lakefs_client()
    if source_branch is None:
        source_branch = config["source_branch"]

    repo = lakefs.Repository(config["repo"], client=client)
    try:
        # Check if the branch exists by trying to get its head commit
        repo.branch(branch).head
    except Exception:
        # If it fails, assume the branch does not exist and create it
        repo.branch(branch).create(source_reference=source_branch)


def commit_lakefs_branch(
    message: str, metadata: dict | None = None, branch: str | None = None
) -> str | None:
    """Commit current changes on the configured or specified lakeFS branch.

    Returns the commit ID.
    """
    config = get_lakefs_config()
    target_branch = branch or config["branch"]

    client = get_lakefs_client()

    try:
        commit = (
            lakefs.Repository(config["repo"], client=client)
            .branch(target_branch)
            .commit(message, metadata=metadata or {})
        )

        return commit.id

    except BadRequestException as error:
        if "no changes" in str(error).lower():
            return None
        raise


def get_lakefs_branch_head(branch: str | None = None) -> str | None:
    """Get the head commit ID of the specified lakeFS branch."""
    config = get_lakefs_config()
    target_branch = branch or config["branch"]

    client = get_lakefs_client()

    try:
        commit = (
            lakefs.Repository(config["repo"], client=client)
            .branch(target_branch)
            .head
        )
        return commit.id
    except Exception:
        return None
