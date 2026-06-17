"""Utilities for interacting with lakeFS.

(uploading objects and committing branches).
"""

import os
import lakefs_module

from lakefs.client import Client
from dotenv import find_dotenv, load_dotenv
from lakefs_spec import LakeFSFileSystem
from lakefs.exceptions import BadRequestException


def get_lakefs_config() -> dict:
    """Read lakeFS configuration from environment variables."""
    load_dotenv(find_dotenv())

    config = {
        "endpoint": os.getenv("LAKEFS_ENDPOINT"),
        "access_key_id": os.getenv("LAKEFS_ACCESS_KEY_ID"),
        "secret_access_key": os.getenv("LAKEFS_SECRET_ACCESS_KEY"),
        "repo": os.getenv("LAKEFS_REPO"),
        "branch": os.getenv("LAKEFS_BRANCH"),
    }

    missing = [key for key, value in config.items() if not value]

    if missing:
        raise ValueError(f"Missing lakeFS environment variables: {missing}")

    return config


def commit_lakefs_branch(message: str, metadata: dict | None = None) -> str | None:
    """Commit current changes on the configured lakeFS branch.

    Returns the commit ID.
    """
    config = get_lakefs_config()

    client = Client(
        host=config["endpoint"],
        username=config["access_key_id"],
        password=config["secret_access_key"],
    )

    try:
        commit = (
            lakefs_module.Repository(config["repo"], client=client)
            .branch(config["branch"])
            .commit(message, metadata=metadata or {})
        )

        return commit.id

    except BadRequestException as error:
        if "no changes" in str(error).lower():
            return None
        raise

