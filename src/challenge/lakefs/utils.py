"""Utilities for interacting with lakeFS (uploading objects and committing branches)."""

import os

from dotenv import load_dotenv, find_dotenv
from lakefs_spec import LakeFSFileSystem
from lakefs.client import Client


# load_dotenv(find_dotenv())


def get_lakefs_config() -> dict:
    """
    Read lakeFS configuration from environment variables.
    """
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


def upload_file_to_lakefs(
    local_file_path: str,
    lakefs_object_path: str,
) -> str:
    """
    Upload one local file to lakeFS.
    """

    config = get_lakefs_config()

    fs = LakeFSFileSystem(
        host=config["endpoint"],
        username=config["access_key_id"],
        password=config["secret_access_key"],
    )

    lakefs_uri = (
        f"lakefs://{config['repo']}/"
        f"{config['branch']}/"
        f"{lakefs_object_path}"
    )

    with open(local_file_path, "rb") as local_file:
        with fs.open(lakefs_uri, "wb") as lakefs_file:
            for chunk in iter(lambda: local_file.read(1024 * 1024), b""):
                lakefs_file.write(chunk)

    return lakefs_uri


def commit_lakefs_branch(message: str, metadata: dict | None = None) -> str:
    """
    Commit current changes on the configured lakeFS branch.

    Returns the commit ID.
    """

    config = get_lakefs_config()

    client = Client(
        host=config["endpoint"],
        username=config["access_key_id"],
        password=config["secret_access_key"],
    )

    repo = client.repository(config["repo"])
    branch = repo.branch(config["branch"])

    commit = branch.commit(
        message=message,
        metadata=metadata or {},
    )

    return commit.id


def upload_and_commit_file(
    local_file_path: str,
    lakefs_object_path: str,
    commit_message: str,
    commit_metadata: dict | None = None,
) -> dict:
    """
    Upload a local file to lakeFS and commit the target branch.
    """

    lakefs_uri = upload_file_to_lakefs(
        local_file_path=local_file_path,
        lakefs_object_path=lakefs_object_path,
    )

    commit_id = commit_lakefs_branch(
        message=commit_message,
        metadata=commit_metadata,
    )

    return {
        "lakefs_uri": lakefs_uri,
        "commit_id": commit_id,
    }