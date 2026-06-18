"""Wrapper class for LakeFS client."""

import os

import lakefs_client
from dotenv import load_dotenv
from lakefs_client.client import LakeFSClient
from lakefs_client.models import BranchCreation, CommitCreation

load_dotenv()


class LakeFSWrapper:
    """LakeFS wrapper class."""

    def __init__(self, host=None, access_key=None, secret_key=None):
        """Initialize the LakeFSWrapper with LakeFS credentials."""
        self.host = host or os.getenv("LAKEFS_ENDPOINT")
        self.access_key = access_key or os.getenv("LAKEFS_ACCESS_KEY_ID")
        self.secret_key = secret_key or os.getenv("LAKEFS_SECRET_ACCESS_KEY")

        if not all([self.host, self.access_key, self.secret_key]):
            raise ValueError("LakeFS credentials not fully configured.")
        self.configuration = lakefs_client.Configuration()
        self.configuration.host = self.host
        self.configuration.username = self.access_key
        self.configuration.password = self.secret_key
        self.client = LakeFSClient(self.configuration)

    def list_files(self, repo, branch, prefix=""):
        """List all files in the given branch."""
        return self.client.objects.list_objects(
            repository=repo, ref=branch, prefix=prefix
        )

    def read_file(self, repo, branch, path):
        """Read a file from the given branch."""
        return self.client.objects.get_object(
            repository=repo, ref=branch, path=path
        ).read()

    def upload_file(self, repo, branch, path, content):
        """Upload a file to the given branch."""
        return self.client.objects.upload_object(
            repository=repo, branch=branch, path=path, content=content
        )

    def commit(self, repo, branch, message, metadata=None):
        """Commit the changes in the given branch."""
        commit_body = CommitCreation(message=message, metadata=metadata or {})
        return self.client.commits.commit(
            repository=repo, branch=branch, commit_creation=commit_body
        )

    def create_branch(self, repo, branch_name, source_branch="main"):
        """Create a new branch in the given repository."""
        body = BranchCreation(name=branch_name, source=source_branch)
        return self.client.branches.create_branch(
            repository=repo, branch_creation=body
        )

    def has_uncommitted_changes(self, repo, branch):
        """Check if there are any uncommitted changes in the given branch."""
        diff = self.client.branches.diff_branch(repository=repo, branch=branch)
        return len(diff.results) > 0


fs_cli = LakeFSWrapper()
