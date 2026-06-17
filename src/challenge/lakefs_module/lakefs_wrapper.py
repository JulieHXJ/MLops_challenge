import lakefs_client
from lakefs_client.client import LakeFSClient
from lakefs_client.models import BranchCreation, CommitCreation
import os 
from dotenv import load_dotenv

load_dotenv()

class LakeFSWrapper:
    def __init__(self, host=None, access_key=None, secret_key=None):
        self.host = host or os.getenv("LAKEFS_ENDPOINT")
        self.access_key = access_key or os.getenv("LAKEFS_ACCESS_KEY_ID")
        self.secret_key = secret_key or os.getenv("LAKEFS_SECRET_ACCESS_KEY")

        if not all([self.host, self.access_key, self.secret_key]):
            raise ValueError("LakeFS credentials not fully configured.")
        configuration = lakefs_client.Configuration()
        configuration.host = self.host
        configuration.username = self.access_key
        configuration.password = self.secret_key
        self.client = LakeFSClient(configuration)

    def list_files(self, repo, branch, prefix=""):
        return self.client.objects.list_objects(repository=repo, ref=branch, prefix=prefix)

    def read_file(self, repo, branch, path):
        return self.client.objects.get_object(repository=repo, ref=branch, path=path).read()

    def upload_file(self, repo, branch, path, content):
        return self.client.objects.upload_object(repository=repo, branch=branch, path=path, content=content)

    def commit(self, repo, branch, message, metadata=None):
        commit_body = CommitCreation(message=message, metadata=metadata or {})
        return self.client.commits.commit(repository=repo, branch=branch, commit_creation=commit_body)

    def create_branch(self, repo, branch_name, source_branch="main"):
        body = BranchCreation(name=branch_name, source=source_branch)
        return self.client.branches.create_branch(repository=repo, branch_creation=body)

    def has_uncommitted_changes(self, repo, branch):
        diff = self.client.branches.diff_branch(repository=repo, branch=branch)
        return len(diff.results) > 0


fs_cli = LakeFSWrapper()
