"""List current public Anarres release attachment names (no auth, no downloads)."""
import json
import subprocess

from regression import start

if __name__ == "__main__":
    start()
    page = 1
    while True:
        url = f"https://api.github.com/repos/anarres-organization/anarres/releases?per_page=100&page={page}"
        print("GET", url, flush=True)
        data = subprocess.check_output(["curl", "-qfsSL", "--max-time", "30", "--retry", "2", url])
        releases = json.loads(data)
        print(f"page={page} releases={len(releases)}")
        for release in releases:
            print(release["tag_name"], sorted(asset["name"] for asset in release["assets"]))
        if len(releases) < 100:
            break
        page += 1
