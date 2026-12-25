"""Create .env with random database passwords. Never overwrites an existing file."""
import secrets
from pathlib import Path

path = Path(__file__).parent.parent / ".env"
names = ["ADMIN_PASSWORD", "AGENT_PASSWORD", "APP_PASSWORD"]
try:
    with path.open("x") as file:
        path.chmod(0o600)
        file.writelines(f"{name}={secrets.token_hex(16)}\n" for name in names)
    print("Created .env")
except FileExistsError:
    print(".env already exists, nothing changed")
