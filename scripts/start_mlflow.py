import os
import sys
import subprocess

from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy.engine import URL


# Define the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Define the environment file path
ENV_PATH = PROJECT_ROOT / ".env"

# Validate the environment file
if not ENV_PATH.is_file():
    raise FileNotFoundError(
        f"Environment file not found: {ENV_PATH}"
    )

# Load environment variables
load_dotenv(dotenv_path=ENV_PATH)

DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
print("Environment configuration loaded.")

# Build the database configuration
db_config = {
    "host": DB_HOST,
    "port": DB_PORT,
    "dbname": DB_NAME,
    "user": DB_USER,
    "password": DB_PASSWORD
}

# Validate the database configuration
for key, value in db_config.items():
    if not value:
        raise ValueError(
            f"Database {key} is missing."
        )

# Convert the port to an integer
db_config["port"] = int(db_config["port"])

print("Database configuration is valid.")

# Build the PostgreSQL connection URL
backend_store_url = URL.create(
    drivername="postgresql+psycopg2",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=db_config["port"],
    database=DB_NAME
)

# Serialize the connection URL
backend_store_uri = backend_store_url.render_as_string(
    hide_password=False
)

print("Backend store URI configured.")
# Define the artifact store directory
ARTIFACTS_DIR = PROJECT_ROOT / "mlartifacts"

# Create the artifact store directory
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Copy the current environment variables
server_env = os.environ.copy()
# Configure the MLflow backend store
server_env["MLFLOW_BACKEND_STORE_URI"] = backend_store_uri

print("MLflow server configuration is ready.")

# Build the MLflow server command
command = [
    sys.executable,
    "-m",
    "mlflow",
    "server",
    "--host",
    "127.0.0.1",
    "--port",
    "5000",
    "--serve-artifacts",
    "--artifacts-destination",
    str(ARTIFACTS_DIR)
]

print("Starting MLflow Tracking Server...")
print("MLflow UI: http://127.0.0.1:5000")

# Start the MLflow Tracking Server
subprocess.run(
    args=command,
    env=server_env,
    cwd=PROJECT_ROOT,
    check=True
)