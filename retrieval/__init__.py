"""Retrieval package. Loads keys from a local .env (gitignored) if present; real env vars win."""
from dotenv import load_dotenv

load_dotenv(override=False)
