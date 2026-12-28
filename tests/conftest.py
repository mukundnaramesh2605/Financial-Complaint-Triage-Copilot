"""Runs before any test imports the ML libraries."""

from src.config import use_one_thread_on_mac

use_one_thread_on_mac()
