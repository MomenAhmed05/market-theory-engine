"""The list of repeated checks stays off in tests, so a test never writes into the folder of the user."""
import os

os.environ["MTE_CHECKS"] = "off"
