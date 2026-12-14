"""Shared test setup."""
import os

# The API reads its region from the Lambda environment (AWS_REGION), and no region is hard-coded anywhere: give the tests a
# placeholder one. Nothing in the offline suite calls AWS.
os.environ.setdefault("AWS_REGION", "test-region-1")
