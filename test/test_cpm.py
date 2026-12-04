"""
Tests for `cpm` module.
"""

import re
import subprocess
import sys

import pytest
import cpm


class TestCompact(object):

    @classmethod
    def setup_class(cls):
        pass

    def test_metadata(self):
        assert hasattr(
            cpm, "__version__"
        ), "Module does not have a __version__ attribute"
        assert hasattr(
            cpm, "__author__"
        ), "Module does not have an __author__ attribute"
        assert hasattr(
            cpm, "__license__"
        ), "Module does not have a __license__ attribute"

    def test_version_format(self):
        version = cpm.__version__
        assert isinstance(version, str), "Version is not a string"
        assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", version), "Version format is incorrect"

    def test_author_format(self):
        author = cpm.__author__
        assert isinstance(author, str), "Author is not a string"
        assert len(author) > 0, "Author string is empty"

    def test_license_format(self):
        license = cpm.__license__
        assert isinstance(license, str), "License is not a string"
        assert len(license) > 0, "License string is empty"

    @classmethod
    def teardown_class(cls):
        pass


@pytest.mark.parametrize(
    "submodule",
    [
        "cpm.utils.metad",
        "cpm.utils.metai",
        "cpm.applications.signal_detection",
        "cpm.applications.metainformation_theoretic",
    ],
)
def test_submodule_reachable_after_import_cpm(submodule):
    # A fresh interpreter: in this one, any test that imported the submodule
    # directly has already attached it to its package.
    result = subprocess.run(
        [sys.executable, "-c", f"import cpm; {submodule}"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


if __name__ == "__main__":
    pytest.main()
