"""Legacy setuptools entry point for editable installs."""
from setuptools import find_packages, setup

setup(
    name="apple-silicon-media-arbiter",
    version="0.1.0",
    package_dir={"": "src"},
    packages=find_packages("src"),
    entry_points={
        "console_scripts": [
            "asma-arbiter=apple_silicon_media_arbiter.arbiter:main",
            "asma-watchdog=apple_silicon_media_arbiter.watchdog:main",
            "asma-switch=apple_silicon_media_arbiter.switcher:main",
        ]
    },
)
