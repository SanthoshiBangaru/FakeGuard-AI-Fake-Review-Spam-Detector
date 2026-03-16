from setuptools import setup, find_packages

setup(
    name="fakeguard",
    version="1.0.0",
    description="AI-based Fake Review & Spam Detector",
    author="FakeGuard",
    packages=find_packages(),
    install_requires=[
        "streamlit>=1.32.0",
        "pandas>=2.0.0",
        "numpy>=1.26.0",
        "scikit-learn>=1.4.0",
        "vaderSentiment>=3.3.2",
    ],
    python_requires=">=3.10",
)