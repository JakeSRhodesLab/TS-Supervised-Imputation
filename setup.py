#!/usr/bin/env python3
"""
Setup script for TS-Supervised-Imputation package.
"""

from setuptools import setup, find_packages
import os

# Read the README file for long description
def read_readme():
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    if os.path.exists(readme_path):
        with open(readme_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "Label-Guided Imputation via Forest-Based Proximities for Improved Time Series Classification"

# Define the package requirements based on Demo.ipynb dependencies
install_requires = [
    'numpy>=1.20.0',
    'pandas>=1.5.0',
    'scikit-learn>=1.2.0',
    'scipy>=1.10.0',
    'matplotlib>=3.5.0',
    'aeon>=0.6.0',  # For time series datasets and models
    'tslearn>=0.6.0',  # For DTW distance metrics
    'statsmodels>=0.14.0',  # For STL decomposition
    'ot>=0.9.0',  # For optimal transport (sliced_wasserstein_distance)
    'jupyter>=1.0.0',  # For running the notebook
]

# Optional dependencies for enhanced functionality
extras_require = {
    'dev': [
        'pytest>=7.0.0',
        'pytest-cov>=4.0.0',
        'black>=22.0.0',
        'flake8>=5.0.0',
    ],
    'docs': [
        'sphinx>=5.0.0',
        'sphinx-rtd-theme>=1.0.0',
    ],
}

setup(
    name="ts-supervised-imputation",
    version="0.1.0",
    author="TS-Supervised-Imputation Team",
    author_email="",
    description="Label-Guided Imputation via Forest-Based Proximities for Improved Time Series Classification",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/TS-Supervised-Imputation",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=install_requires,
    extras_require=extras_require,
    include_package_data=True,
    zip_safe=False,
    keywords="time-series, imputation, machine-learning, classification, missing-data",
    project_urls={
        "Bug Reports": "https://github.com/your-username/TS-Supervised-Imputation/issues",
        "Source": "https://github.com/your-username/TS-Supervised-Imputation",
        "Documentation": "https://ts-supervised-imputation.readthedocs.io/",
    },
)
