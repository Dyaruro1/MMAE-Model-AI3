"""
Setup script for the MMAE package.
"""

from setuptools import setup, find_packages

setup(
    name='mmae',
    version='1.0.0',
    description='Multimodal Autoencoder for LWIR Atmospheric Compensation',
    author='Implementation of Westing et al. (2021)',
    packages=find_packages(),
    python_requires='>=3.8',
    install_requires=[
        'torch>=1.9.0',
        'numpy>=1.19.0',
        'scipy>=1.5.0',
        'scikit-learn>=0.24.0',
        'matplotlib>=3.3.0',
        'pyyaml>=5.4.0',
    ],
    entry_points={
        'console_scripts': [
            'mmae-train=main:main',
        ],
    },
)