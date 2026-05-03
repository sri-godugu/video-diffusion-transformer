from setuptools import setup, find_packages

setup(
    name='video-diffusion-transformer',
    version='0.1.0',
    packages=find_packages(),
    python_requires='>=3.10',
    install_requires=[
        'torch>=2.1.0',
        'torchvision>=0.16.0',
        'einops>=0.7.0',
        'diffusers>=0.24.0',
        'transformers>=4.36.0',
    ],
)
