from setuptools import setup, find_packages
setup(
    name="stress-testing-toolkit",
    version="1.0.0",
    packages=find_packages(),
    install_requires=["numpy", "pandas", "scipy", "matplotlib"],
    python_requires=">=3.10",
)
