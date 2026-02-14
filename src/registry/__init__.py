"""
Registry module - YAML-driven configuration for evals and completion functions.

The OpenAI Evals registry system maps string names to Python classes and their
constructor arguments. It resolves eval specs, completion function specs, and
supports alias chains for convenient naming.
"""
