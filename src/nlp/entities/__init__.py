"""
Title: Entities Package
Author: Victor Ibhafidon
Entity Extraction Module
Provides multi-tier entity extraction with automatic fallback
"""

from .extractor import EntityExtractor, Entity, EntityType

__all__ = ['EntityExtractor', 'Entity', 'EntityType']

