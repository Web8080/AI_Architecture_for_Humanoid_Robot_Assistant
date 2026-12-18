"""
Title: Grounding Package
Visual Grounding Package

Implements referring expression comprehension for natural language
object references in visual scenes.

Author: Victor Ibhafidon
Date: October 2025
"""

from .visual_grounding import VisualGrounding, GroundingResult, ReferringExpression, SpatialRelation

__all__ = [
    'VisualGrounding',
    'GroundingResult',
    'ReferringExpression', 
    'SpatialRelation'
]
