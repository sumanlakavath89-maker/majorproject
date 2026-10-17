"""
=============================================================================
Phase 3: Vision Transformer (ViT) Package
Project: Deepfake Image and Video Detection Using Fourier Transform and ViT
Department: Electronics and Communication Engineering (ECE)
=============================================================================

Exports:
  - Architecture constants: DEFAULT_IMAGE_SIZE, PATCH_SIZE, EMBEDDING_DIM, NUM_PATCHES, GRID_SIZE
  - Feature extraction: ViTEmbeddingResult, ViTFeatureExtractor, get_default_vit_transform
  - Feature storage & mapping: save_single_embedding, load_single_embedding,
                               save_aggregated_embeddings, build_cross_modal_mapping
  - Visualizations: save_spatial_heatmap_figure, save_embedding_comparison_chart
  - High-level pipeline: run_vit_pipeline
"""

from vit.vit_extractor import (
    DEFAULT_IMAGE_SIZE,
    EMBEDDING_DIM,
    GRID_SIZE,
    NUM_PATCHES,
    PATCH_SIZE,
    ViTEmbeddingResult,
    ViTFeatureExtractor,
    get_default_vit_transform,
)
from vit.vit_storage import (
    build_cross_modal_mapping,
    load_single_embedding,
    save_aggregated_embeddings,
    save_single_embedding,
)
from vit.vit_visualization import (
    save_embedding_comparison_chart,
    save_spatial_heatmap_figure,
)
from vit.vit_pipeline import run_vit_pipeline

__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "PATCH_SIZE",
    "EMBEDDING_DIM",
    "NUM_PATCHES",
    "GRID_SIZE",
    "ViTEmbeddingResult",
    "ViTFeatureExtractor",
    "get_default_vit_transform",
    "save_single_embedding",
    "load_single_embedding",
    "save_aggregated_embeddings",
    "build_cross_modal_mapping",
    "save_spatial_heatmap_figure",
    "save_embedding_comparison_chart",
    "run_vit_pipeline",
]
