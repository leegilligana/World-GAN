import os
import sys
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import umap
from loguru import logger
from thefuzz import process
import matplotlib.pyplot as plt

# Resolve paths dynamically relative to base directory
base_dir = os.path.dirname(os.path.abspath(__file__))
block2vec_dir = os.path.join(base_dir, "minecraft", "block2vec")
sys.path.append(block2vec_dir)

from image_annotations_2d import ImageAnnotations2D
from image_annotations_3d import ImageAnnotations3D
from utils import load_pkl, get_tag


class BertEmbeddingVisualizer:
    def __init__(self, texture_dir: str = r"C:\Users\aidan\source\repos\World-GAN\block"):
        self.texture_dir = Path(texture_dir)
        self.textures = {}

    def read_texture(self, block: str) -> np.ndarray:
        if block not in self.textures and block != "air":
            texture_candidates = list(self.texture_dir.glob("*.png"))
            match = process.extractOne(block, texture_candidates)
            
            if match is not None:
                logger.info("Matches {} with {} texture file", block, match[0])
                img = plt.imread(match[0])
                img[0, :] = 0
                img[-1, :] = 0
                img[:, 0] = 0  
                img[:, -1] = 0
                self.textures[block] = img[:16, :16, :4]
                
        if block not in self.textures:
            self.textures[block] = np.ones(shape=[16, 16, 3])
            
        return self.textures[block]

    def _compute_cluster_averages(self, keys, embeddings, aliases_dict):
        categories = ['air', 'tree', 'ground', 'water', 'decor']
        avg_embeddings = []
        avg_labels = []
        
        for cat in categories:
            cat_vectors = []
            for k, vec in zip(keys, embeddings):
                if get_tag(k, aliases_dict) == cat:
                    cat_vectors.append(vec)
            
            if cat_vectors:
                avg_embeddings.append(np.mean(cat_vectors, axis=0))
                avg_labels.append(f"AVERAGE: {cat.upper()}")
                
        return avg_embeddings, avg_labels

    def plot_embeddings_2d(self, embedding_dict: Dict[str, torch.Tensor], output_path: str, aliases_dict: dict):
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111)
        
        keys = list(embedding_dict.keys())
        legend = [label.replace("minecraft:", "") for label in keys]
        texture_imgs = [self.read_texture(block) for block in legend]
        embeddings = torch.stack(list(embedding_dict.values())).cpu().numpy()
        
        avg_embeddings, avg_labels = self._compute_cluster_averages(keys, embeddings, aliases_dict)
        
        if avg_embeddings:
            all_embeddings = np.vstack([embeddings, np.array(avg_embeddings)])
        else:
            all_embeddings = embeddings

        if all_embeddings.shape[-1] != 2:
            all_projected = umap.UMAP(n_neighbors=5, min_dist=0.3, n_components=2).fit_transform(all_embeddings)
        else:
            all_projected = all_embeddings
            
        num_tokens = len(embeddings)
        tokens_2d = all_projected[:num_tokens]
        avgs_2d = all_projected[num_tokens:]
        
        final_coords = tokens_2d
        final_textures = texture_imgs
        final_legend = legend
        
        if len(avgs_2d) > 0:
            final_coords = np.concatenate([tokens_2d, avgs_2d], axis=0)
            final_textures += [np.zeros((16, 16, 4)) for _ in avg_labels]
            final_legend += avg_labels

        for embedding in final_coords:
            ax.scatter(*embedding, alpha=0)
            
        _ = ImageAnnotations2D(final_coords, final_textures, final_legend, ax)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, "scatter_2d.png"), dpi=300)
        plt.close("all")
        logger.info("Saved 2D anchor cluster scatter plot to {}", output_path)

    def plot_embeddings_3d(self, embedding_dict: Dict[str, torch.Tensor], output_path: str, aliases_dict: dict):
        fig = plt.figure(figsize=(12, 12))
        ax = fig.add_subplot(111, projection="3d")
        
        keys = list(embedding_dict.keys())
        legend = [label.replace("minecraft:", "") for label in keys]
        texture_imgs = [self.read_texture(block) for block in legend]
        embeddings = torch.stack(list(embedding_dict.values())).cpu().numpy()
        
        avg_embeddings, avg_labels = self._compute_cluster_averages(keys, embeddings, aliases_dict)
        
        if avg_embeddings:
            all_embeddings = np.vstack([embeddings, np.array(avg_embeddings)])
        else:
            all_embeddings = embeddings

        if all_embeddings.shape[-1] != 3:
            all_projected = umap.UMAP(n_neighbors=5, min_dist=0.3, n_components=3).fit_transform(all_embeddings)
        else:
            all_projected = all_embeddings
            
        num_tokens = len(embeddings)
        tokens_3d = all_projected[:num_tokens]
        avgs_3d = all_projected[num_tokens:]
        
        final_coords = tokens_3d
        final_textures = texture_imgs
        final_legend = legend
        
        if len(avgs_3d) > 0:
            final_coords = np.concatenate([tokens_3d, avgs_3d], axis=0)
            final_textures += [np.zeros((16, 16, 4)) for _ in avg_labels]
            final_legend += avg_labels
            
        for embedding in final_coords:
            ax.scatter(*embedding, alpha=0)
            
        _ = ImageAnnotations3D(final_coords, final_textures, final_legend, ax, fig)
        plt.tight_layout()
        plt.savefig(os.path.join(output_path, "scatter_3d.png"), dpi=300)
        plt.close("all")
        logger.info("Saved 3D anchor cluster scatter plot to {}", output_path)

    def plot_all(self, embedding_dict: Dict[str, torch.Tensor], output_path: str, aliases_dict: dict):
        self.plot_embeddings_2d(embedding_dict, output_path, aliases_dict)
        self.plot_embeddings_3d(embedding_dict, output_path, aliases_dict)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        logger.error("Usage: python plot_bert_visualizations.py <path_to_embeddings_directory>")
        sys.exit(1)

    representations_dir = sys.argv[1]
    
    logger.info("Loading BERT representations from: {}", representations_dir)
    representations = load_pkl("natural_representations", representations_dir)
    
    try:
        aliases_dict = load_pkl("aliases", representations_dir)
    except Exception:
        fallback_path = representations_dir.replace("bert_embeddings", "block2vec")
        logger.info("aliases.pkl not found in target dir, falling back to: {}", fallback_path)
        aliases_dict = load_pkl("aliases", fallback_path)
        
    visualizer = BertEmbeddingVisualizer()
    visualizer.plot_all(representations, representations_dir, aliases_dict)