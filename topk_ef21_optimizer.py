import torch
import numpy as np
import logging
from typing import Dict, Any, Tuple, Optional

class TopKEF21Optimizer:
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.topk_ratio = config.get('topk_ratio', 0.1)
        self.disable_ef21 = config.get('disable_ef21', False)
        self.last_compressed = {}
        
        ef21_status = "disabled" if self.disable_ef21 else "enabled"
        logging.info(f"Top-k+EF21 optimizer: Top-k ratio {self.topk_ratio*100:.0f}%, EF21 {ef21_status}")
    
    def compress_gradients(self, gradients: Dict[str, torch.Tensor], user_id: int, round_id: int) -> Dict[str, Any]:
        compressed_gradients = {}

        for param_name, grad_tensor in gradients.items():
            if param_name == 'embedding_item.weight':
                topk_result = self._topk_compress_embeddings(
                    grad_tensor, self.topk_ratio, user_id, param_name, round_id
                )
                
                compressed_gradients['embedding_item.weight'] = topk_result['compressed_embeddings']
                compressed_gradients['topk_indices'] = topk_result['topk_indices']
                compressed_gradients['original_shape'] = topk_result['original_shape']
            else:
                compressed_gradients[param_name] = grad_tensor.clone()
        
        return compressed_gradients
    
    def _prepare_ef21_target(self, embeddings: torch.Tensor, user_id: int, 
                           param_name: str, use_ef21: bool) -> torch.Tensor:
        if user_id not in self.last_compressed:
            self.last_compressed[user_id] = {}
            
        if param_name not in self.last_compressed[user_id]:
            self.last_compressed[user_id][param_name] = torch.zeros_like(embeddings)
            return embeddings
        
        last_shape = self.last_compressed[user_id][param_name].shape
        current_shape = embeddings.shape
        
        if last_shape == current_shape:
            if use_ef21:
                return embeddings - self.last_compressed[user_id][param_name]
            else:
                return embeddings
        else:
            self.last_compressed[user_id][param_name] = torch.zeros_like(embeddings)
            return embeddings
    
    def _topk_compress_embeddings(self, embeddings: torch.Tensor, k_ratio: float, 
                                 user_id: int, param_name: str, round_id: int) -> Dict[str, Any]:
        use_ef21 = not self.disable_ef21
        
        if user_id not in self.last_compressed:
            self.last_compressed[user_id] = {}
        
        total_items = embeddings.shape[0]
        
        target_for_compression = self._prepare_ef21_target(
            embeddings, user_id, param_name, use_ef21
        )
        
        k = max(1, int(total_items * k_ratio))
        importance_scores = torch.norm(target_for_compression, dim=1)
        _, topk_indices = torch.topk(importance_scores, k)
        
        mask = torch.zeros_like(importance_scores, dtype=torch.bool)
        mask[topk_indices] = True
        
        compressed_target = torch.zeros_like(target_for_compression)
        compressed_target[mask] = target_for_compression[mask]
        
        if use_ef21:
            self.last_compressed[user_id][param_name] = (
                self.last_compressed[user_id][param_name] + compressed_target
            )
        else:
            self.last_compressed[user_id][param_name] = compressed_target
        
        topk_embeddings = self.last_compressed[user_id][param_name][topk_indices]
        topk_indices_list = topk_indices.cpu().tolist()
        
                          
        return {
            'compressed_embeddings': topk_embeddings,
            'topk_indices': topk_indices_list,
            'original_shape': embeddings.shape
        } 