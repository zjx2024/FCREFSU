import os
import warnings
os.environ['OMP_NUM_THREADS'] = '4'

import torch
import copy
import logging
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity


warnings.filterwarnings('ignore', message='KMeans is known to have a memory leak on Windows with MKL')

try:
    from utils import construct_user_relation_graph_via_item, construct_user_relation_graph_via_item_gpu_optimized, select_topk_neighboehood, MP_on_graph, MP_on_graph_gpu_optimized
    GRAPH_UTILS_AVAILABLE = True
except ImportError:
    raise ImportError("Graph aggregation utils must be available")

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def kmeans_gpu_optimized(X, n_clusters, max_iter=100, tol=1e-4, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
                             
    n_samples, n_features = X.shape
    data_size_mb = (n_samples * n_features * 4) / (1024 * 1024)               
    
                                 
    if data_size_mb < 1.0 or n_samples < 100 or not torch.cuda.is_available():
                       
        from sklearn.cluster import KMeans as SKLearnKMeans
        clustering = SKLearnKMeans(n_clusters=n_clusters, random_state=42, 
                                 n_init=10, max_iter=max_iter, tol=tol)
        labels = clustering.fit_predict(X)
        centroids = clustering.cluster_centers_
        return labels, centroids
    
    try:
                  
        if isinstance(X, np.ndarray):
            X_tensor = torch.tensor(X, dtype=torch.float32, device=device)
        else:
            X_tensor = X.to(device)
        
                   
        indices = torch.randperm(n_samples, device=device)[:n_clusters]
        centroids = X_tensor[indices].clone()
        
        prev_centroids = centroids.clone()
        
        for iteration in range(max_iter):
                                                     
            distances = torch.cdist(X_tensor, centroids)
            
                        
            labels = torch.argmin(distances, dim=1)
            
                    
            new_centroids = torch.zeros_like(centroids)
            for k in range(n_clusters):
                mask = (labels == k)
                if mask.sum() > 0:
                    new_centroids[k] = X_tensor[mask].mean(0)
                else:
                                      
                    new_centroids[k] = X_tensor[torch.randint(0, n_samples, (1,), device=device)]
            
                  
            centroid_shift = torch.norm(new_centroids - centroids)
            centroids = new_centroids
            
            if centroid_shift < tol:
                break
        
                                 
        labels_np = labels.cpu().numpy()
        centroids_np = centroids.cpu().numpy()
        
        return labels_np, centroids_np
        
    except Exception as e:
        logging.warning(f"GPU KMeans failed, falling back to CPU: {e}")
                  
        from sklearn.cluster import KMeans as SKLearnKMeans
        clustering = SKLearnKMeans(n_clusters=n_clusters, random_state=42, 
                                 n_init=10, max_iter=max_iter, tol=tol)
        labels = clustering.fit_predict(X)
        centroids = clustering.cluster_centers_
        return labels, centroids

class TopKEF21Clustering:
               
    FAST_INTERACTION_WEIGHT = 0.6
    FAST_EMBEDDING_WEIGHT = 0.4
    STANDARD_FAST_WEIGHT = 0.4
    STANDARD_CUMULATIVE_WEIGHT = 0.3
    STANDARD_DISTRIBUTION_WEIGHT = 0.3
    
              
    DISTRIBUTION_MEAN_WEIGHT = 0.5
    DISTRIBUTION_STD_WEIGHT = 0.5
    
    def __init__(self, n_clusters=5, min_cluster_size=2, device=None, batch_size=64, warmup_rounds=20, 
                 fast_clustering_frequency=5, standard_clustering_frequency=20):
        self.n_clusters = n_clusters
        self.min_cluster_size = min_cluster_size
        self.user_clusters = {}
        self.last_clustering_round = -1
        
                 
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.batch_size = batch_size
        
                       
        self.historical_user_params = {}
        self.user_interaction_history = {}
        self.user_last_seen = {}
        
                             
        self.warmup_rounds = warmup_rounds
        self.clustering_schedule = {
            'fast': fast_clustering_frequency,               
            'standard': standard_clustering_frequency,          
        }
        
                 
        self.time_decay_factor = 50        
        self.min_time_weight = 0.1         
        
                
        self.max_clustering_users = 1000             
        self.cluster_sample_ratio = 0.1            
        self.min_cluster_sample = 5                 
        self.enable_sampling_optimization = True            
        
                    
        if hasattr(self, 'config'):
            self.max_clustering_users = self.config.get('max_clustering_users', 1000)
            self.cluster_sample_ratio = self.config.get('cluster_sample_ratio', 0.1)
            self.min_cluster_sample = self.config.get('min_cluster_sample', 5)
            self.enable_sampling_optimization = self.config.get('enable_sampling_optimization', True)
        
                             
        if not hasattr(TopKEF21Clustering, '_init_info_printed'):
            TopKEF21Clustering._init_info_printed = True
            if self.device.type == 'cuda':
                gpu_name = torch.cuda.get_device_name(0)
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
                logging.info(f"GPU acceleration enabled: {gpu_name}, VRAM: {gpu_memory:.1f}GB")
            else:
                logging.info("Using CPU (GPU unavailable or not specified)")
            
                      
            logging.info(f"TopK+EF21 clusterer initialized: target clusters={n_clusters}, min cluster size={min_cluster_size}")
            logging.info(f"Device: {self.device}, batch size: {batch_size}")
            logging.info(f"Warmup rounds: {self.warmup_rounds}")
            logging.info(f"Clustering schedule: fast every {fast_clustering_frequency} rounds, standard every {standard_clustering_frequency} rounds")
            logging.info(f"History management: decay={self.time_decay_factor}, min weight={self.min_time_weight}")
            logging.info(f"Similarity: interaction + embedding similarity combined")
            logging.info(f"Clustering optimization: max users={self.max_clustering_users}, sample ratio={self.cluster_sample_ratio}, min sample={self.min_cluster_sample}")
    
    def update_historical_user_params(self, round_user_params, round_id):
        for user, params in round_user_params.items():
                       
            if user not in self.historical_user_params:
                self.historical_user_params[user] = {
                    'participation_rounds': []
                }
            
                    
            if round_id not in self.historical_user_params[user]['participation_rounds']:
                self.historical_user_params[user]['participation_rounds'].append(round_id)
            
                         
            user_params = copy.deepcopy(params)
            self.historical_user_params[user].update(user_params)
            
            self.user_last_seen[user] = round_id
        
        logging.info(f"Round {round_id} history updated: current participants={len(round_user_params)}, total historical users={len(self.historical_user_params)}")

    def get_time_weighted_similarity(self, user1, user2, round_id):
        user1_last_seen = self.user_last_seen.get(user1, round_id)
        user2_last_seen = self.user_last_seen.get(user2, round_id)
        
        user1_weight = self.compute_time_weight(user1_last_seen, round_id)
        user2_weight = self.compute_time_weight(user2_last_seen, round_id)
        
                      
        combined_weight = np.sqrt(user1_weight * user2_weight)
        
        return combined_weight

    def compute_time_weight(self, last_seen_round, current_round):
        if last_seen_round == current_round:
            return 1.0             
        
        time_gap = current_round - last_seen_round
        weight = np.exp(-time_gap / self.time_decay_factor)
        weight = max(weight, self.min_time_weight)          
        
        return weight

    def _convert_to_list(self, data):
        if isinstance(data, torch.Tensor):
            return data.cpu().numpy().tolist()
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, list):
            return data
        else:
            return list(data)

    def _extract_interactions_from_embeddings(self, embeddings):
        interactions = set()
        if isinstance(embeddings, torch.Tensor):
                             
            non_zero_items = torch.nonzero(torch.norm(embeddings, dim=1) > 1e-6).squeeze()
            if non_zero_items.numel() > 0:
                if non_zero_items.dim() == 0:
                    interactions.add(non_zero_items.item())
                else:
                    interactions.update(non_zero_items.cpu().numpy().tolist())
        return interactions

    def update_user_interactions_from_topk(self, round_user_params, round_id):
                  
        self.update_historical_user_params(round_user_params, round_id)
        
                             
        for user, params in round_user_params.items():
            user_interactions = set()
            
                           
            if 'item_indices' in params:
                                
                topk_indices = self._convert_to_list(params['item_indices'])
                user_interactions.update(topk_indices)
            elif 'embedding_item.weight' in params:
                                 
                user_interactions = self._extract_interactions_from_embeddings(params['embedding_item.weight'])
            
                      
            if user not in self.user_interaction_history:
                self.user_interaction_history[user] = set()
            
                        
            self.user_interaction_history[user].update(user_interactions)

    def compute_similarity_matrix_gpu_optimized(self, users, round_id, similarity_type='fast'):
        n_users = len(users)
        similarity_matrix = np.zeros((n_users, n_users))
        
                                  
        if n_users < 100 or not torch.cuda.is_available():
            return self.compute_similarity_matrix(users, round_id, similarity_type)
        
                            
        user_embeddings_list = []
        user_interactions_list = []
        user_histories_list = []
        valid_user_indices = []
        
        for i, user in enumerate(users):
            if user not in self.historical_user_params:
                continue
                
            params = self.historical_user_params[user]
            if 'embedding_item.weight' in params:
                embedding = params['embedding_item.weight']
                if isinstance(embedding, torch.Tensor):
                    user_embeddings_list.append(embedding.cpu())
                else:
                    user_embeddings_list.append(torch.tensor(embedding))
                valid_user_indices.append(i)
                
                           
                if user in self.user_interaction_history:
                    user_interactions_list.append(self.user_interaction_history[user])
                else:
                    user_interactions_list.append(set())
                    
                if user in self.user_interaction_history:
                    user_histories_list.append(self.user_interaction_history[user])
                else:
                    user_histories_list.append(set())
        
        if len(user_embeddings_list) < 2:
            logging.warning(f"GPU optimization: insufficient valid users ({len(user_embeddings_list)}), falling back to CPU")
            return self.compute_similarity_matrix(users, round_id, similarity_type)
        
                        
        try:
                                                         
            embeddings_tensor = torch.stack(user_embeddings_list).to(self.device)
            n_valid_users = embeddings_tensor.shape[0]
            
                              
            embeddings_flat = embeddings_tensor.view(n_valid_users, -1)                                 
            
                          
            embeddings_norm = torch.nn.functional.normalize(embeddings_flat, p=2, dim=1)
            embedding_similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.t()).cpu().numpy()
            
                                   
            distribution_similarity_matrix = None
            if similarity_type == 'standard':
                                 
                user_means = torch.mean(embeddings_tensor, dim=1)                         
                user_stds = torch.std(embeddings_tensor, dim=1)                           
                
                         
                means_norm = torch.nn.functional.normalize(user_means, p=2, dim=1)
                mean_similarity = torch.mm(means_norm, means_norm.t()).cpu().numpy()
                
                          
                stds_norm = torch.nn.functional.normalize(user_stds, p=2, dim=1)
                std_similarity = torch.mm(stds_norm, stds_norm.t()).cpu().numpy()
                
                           
                distribution_similarity_matrix = (self.DISTRIBUTION_MEAN_WEIGHT * np.abs(mean_similarity) + 
                                                 self.DISTRIBUTION_STD_WEIGHT * np.abs(std_similarity))
            

            
        except Exception as e:
            logging.warning(f"GPU computation failed, falling back to CPU: {e}")
            return self.compute_similarity_matrix(users, round_id, similarity_type)
        
                                   
        interaction_similarity_matrix = np.zeros((n_valid_users, n_valid_users))
        cumulative_similarity_matrix = np.zeros((n_valid_users, n_valid_users)) if similarity_type == 'standard' else None
        
        for i in range(n_valid_users):
            for j in range(i, n_valid_users):
                if i == j:
                    interaction_similarity_matrix[i, j] = 1.0
                    if cumulative_similarity_matrix is not None:
                        cumulative_similarity_matrix[i, j] = 1.0
                else:
                                       
                    user1_items = user_interactions_list[i]
                    user2_items = user_interactions_list[j]
                    
                    if user1_items and user2_items:
                        intersection = len(user1_items & user2_items)
                        union = len(user1_items | user2_items)
                        interaction_sim = intersection / union if union > 0 else 0.0
                    else:
                        interaction_sim = 0.0
                    
                    interaction_similarity_matrix[i, j] = interaction_sim
                    interaction_similarity_matrix[j, i] = interaction_sim
                    
                                   
                    if similarity_type == 'standard':
                        user1_history = user_histories_list[i]
                        user2_history = user_histories_list[j]
                        
                        if user1_history and user2_history:
                            intersection = len(user1_history & user2_history)
                            union = len(user1_history | user2_history)
                            cumulative_sim = intersection / union if union > 0 else 0.0
                        else:
                            cumulative_sim = 0.0
                        
                        cumulative_similarity_matrix[i, j] = cumulative_sim
                        cumulative_similarity_matrix[j, i] = cumulative_sim
        
                               
        final_similarity_matrix = np.zeros((n_valid_users, n_valid_users))
        
        for i in range(n_valid_users):
            for j in range(n_valid_users):
                if similarity_type == 'fast':
                             
                    sim = (self.FAST_INTERACTION_WEIGHT * interaction_similarity_matrix[i, j] + 
                           self.FAST_EMBEDDING_WEIGHT * abs(embedding_similarity_matrix[i, j]))
                else:            
                             
                    fast_sim = (self.FAST_INTERACTION_WEIGHT * interaction_similarity_matrix[i, j] + 
                               self.FAST_EMBEDDING_WEIGHT * abs(embedding_similarity_matrix[i, j]))
                    
                    sim = (self.STANDARD_FAST_WEIGHT * fast_sim + 
                           self.STANDARD_CUMULATIVE_WEIGHT * cumulative_similarity_matrix[i, j] + 
                           self.STANDARD_DISTRIBUTION_WEIGHT * distribution_similarity_matrix[i, j])
                    
                             
                    if i < len(users) and j < len(users):
                        time_weight = self.get_time_weighted_similarity(users[valid_user_indices[i]], 
                                                                       users[valid_user_indices[j]], round_id)
                        sim *= time_weight
                
                final_similarity_matrix[i, j] = sim
        
                      
        for idx_i, orig_i in enumerate(valid_user_indices):
            for idx_j, orig_j in enumerate(valid_user_indices):
                similarity_matrix[orig_i, orig_j] = final_similarity_matrix[idx_i, idx_j]
        
                           
        np.fill_diagonal(similarity_matrix, 1.0)
        
        return similarity_matrix

    def compute_similarity_matrix(self, users, round_id, similarity_type='fast'):
        n_users = len(users)
        similarity_matrix = np.zeros((n_users, n_users))
        
        user_embeddings_cpu = {}
        user_interactions = {}
        user_histories = {}
        
        for i, user in enumerate(users):
            if user not in self.historical_user_params:
                continue
                
            params = self.historical_user_params[user]
            
            if 'embedding_item.weight' in params:
                embedding = params['embedding_item.weight']
                if isinstance(embedding, torch.Tensor):
                    user_embeddings_cpu[user] = embedding.cpu().numpy()
            
            if user in self.user_interaction_history:
                user_interactions[user] = self.user_interaction_history[user]
                user_histories[user] = self.user_interaction_history[user]
        
                    
        for i, user1 in enumerate(users):
            for j, user2 in enumerate(users):
                if i <= j:
                    if i == j:
                        similarity_matrix[i, j] = 1.0
                    else:
                                     
                        if similarity_type == 'fast':
                            sim = self.compute_fast_similarity(
                                user1, user2, user_embeddings_cpu, user_interactions, round_id
                            )
                        elif similarity_type == 'standard':
                            sim = self.compute_standard_similarity(
                                user1, user2, user_embeddings_cpu, user_interactions, user_histories, round_id
                            )
                        else:
                            raise ValueError(f"Unsupported similarity type: {similarity_type}")
                        
                        similarity_matrix[i, j] = sim
                        similarity_matrix[j, i] = sim
        
        logging.info(f"CPU similarity computed: users={n_users}, type={similarity_type}")
        
        return similarity_matrix

    def compute_fast_similarity(self, user1, user2, user_embeddings_cpu, user_interactions, round_id):
                 
        interaction_sim = 0.0
        if user1 in user_interactions and user2 in user_interactions:
            user1_items = user_interactions[user1]
            user2_items = user_interactions[user2]
            
            if user1_items and user2_items:
                intersection = len(user1_items & user2_items)
                union = len(user1_items | user2_items)
                interaction_sim = intersection / union if union > 0 else 0.0
        
                                  
        embedding_sim = 0.0
        if user1 in user_embeddings_cpu and user2 in user_embeddings_cpu:
            user1_embeddings = user_embeddings_cpu[user1]
            user2_embeddings = user_embeddings_cpu[user2]
            
                              
            user1_flat = user1_embeddings.flatten()
            user2_flat = user2_embeddings.flatten()
            
                                                    
            dot_product = np.dot(user1_flat, user2_flat)
            norm1 = np.linalg.norm(user1_flat)
            norm2 = np.linalg.norm(user2_flat)
            
            if norm1 > 0 and norm2 > 0:
                embedding_sim = dot_product / (norm1 * norm2)
        
               
        return self.FAST_INTERACTION_WEIGHT * interaction_sim + self.FAST_EMBEDDING_WEIGHT * abs(embedding_sim)

    def compute_standard_similarity(self, user1, user2, user_embeddings_cpu, user_interactions, user_histories, round_id):
                               
        fast_sim = self.compute_fast_similarity(user1, user2, user_embeddings_cpu, user_interactions, round_id)
        
                    
        cumulative_sim = 0.0
        if user1 in user_histories and user2 in user_histories:
            user1_history = user_histories[user1]
            user2_history = user_histories[user2]
            
            if user1_history and user2_history:
                intersection = len(user1_history & user2_history)
                union = len(user1_history | user2_history)
                cumulative_sim = intersection / union if union > 0 else 0.0
        
                             
        distribution_sim = 0.0
        if user1 in user_embeddings_cpu and user2 in user_embeddings_cpu:
            user1_embeddings = user_embeddings_cpu[user1]
            user2_embeddings = user_embeddings_cpu[user2]
            
                       
            user1_mean = np.mean(user1_embeddings, axis=0)
            user2_mean = np.mean(user2_embeddings, axis=0)
            user1_std = np.std(user1_embeddings, axis=0)
            user2_std = np.std(user2_embeddings, axis=0)
            
                     
            def cosine_similarity_numpy(a, b):
                dot_product = np.dot(a, b)
                norm_a = np.linalg.norm(a)
                norm_b = np.linalg.norm(b)
                if norm_a > 0 and norm_b > 0:
                    return dot_product / (norm_a * norm_b)
                return 0.0
            
            mean_sim = cosine_similarity_numpy(user1_mean, user2_mean)
            std_sim = cosine_similarity_numpy(user1_std, user2_std)
            
            distribution_sim = (self.DISTRIBUTION_MEAN_WEIGHT * abs(mean_sim) + 
                               self.DISTRIBUTION_STD_WEIGHT * abs(std_sim))
        
                    
        time_weight = self.get_time_weighted_similarity(user1, user2, round_id)
        
                  
        standard_sim = (self.STANDARD_FAST_WEIGHT * fast_sim + 
                       self.STANDARD_CUMULATIVE_WEIGHT * cumulative_sim + 
                       self.STANDARD_DISTRIBUTION_WEIGHT * distribution_sim)
        
                 
        return standard_sim * time_weight

    def _compute_simple_similarity(self, user1, user2):
        if user1 not in self.historical_user_params or user2 not in self.historical_user_params:
            return 0.0
        
                    
        interaction_sim = 0.0
        if user1 in self.user_interaction_history and user2 in self.user_interaction_history:
            user1_items = self.user_interaction_history[user1]
            user2_items = self.user_interaction_history[user2]
            
            if user1_items and user2_items:
                intersection = len(user1_items & user2_items)
                union = len(user1_items | user2_items)
                interaction_sim = intersection / union if union > 0 else 0.0
        
                               
        embedding_sim = 0.0
        user1_params = self.historical_user_params[user1]
        user2_params = self.historical_user_params[user2]
        
        if 'embedding_item.weight' in user1_params and 'embedding_item.weight' in user2_params:
            user1_embedding = user1_params['embedding_item.weight']
            user2_embedding = user2_params['embedding_item.weight']
            
                                
            if isinstance(user1_embedding, torch.Tensor):
                user1_flat = user1_embedding.cpu().numpy().flatten()
            else:
                user1_flat = user1_embedding.flatten()
                
            if isinstance(user2_embedding, torch.Tensor):
                user2_flat = user2_embedding.cpu().numpy().flatten()
            else:
                user2_flat = user2_embedding.flatten()
            
                     
            dot_product = np.dot(user1_flat, user2_flat)
            norm1 = np.linalg.norm(user1_flat)
            norm2 = np.linalg.norm(user2_flat)
            
            if norm1 > 0 and norm2 > 0:
                embedding_sim = dot_product / (norm1 * norm2)
        
                                
        return self.FAST_INTERACTION_WEIGHT * interaction_sim + self.FAST_EMBEDDING_WEIGHT * abs(embedding_sim)

    def sample_users_for_clustering(self, round_user_params, round_id):
        if not self.enable_sampling_optimization:
            return list(round_user_params.keys())
        
        current_users = list(round_user_params.keys())
        n_current = len(current_users)
        
                   
        total_historical_users = len(self.historical_user_params)
        
                             
        target_users = min(self.max_clustering_users, total_historical_users)
        
        if n_current <= target_users:
                                   
            needed_users = target_users - n_current
            if needed_users > 0:
                supplementary_users = self._get_recent_historical_users(needed_users, round_id)
                sampled_users = current_users + supplementary_users
                actual_sampled = len(sampled_users)
                logging.info(f"Round {round_id} clustering sample: current {n_current} users + {len(supplementary_users)} historical = {actual_sampled} users")
                
                                              
                if actual_sampled < target_users and actual_sampled == total_historical_users:
                    logging.info(f"Round {round_id} clustering sample: reached all {total_historical_users} users; using all historical users")
                return sampled_users
            else:
                return current_users
        else:
                             
            sampled_users = np.random.choice(current_users, target_users, replace=False).tolist()
            logging.info(f"Round {round_id} clustering sample: sampled {len(sampled_users)} of {n_current} users")
            return sampled_users

    def _get_recent_historical_users(self, needed_count, round_id):
        if not self.user_last_seen:
            return []
        
                             
        sorted_users = sorted(self.user_last_seen.items(), key=lambda x: x[1], reverse=True)
        
                       
        current_participants = set()
        supplementary_users = []
        
        for user, last_round in sorted_users:
            if user not in current_participants and len(supplementary_users) < needed_count:
                supplementary_users.append(user)
                current_participants.add(user)
        
        return supplementary_users

    def sample_cluster_users_for_assignment(self, cluster_users, sample_ratio=None, min_sample=None):
        if not self.enable_sampling_optimization:
            return cluster_users
        
        if sample_ratio is None:
            sample_ratio = self.cluster_sample_ratio
        if min_sample is None:
            min_sample = self.min_cluster_sample
        
        n_cluster_users = len(cluster_users)
        sample_size = max(min_sample, int(n_cluster_users * sample_ratio))
        sample_size = min(sample_size, n_cluster_users)           
        
        if sample_size == n_cluster_users:
            return cluster_users
        
        sampled_users = np.random.choice(cluster_users, sample_size, replace=False).tolist()
        return sampled_users

    def determine_clustering_type(self, round_id):
                 
        if round_id < self.warmup_rounds:
            return 'none'
            
                      
        if round_id % self.clustering_schedule['standard'] == 0:
            return 'standard'
                               
        elif round_id % self.clustering_schedule['fast'] == 0:
            return 'fast'
        else:
            return 'none'

    def should_update_clustering(self, round_id):
                 
        if round_id < self.warmup_rounds:
            return False
            
        if self.last_clustering_round == -1:
            return True
        
        clustering_type = self.determine_clustering_type(round_id)
        return clustering_type != 'none'

    def fast_clustering(self, round_user_params, round_id):
                    
        sampled_users = self.sample_users_for_clustering(round_user_params, round_id)
        n_users = len(sampled_users)
        current_participants = set(round_user_params.keys())
        
        if n_users < 2:
            self.user_clusters = {0: list(round_user_params.keys())} if round_user_params else {}
            logging.info(f"Round {round_id} fast clustering: insufficient users ({n_users}), creating a single cluster")
            return
        
        similarity_matrix = self.compute_similarity_matrix_gpu_optimized(
            sampled_users, round_id, similarity_type='fast'
        )
        
        effective_n_clusters = self._determine_optimal_clusters(similarity_matrix, n_users)
        
                                  
        cluster_labels, _ = kmeans_gpu_optimized(
            similarity_matrix, 
            n_clusters=effective_n_clusters,
            max_iter=100,
            tol=1e-4,
            device=self.device
        )
        
        self.user_clusters = {}
        for i, label in enumerate(cluster_labels):
            if label not in self.user_clusters:
                self.user_clusters[label] = []
            self.user_clusters[label].append(sampled_users[i])
        
                     
        self._assign_remaining_users_to_clusters(round_user_params, round_id, similarity_type='fast')
        
        self.user_clusters = self._filter_small_clusters()
        self._log_clustering_results(round_id, 'fast', similarity_matrix, sampled_users, current_participants)

    def standard_clustering(self, round_user_params, round_id):
                    
        sampled_users = self.sample_users_for_clustering(round_user_params, round_id)
        n_users = len(sampled_users)
        current_participants = set(round_user_params.keys())
        
        if n_users < 2:
            self.user_clusters = {0: list(round_user_params.keys())} if round_user_params else {}
            logging.info(f"Round {round_id} standard clustering: insufficient users ({n_users}), creating a single cluster")
            return
        
        similarity_matrix = self.compute_similarity_matrix_gpu_optimized(
            sampled_users, round_id, similarity_type='standard'
        )
        
        effective_n_clusters = self._determine_optimal_clusters(similarity_matrix, n_users)
        
                                  
        cluster_labels, _ = kmeans_gpu_optimized(
            similarity_matrix, 
            n_clusters=effective_n_clusters,
            max_iter=100,
            tol=1e-4,
            device=self.device
        )
        
        self.user_clusters = {}
        for i, label in enumerate(cluster_labels):
            if label not in self.user_clusters:
                self.user_clusters[label] = []
            self.user_clusters[label].append(sampled_users[i])
        
                     
        self._assign_remaining_users_to_clusters(round_user_params, round_id, similarity_type='standard')
        
        self.user_clusters = self._filter_small_clusters()
        self._log_clustering_results(round_id, 'standard', similarity_matrix, sampled_users, current_participants)

    def _assign_remaining_users_to_clusters(self, round_user_params, round_id, similarity_type='fast'):
        if not self.user_clusters:
            return
        
                  
        assigned_users = set()
        for cluster_users in self.user_clusters.values():
            assigned_users.update(cluster_users)
        
                         
        all_historical_users = set(self.historical_user_params.keys())
        remaining_users = list(all_historical_users - assigned_users)
        
        if not remaining_users:
            return
        
        logging.info(f"Round {round_id}: assigning {len(remaining_users)} remaining historical users to clusters")
        
                
        assignment_stats = {}
        
        for user in remaining_users:
            best_cluster_id = self._find_best_cluster_for_user_sampled(user, round_user_params, round_id, similarity_type)
            
            if best_cluster_id is not None:
                self.user_clusters[best_cluster_id].append(user)
                assignment_stats[best_cluster_id] = assignment_stats.get(best_cluster_id, 0) + 1
            else:
                                    
                largest_cluster_id = max(self.user_clusters.keys(), 
                                       key=lambda x: len(self.user_clusters[x]))
                self.user_clusters[largest_cluster_id].append(user)
                assignment_stats[largest_cluster_id] = assignment_stats.get(largest_cluster_id, 0) + 1
        
                  
        if assignment_stats:
            assignment_summary = []
            for cluster_id, count in assignment_stats.items():
                assignment_summary.append(f"Cluster {cluster_id}({count} users)")
            logging.info(f"Remaining historical user assignment finished: {', '.join(assignment_summary)}")
        
                        
        total_clustered_users = sum(len(users) for users in self.user_clusters.values())
        logging.info(f"Clustering stats: {total_clustered_users} historical users assigned into {len(self.user_clusters)} clusters")

    def _find_best_cluster_for_user_sampled(self, user, round_user_params, round_id, similarity_type='fast'):
        if not self.user_clusters:
            return None
        
        best_cluster_id = None
        best_similarity = -1.0
        
                              
        for cluster_id, cluster_users in self.user_clusters.items():
                     
            sampled_cluster_users = self.sample_cluster_users_for_assignment(cluster_users)
            
            cluster_similarities = []
            
                         
            for cluster_user in sampled_cluster_users:
                if cluster_user in self.historical_user_params:
                    if similarity_type == 'fast':
                        similarity = self._compute_simple_similarity(user, cluster_user)
                    elif similarity_type == 'standard':
                                          
                        similarity = self._compute_standard_similarity_sampled(user, cluster_user, round_id)
                    else:
                        similarity = self._compute_simple_similarity(user, cluster_user)
                    
                    cluster_similarities.append(similarity)
            
            if cluster_similarities:
                                        
                cluster_similarity = np.mean(cluster_similarities)
                
                if cluster_similarity > best_similarity:
                    best_similarity = cluster_similarity
                    best_cluster_id = cluster_id
        
        return best_cluster_id

    def _compute_standard_similarity_sampled(self, user1, user2, round_id):
                 
        base_similarity = self._compute_simple_similarity(user1, user2)
        
                 
        time_weight = self.get_time_weighted_similarity(user1, user2, round_id)
        
        return base_similarity * time_weight

    def cluster_users_by_topk_ef21(self, round_user_params, round_id):
                  
        self.update_user_interactions_from_topk(round_user_params, round_id)
        
                                  
        if round_id < self.warmup_rounds:
                           
            all_historical_users = list(self.historical_user_params.keys())
            self.user_clusters = {0: all_historical_users}
            logging.info(f"Round {round_id}: warmup stage, created a single cluster with {len(all_historical_users)} historical users")
            return
        
                  
        if not self.should_update_clustering(round_id):
                             
            self._assign_new_users_to_clusters(round_user_params, round_id)
            
                      
            if self.user_clusters:
                cluster_info = []
                for cluster_id, users in self.user_clusters.items():
                    current_participants = sum(1 for u in users if u in round_user_params)
                    cluster_info.append(f"Cluster {cluster_id}({len(users)} users, {current_participants} participating)")
                logging.info(f"Round {round_id}: reusing clustering - {', '.join(cluster_info)}")
            return
        
                
        clustering_type = self.determine_clustering_type(round_id)
        
                   
        if clustering_type == 'fast':
            self.fast_clustering(round_user_params, round_id)
        elif clustering_type == 'standard':
            self.standard_clustering(round_user_params, round_id)
        
                  
        self.last_clustering_round = round_id

    def _assign_new_users_to_clusters(self, round_user_params, round_id):
        if not self.user_clusters:
                             
            self.user_clusters = {0: list(round_user_params.keys())}
            logging.info(f"Round {round_id}: no existing clusters; created a new cluster for {len(round_user_params)} users")
            return
        
                              
        all_clustered_users = set()
        for cluster_users in self.user_clusters.values():
            all_clustered_users.update(cluster_users)
        
        new_users = [user for user in round_user_params.keys() 
                     if user not in all_clustered_users]
        
        if not new_users:
            return             
        
        logging.info(f"Round {round_id}: found {len(new_users)} new users to assign to existing clusters")
        
                
        assignment_stats = {}
        
                                
        for new_user in new_users:
            best_cluster_id = self._find_best_cluster_for_user_sampled(new_user, round_user_params, round_id, 'fast')
            
                         
            if best_cluster_id is not None:
                self.user_clusters[best_cluster_id].append(new_user)
                assignment_stats[best_cluster_id] = assignment_stats.get(best_cluster_id, 0) + 1
            else:
                                    
                largest_cluster_id = max(self.user_clusters.keys(), 
                                       key=lambda x: len(self.user_clusters[x]))
                self.user_clusters[largest_cluster_id].append(new_user)
                assignment_stats[largest_cluster_id] = assignment_stats.get(largest_cluster_id, 0) + 1
        
                  
        assignment_summary = []
        for cluster_id, count in assignment_stats.items():
            assignment_summary.append(f"Cluster {cluster_id}({count} users)")
        
        if assignment_summary:
            logging.info(f"New user assignment finished: {', '.join(assignment_summary)}")

    def _find_best_cluster_for_user(self, new_user, round_user_params, round_id):
        if not self.user_clusters:
            return None
        
        best_cluster_id = None
        best_similarity = -1.0
        
                        
        for cluster_id, cluster_users in self.user_clusters.items():
            cluster_similarities = []
            
                                  
            for cluster_user in cluster_users:
                if cluster_user in self.historical_user_params:
                    similarity = self._compute_simple_similarity(new_user, cluster_user)
                    cluster_similarities.append(similarity)
            
            if cluster_similarities:
                                      
                cluster_similarity = np.mean(cluster_similarities)
                
                if cluster_similarity > best_similarity:
                    best_similarity = cluster_similarity
                    best_cluster_id = cluster_id
        
        return best_cluster_id

    def _determine_optimal_clusters(self, similarity_matrix, n_users):
                 
        upper_tri = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
        sim_mean = np.mean(upper_tri)
        sim_std = np.std(upper_tri)
        
                      
        if sim_mean > 0.8:         
            effective_n_clusters = max(2, int(n_users * 0.3))
        elif sim_mean > 0.6:          
            effective_n_clusters = max(2, int(n_users * 0.5))
        else:          
            effective_n_clusters = max(2, int(n_users * 0.7))
        
                         
        effective_n_clusters = min(effective_n_clusters, self.n_clusters, n_users)
        
        return effective_n_clusters

    def _filter_small_clusters(self):
        if not self.user_clusters:
            return {}
        
        large_clusters = {}
        small_cluster_users = []
        
        for cluster_id, users in self.user_clusters.items():
            if len(users) >= self.min_cluster_size:
                large_clusters[cluster_id] = users
            else:
                small_cluster_users.extend(users)
        
                        
        if not large_clusters:
            return self.user_clusters
        
                         
        if small_cluster_users:
            largest_cluster_id = max(large_clusters.keys(), key=lambda x: len(large_clusters[x]))
            large_clusters[largest_cluster_id].extend(small_cluster_users)
            logging.info(f"Merged {len(small_cluster_users)} small-cluster users into cluster {largest_cluster_id}")
        
        return large_clusters

    def _log_clustering_results(self, round_id, clustering_type, similarity_matrix, sampled_users, current_participants):
        cluster_info = []
        total_historical_users = len(self.historical_user_params)
        total_clustered_users = sum(len(users) for users in self.user_clusters.values())
        current_user_count = len(current_participants)
        
        for cluster_id, users in self.user_clusters.items():
            current_in_cluster = sum(1 for u in users if u in current_participants)
            total_in_cluster = len(users)
            cluster_info.append(f"Cluster {cluster_id}({total_in_cluster} users, {current_in_cluster} participating)")
        
        logging.info(f"Round {round_id} {clustering_type} clustering finished: {len(self.user_clusters)} clusters")
        logging.info(f"User stats: total historical {total_historical_users}, clustered {total_clustered_users}, current participants {current_user_count}")
        logging.info(f"Cluster distribution: {', '.join(cluster_info)}")
        
        if similarity_matrix.size > 0:
            upper_tri = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
            sim_mean = np.mean(upper_tri)
            sim_std = np.std(upper_tri)
            sim_min = np.min(upper_tri)
            sim_max = np.max(upper_tri)
            
            logging.info(f"Similarity stats: mean={sim_mean:.3f}, std={sim_std:.3f}, range=[{sim_min:.3f}, {sim_max:.3f}]")
        
        cluster_sizes = [len(users) for users in self.user_clusters.values()]
        if cluster_sizes:
            logging.info(f"Cluster sizes: min={min(cluster_sizes)}, max={max(cluster_sizes)}, avg={np.mean(cluster_sizes):.1f}")



    def cluster_then_graph_aggregation_topk_ef21(self, round_user_params, item_num, latent_dim, 
                                               current_global_embedding=None, round_id=0, **graph_config):
        
                   
        self.cluster_users_by_topk_ef21(round_user_params, round_id)
        
                                  
        full_user_params = {}
        
                          
        for user in round_user_params.keys():
                          
            if current_global_embedding is not None:
                full_embedding = current_global_embedding.clone()
            else:
                              
                full_embedding = torch.randn(item_num, latent_dim) * 0.01
            
                           
            topk_embedding = round_user_params[user]['embedding_item.weight']
            
            if 'item_indices' in round_user_params[user]:
                topk_indices = round_user_params[user]['item_indices']
                full_embedding[topk_indices] = topk_embedding
            else:
                       
                full_embedding = topk_embedding
            
            full_user_params[user] = {'embedding_item.weight': full_embedding}
        
                     
        cluster_embeddings = {}
        
        for cluster_id, cluster_users in self.user_clusters.items():
                          
            participating_cluster_users = [u for u in cluster_users if u in round_user_params]
            
            if not participating_cluster_users:
                continue
            
            if len(participating_cluster_users) == 1:
                             
                cluster_embeddings[cluster_id] = full_user_params[participating_cluster_users[0]]['embedding_item.weight']
            else:
                              
                                          
                if 'round_id' not in graph_config:
                    graph_config['round_id'] = round_id
                    
                cluster_result = self._perform_cluster_graph_aggregation(
                    participating_cluster_users, full_user_params, item_num, latent_dim, graph_config
                )
                cluster_embeddings[cluster_id] = cluster_result
        
                    
        final_embedding = self._inter_cluster_aggregation(cluster_embeddings, round_user_params, item_num, latent_dim)
        
                
        result = {user: copy.deepcopy(final_embedding) for user in round_user_params.keys()}
        result['global'] = copy.deepcopy(final_embedding)
        
        return result
    
    def _perform_cluster_graph_aggregation(self, cluster_users, full_user_params, item_num, latent_dim, graph_config):
                                        
        cluster_user_params = {
            new_id: full_user_params[original_user] 
            for new_id, original_user in enumerate(cluster_users)
        }
        
        logging.info(f"In-cluster graph aggregation: using {len(cluster_users)} participating users")
        
                                       
        user_relation_graph = construct_user_relation_graph_via_item_gpu_optimized(
            cluster_user_params, item_num, latent_dim,
            graph_config.get('similarity_metric', 'cosine'),
            time_weight_info=None,           
            round_id=graph_config.get('round_id', 0)
        )
        
                                    
        topk_user_relation_graph = select_topk_neighboehood(
            user_relation_graph, 
            graph_config.get('neighborhood_size', 0),
            graph_config.get('neighborhood_threshold', 1.0)
        )
        
                              
        cluster_mp_result = MP_on_graph_gpu_optimized(
            cluster_user_params, item_num, latent_dim,
            topk_user_relation_graph, 
            graph_config.get('mp_layers', 1),
            device=self.device
        )
        
        return cluster_mp_result['global']
    
    def _inter_cluster_aggregation(self, cluster_embeddings, round_user_params, item_num, latent_dim):
        if len(cluster_embeddings) == 1:
            return list(cluster_embeddings.values())[0]
        
        final_embedding = torch.zeros(item_num, latent_dim)
        total_weight = 0
        
        for cluster_id, cluster_embedding in cluster_embeddings.items():
                          
            cluster_size = len([u for u in self.user_clusters[cluster_id] if u in round_user_params])
            weight = np.sqrt(cluster_size)           
            final_embedding += weight * cluster_embedding
            total_weight += weight
        
        final_embedding = final_embedding / total_weight if total_weight > 0 else final_embedding
        
        return final_embedding



def setup_gpu_acceleration():
    if not hasattr(setup_gpu_acceleration, '_gpu_info_printed'):
        setup_gpu_acceleration._gpu_info_printed = False
    
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        torch.backends.cudnn.benchmark = True
        
        if not setup_gpu_acceleration._gpu_info_printed:
            logging.info(f"GPU environment detected:")
            logging.info(f"  Device: {gpu_name}")
            logging.info(f"  VRAM: {gpu_memory:.1f}GB")
            logging.info(f"  CUDA: {torch.version.cuda}")
            logging.info(f"  cuDNN optimized: {torch.backends.cudnn.benchmark}")
            setup_gpu_acceleration._gpu_info_printed = True
        
        return device
    else:
        if not setup_gpu_acceleration._gpu_info_printed:
            logging.warning("GPU unavailable, using CPU")
            setup_gpu_acceleration._gpu_info_printed = True
        return torch.device('cpu')


        

        

    



def clustering_then_graph_aggregation_topk_ef21(round_user_params, item_num, latent_dim, 
                                             current_global_embedding=None, round_id=0,
                                             n_clusters=5, similarity_metric='cosine', 
                                             neighborhood_size=0, neighborhood_threshold=1.0, 
                                             mp_layers=1, use_gpu=True, gpu_batch_size=64, 
                                             warmup_rounds=20, fast_clustering_frequency=5, 
                                             standard_clustering_frequency=20,
                                             enable_sampling_optimization=True, max_clustering_users=1000,
                                             cluster_sample_ratio=0.1, min_cluster_sample=5):
    if not round_user_params:
        logging.warning("No user params, returning empty result")
        return {}
    
             
    device = None
    if use_gpu and torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    
                    
    if not hasattr(clustering_then_graph_aggregation_topk_ef21, 'clusterer'):
        clustering_then_graph_aggregation_topk_ef21.clusterer = TopKEF21Clustering(
            n_clusters=n_clusters,
            min_cluster_size=2,
            device=device,
            batch_size=gpu_batch_size,
            warmup_rounds=warmup_rounds,
            fast_clustering_frequency=fast_clustering_frequency,
            standard_clustering_frequency=standard_clustering_frequency
        )
        
                
        clustering_then_graph_aggregation_topk_ef21.clusterer.enable_sampling_optimization = enable_sampling_optimization
        clustering_then_graph_aggregation_topk_ef21.clusterer.max_clustering_users = max_clustering_users
        clustering_then_graph_aggregation_topk_ef21.clusterer.cluster_sample_ratio = cluster_sample_ratio
        clustering_then_graph_aggregation_topk_ef21.clusterer.min_cluster_sample = min_cluster_sample
    
                       
    graph_config = {
        'similarity_metric': similarity_metric,
        'neighborhood_size': neighborhood_size,
        'neighborhood_threshold': neighborhood_threshold,
        'mp_layers': mp_layers
    }
    
                       
    result = clustering_then_graph_aggregation_topk_ef21.clusterer.cluster_then_graph_aggregation_topk_ef21(
        round_user_params, item_num, latent_dim, current_global_embedding, round_id, **graph_config
    )
    
    return result





if __name__ == "__main__":
    print("TopK+EF21 clustering-then-aggregation is implemented")
    print("Features:")
    print("1. Hierarchical clustering strategy")
    print("2. GPU/CPU adaptive computation")
    print("3. Comprehensive logging")
    print("4. Adaptive number of clusters")