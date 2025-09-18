import torch
import numpy as np
import copy
from sklearn.metrics import pairwise_distances
import logging
import math


             
def save_checkpoint(model, model_dir):
    torch.save(model.state_dict(), model_dir)


def resume_checkpoint(model, model_dir, device_id):
    state_dict = torch.load(model_dir,
                            map_location=lambda storage, loc: storage.cuda(device=device_id))                                 
    model.load_state_dict(state_dict)


              
def use_cuda(enabled, device_id=0):
    if enabled:
        assert torch.cuda.is_available(), 'CUDA is not available'
        torch.cuda.set_device(device_id)


def use_optimizer(network, params):
    if params['optimizer'] == 'sgd':
        optimizer = torch.optim.SGD(network.parameters(),
                                    lr=params['sgd_lr'],
                                    momentum=params['sgd_momentum'],
                                    weight_decay=params['l2_regularization'])
    elif params['optimizer'] == 'adam':
        optimizer = torch.optim.Adam(network.parameters(), 
                                     lr=params['lr'],
                                     weight_decay=params['l2_regularization'])
    elif params['optimizer'] == 'rmsprop':
        optimizer = torch.optim.RMSprop(network.parameters(),
                                        lr=params['rmsprop_lr'],
                                        alpha=params['rmsprop_alpha'],
                                        momentum=params['rmsprop_momentum'])
    return optimizer


def construct_user_relation_graph_via_item(round_user_params, item_num, latent_dim, similarity_metric, 
                                         time_weight_info=None, round_id=0):
              
    item_embedding = np.zeros((len(round_user_params), item_num * latent_dim), dtype='float32')
    
              
    time_weight_matrix = None
    if time_weight_info is not None:
        user_last_seen = time_weight_info.get('user_last_seen', {})
        time_decay_factor = time_weight_info.get('time_decay_factor', 50)
        min_time_weight = time_weight_info.get('min_time_weight', 0.1)
        
        time_weight_matrix = np.ones((len(round_user_params), len(round_user_params)))
        
        for i, user1 in enumerate(round_user_params.keys()):
            for j, user2 in enumerate(round_user_params.keys()):
                if i == j:
                    continue
                
                                
                user1_last_seen = user_last_seen.get(user1, round_id)
                user2_last_seen = user_last_seen.get(user2, round_id)
                
                def compute_time_weight(last_seen_round, current_round):
                    if last_seen_round == current_round:
                        return 1.0
                    time_gap = current_round - last_seen_round
                    weight = np.exp(-time_gap / time_decay_factor)
                    return max(weight, min_time_weight)
                
                user1_weight = compute_time_weight(user1_last_seen, round_id)
                user2_weight = compute_time_weight(user2_last_seen, round_id)
                
                              
                combined_weight = np.sqrt(user1_weight * user2_weight)
                time_weight_matrix[i, j] = combined_weight
    
            
    for user in round_user_params.keys():
        item_embedding[user] = round_user_params[user]['embedding_item.weight'].numpy().flatten()
    
             
    adj = pairwise_distances(item_embedding, metric=similarity_metric)
    
            
    if time_weight_matrix is not None:
        adj = adj * time_weight_matrix
    
    if similarity_metric == 'cosine':
        return adj
    else:
        return -adj


def construct_user_relation_graph_via_item_gpu_optimized(round_user_params, item_num, latent_dim, 
                                                      similarity_metric, time_weight_info=None, round_id=0):
    n_users = len(round_user_params)
    
                       
    if n_users < 50 or not torch.cuda.is_available():
        return construct_user_relation_graph_via_item(
            round_user_params, item_num, latent_dim, similarity_metric, time_weight_info, round_id
        )
    
    try:
                     
        device = torch.device('cuda')
        
                                                
        embeddings_list = []
        user_keys = list(round_user_params.keys())
        
        for user in user_keys:
            embedding = round_user_params[user]['embedding_item.weight']
            if isinstance(embedding, torch.Tensor):
                embeddings_list.append(embedding.cpu())
            else:
                embeddings_list.append(torch.tensor(embedding))
        
                   
        embeddings_tensor = torch.stack(embeddings_list).to(device)                                   
        embeddings_flat = embeddings_tensor.view(n_users, -1)                                  
        
                    
        if similarity_metric == 'cosine':
                   
            embeddings_norm = torch.nn.functional.normalize(embeddings_flat, p=2, dim=1)
            similarity_matrix = torch.mm(embeddings_norm, embeddings_norm.t())
                     
            adj = (1 - similarity_matrix).cpu().numpy()
        elif similarity_metric == 'euclidean':
                    
                              
            diff = embeddings_flat.unsqueeze(1) - embeddings_flat.unsqueeze(0)                           
            adj = torch.norm(diff, p=2, dim=2).cpu().numpy()                      
        else:
                            
            embeddings_np = embeddings_flat.cpu().numpy()
            adj = pairwise_distances(embeddings_np, metric=similarity_metric)
        
                                           
        if time_weight_info is not None:
            user_last_seen = time_weight_info.get('user_last_seen', {})
            time_decay_factor = time_weight_info.get('time_decay_factor', 50)
            min_time_weight = time_weight_info.get('min_time_weight', 0.1)
            
            for i, user1 in enumerate(user_keys):
                for j, user2 in enumerate(user_keys):
                    if i == j:
                        continue
                    
                            
                    user1_last_seen = user_last_seen.get(user1, round_id)
                    user2_last_seen = user_last_seen.get(user2, round_id)
                    
                    def compute_time_weight(last_seen_round, current_round):
                        if last_seen_round == current_round:
                            return 1.0
                        time_gap = current_round - last_seen_round
                        weight = np.exp(-time_gap / time_decay_factor)
                        return max(weight, min_time_weight)
                    
                    user1_weight = compute_time_weight(user1_last_seen, round_id)
                    user2_weight = compute_time_weight(user2_last_seen, round_id)
                    combined_weight = np.sqrt(user1_weight * user2_weight)
                    
                    adj[i, j] *= combined_weight
        
                    
        if similarity_metric == 'cosine':
            return adj
        else:
            return -adj
            
    except Exception as e:
        logging.warning(f"GPU adjacency construction failed, falling back to CPU: {e}")
        return construct_user_relation_graph_via_item(
            round_user_params, item_num, latent_dim, similarity_metric, time_weight_info, round_id
        )


def select_topk_neighboehood(user_realtion_graph, neighborhood_size, neighborhood_threshold):
    topk_user_relation_graph = np.zeros(user_realtion_graph.shape, dtype='float32')
    if neighborhood_size > 0:
        for user in range(user_realtion_graph.shape[0]):
            user_neighborhood = user_realtion_graph[user]
            topk_indexes = user_neighborhood.argsort()[-neighborhood_size:][::-1]
            for i in topk_indexes:
                topk_user_relation_graph[user][i] = 1/neighborhood_size
    else:
                  
        similarity_threshold = np.mean(user_realtion_graph) * neighborhood_threshold
        
        for i in range(user_realtion_graph.shape[0]):
            high_num = np.sum(user_realtion_graph[i] > similarity_threshold)
            if high_num > 0:
                for j in range(user_realtion_graph.shape[1]):
                    if user_realtion_graph[i][j] > similarity_threshold:
                        topk_user_relation_graph[i][j] = 1/high_num
            else:
                topk_user_relation_graph[i][i] = 1

    return topk_user_relation_graph


def MP_on_graph(round_user_params, item_num, latent_dim, topk_user_relation_graph, layers):
                                       
    item_embedding = np.zeros((len(round_user_params), item_num*latent_dim), dtype='float32')
    for user in round_user_params.keys():
        item_embedding[user] = round_user_params[user]['embedding_item.weight'].numpy().flatten()

                                                   
    aggregated_item_embedding = np.matmul(topk_user_relation_graph, item_embedding)
    for layer in range(layers-1):
        aggregated_item_embedding = np.matmul(topk_user_relation_graph, aggregated_item_embedding)

                                 
    item_embedding_dict = {}
    for user in round_user_params.keys():
        item_embedding_dict[user] = torch.from_numpy(aggregated_item_embedding[user].reshape(item_num, latent_dim))
    item_embedding_dict['global'] = sum(item_embedding_dict.values())/len(round_user_params)
    return item_embedding_dict


def MP_on_graph_gpu_optimized(round_user_params, item_num, latent_dim, topk_user_relation_graph, layers, device=None):
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    n_users = len(round_user_params)
    embedding_size = item_num * latent_dim
    
                       
    graph_size_mb = (n_users * n_users * 4) / (1024 * 1024)                     
    embedding_size_mb = (n_users * embedding_size * 4) / (1024 * 1024)           
    total_transfer_mb = graph_size_mb + embedding_size_mb
    
                     
    flops_per_layer = 2 * n_users * n_users * embedding_size             
    total_flops = flops_per_layer * layers
    
                                    
                                           
    use_gpu = (torch.cuda.is_available() and 
               total_transfer_mb < 50.0 and 
               (n_users > 20 or total_flops > 1e9))
    
    if not use_gpu:
                                
        return MP_on_graph(round_user_params, item_num, latent_dim, topk_user_relation_graph, layers)
    
    try:
                                               
        item_embedding_list = []
        user_keys = list(round_user_params.keys())
        
        for user in user_keys:
            embedding = round_user_params[user]['embedding_item.weight']
            if isinstance(embedding, torch.Tensor):
                item_embedding_list.append(embedding.flatten())
            else:
                item_embedding_list.append(torch.tensor(embedding).flatten())
        
                
        item_embedding_tensor = torch.stack(item_embedding_list).to(device)                                  
        relation_graph_tensor = torch.tensor(topk_user_relation_graph, dtype=torch.float32, device=device)
        
                     
        aggregated_embedding = item_embedding_tensor
        for layer in range(layers):
            aggregated_embedding = torch.mm(relation_graph_tensor, aggregated_embedding)
        
                               
        aggregated_cpu = aggregated_embedding.cpu()
        item_embedding_dict = {}
        
        for i, user in enumerate(user_keys):
            reshaped_embedding = aggregated_cpu[i].reshape(item_num, latent_dim)
            item_embedding_dict[user] = reshaped_embedding
        
                
        item_embedding_dict['global'] = torch.mean(torch.stack(list(item_embedding_dict.values())), dim=0)
        
        return item_embedding_dict
        
    except Exception as e:
        logging.warning(f"GPU message passing failed, falling back to CPU: {e}")
        return MP_on_graph(round_user_params, item_num, latent_dim, topk_user_relation_graph, layers)


def initLogging(logFilename):
    logFilename = logFilename.replace(':', '_')
    
                  
    import os
    log_dir = os.path.dirname(logFilename)
    if log_dir and not os.path.exists(log_dir):
        try:
            os.makedirs(log_dir, exist_ok=True)
            print(f">> Created log directory: {log_dir}")
        except Exception as e:
            print(f">> Failed to create log directory: {log_dir}, error: {e}")
            
            logFilename = os.path.basename(logFilename)
            print(f">> Will create log file in current directory: {logFilename}")
    
    try:
        logging.basicConfig(
                        level    = logging.DEBUG,
                        format='%(asctime)s-%(levelname)s-%(message)s',
                        datefmt  = '%y-%m-%d %H:%M',
                        filename = logFilename,
                        filemode = 'w');
        console = logging.StreamHandler()
        console.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s-%(levelname)s-%(message)s')
        console.setFormatter(formatter)
        logging.getLogger('').addHandler(console)
        print(f">> Logger initialized: {logFilename}")
    except Exception as e:
        print(f">> Logger initialization failed: {e}")
                              
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s-%(levelname)s-%(message)s',
            handlers=[logging.StreamHandler()]
        )
        print(">> Console-only logging mode enabled")


def compute_regularization(model, parameter_label):
    reg_fn = torch.nn.MSELoss(reduction='mean')
    for name, param in model.named_parameters():
        if name == 'embedding_item.weight':
            reg_loss = reg_fn(param, parameter_label)
            return reg_loss


def adaptive_regularization_user(user_id, user_interaction_count, avg_interaction_count, reg_min, reg_max):
                              
                              
    interaction_ratio = user_interaction_count / avg_interaction_count
    
    if interaction_ratio >= 1.0:
                        
        reg_coeff = reg_min + (reg_max - reg_min) * math.exp(-interaction_ratio + 1)
    else:
                        
        reg_coeff = reg_min + (reg_max - reg_min) * (2 - interaction_ratio)
    
              
    reg_coeff = max(reg_min, min(reg_max, reg_coeff))
    return reg_coeff


def get_adaptive_reg_coefficient(config, round_id=0, user_id=0, user_interaction_count=0, 
                                avg_interaction_count=0, performance_history=None):
    if config['adaptive_reg'] == 'none':
        return config['reg']
    elif config['adaptive_reg'] == 'user':
        return adaptive_regularization_user(user_id, user_interaction_count, 
                                          avg_interaction_count, config['reg_min'], config['reg_max'])
    else:
        return config['reg']
