import torch
import random
import copy
import logging
import torch.nn as nn

from sklearn.metrics.pairwise import cosine_similarity
from torch.distributions.laplace import Laplace
from metrics import MetronAtK
from mlp import MLP
from utils import *
from topk_ef21_optimizer import TopKEF21Optimizer
import math

class FedEngine(object):
    
    def __init__(self, config):
        self.config = config
        self.crit = torch.nn.BCELoss()
        
        self.model = MLP(config)
        if config['use_cuda'] is True:
            use_cuda(True, config['device_id'])
            self.model.cuda()
        
        self.client_model_params = {}
        self.server_model_param = {}
        self._metron = MetronAtK(top_k=10)
        
        self.privacy_method = config.get('privacy_method', 'none')
        self.topk_ef21_optimizer = TopKEF21Optimizer(config)
        
        logging.info(f"Engine initialized: privacy={self.privacy_method}")

    def load_model(self, model):
        self.model = model

    def instance_user_train_loader(self, user_train_data):
        users, items, ratings = user_train_data
        dataset = list(zip(users, items, ratings))
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True)
        return dataloader

    def fed_train_single_batch(self, model_client, batch_data, optimizers, user):
        users, items, ratings = batch_data[0], batch_data[1], batch_data[2]
        ratings = ratings.float()
        
        reg_item_embedding = copy.deepcopy(self.server_model_param['embedding_item.weight']['global'].data)
        
        optimizer, optimizer_u, optimizer_i = optimizers
        if self.config['use_cuda'] is True:
            users, items, ratings = users.cuda(), items.cuda(), ratings.cuda()
            reg_item_embedding = reg_item_embedding.cuda()
        
        optimizer.zero_grad()
        optimizer_u.zero_grad()
        optimizer_i.zero_grad()
        
        ratings_pred = model_client(items)
        loss = self.crit(ratings_pred.view(-1), ratings)
        
        user_train_data = [users.cpu().numpy(), items.cpu().numpy(), ratings.cpu().numpy()]
        user_interaction_count = len(set(items.cpu().numpy()))
        avg_interaction_count = self.config.get('avg_interaction_count', 50)
        
        adaptive_reg_coeff = get_adaptive_reg_coefficient(
            self.config, user_id=user, 
            user_interaction_count=user_interaction_count,
            avg_interaction_count=avg_interaction_count
        )
        
        regularization_term = compute_regularization(model_client, reg_item_embedding)
        loss += adaptive_reg_coeff * regularization_term
        
        loss.backward()
        optimizer.step()
        optimizer_u.step()
        optimizer_i.step()
        
        return model_client, loss.item()

    def extract_user_interaction_items(self, user_train_data):
        users, items, ratings = user_train_data
        return list(set(items))

    def get_privacy_preserving_sparse_params(self, client_params, user_train_data, user_id, round_id=0):
        item_embedding = client_params['embedding_item.weight']

        gradient_dict = {
            'embedding_item.weight': item_embedding
        }

                                                
        compressed_gradients = self.topk_ef21_optimizer.compress_gradients(
            gradient_dict, user_id, round_id
        )

                           
        if 'topk_indices' in compressed_gradients:
            true_sparse_params = {
                'embedding_item.weight': compressed_gradients['embedding_item.weight'],
                'item_indices': compressed_gradients['topk_indices']
            }
        else:
            all_indices = list(range(item_embedding.shape[0]))
            true_sparse_params = {
                'embedding_item.weight': compressed_gradients['embedding_item.weight'],
                'item_indices': all_indices
            }
        
        if self.privacy_method == 'differential_privacy':
            privacy_protected_params = self._apply_differential_privacy(true_sparse_params, user_id)
        else:
            privacy_protected_params = true_sparse_params
        
        return privacy_protected_params
    
    def _apply_differential_privacy(self, true_sparse_params, user_id):
        embedding = true_sparse_params['embedding_item.weight']
        
        noise = Laplace(0, self.config['dp']).expand(embedding.shape).sample()
        noisy_embedding = embedding + noise
        
        result = {
            'embedding_item.weight': noisy_embedding,
            'item_indices': true_sparse_params['item_indices'],
            'privacy_method': 'differential_privacy',
            'noise_scale': self.config['dp']
        }
        
        return result

    def aggregate_privacy_preserving_sparse_params(self, round_user_params, all_train_data=None, round_id=0):
        from improved_clustering_aggregation import clustering_then_graph_aggregation_topk_ef21
        updated_item_embedding = clustering_then_graph_aggregation_topk_ef21(
            round_user_params, self.config['num_items'], self.config['latent_dim'],
            current_global_embedding=self.server_model_param['embedding_item.weight']['global'].clone(),
            round_id=round_id,
            n_clusters=self.config.get('n_clusters', 5),
            similarity_metric=self.config.get('similarity_metric', 'cosine'),
            neighborhood_size=self.config.get('neighborhood_size', 0),
            neighborhood_threshold=self.config.get('neighborhood_threshold', 1.0),
            mp_layers=self.config.get('mp_layers', 2),
            warmup_rounds=self.config.get('warmup_rounds', 20),
            fast_clustering_frequency=self.config.get('fast_clustering_frequency', 5),
            standard_clustering_frequency=self.config.get('standard_clustering_frequency', 20),
            enable_sampling_optimization=self.config.get('enable_sampling_optimization', True),
            max_clustering_users=self.config.get('max_clustering_users', 1000),
            cluster_sample_ratio=self.config.get('cluster_sample_ratio', 0.1),
            min_cluster_sample=self.config.get('min_cluster_sample', 5)
        )
        
        self.server_model_param['embedding_item.weight'] = copy.deepcopy(updated_item_embedding)

    def fed_train_a_round(self, all_train_data, round_id):
                                      
        actual_num_users = len(all_train_data[0])
        num_participants = int(actual_num_users * self.config['clients_sample_ratio'])
        participants = random.sample(range(actual_num_users), num_participants)
        round_participant_params = {}

        if round_id == 0:
            self.server_model_param['embedding_item.weight'] = {}
            for user in participants:
                self.server_model_param['embedding_item.weight'][user] = copy.deepcopy(self.model.state_dict()['embedding_item.weight'].data.cpu())
            self.server_model_param['embedding_item.weight']['global'] = copy.deepcopy(self.model.state_dict()['embedding_item.weight'].data.cpu())
        
        total_loss = 0.0
        
        for user in participants:
            model_client = copy.deepcopy(self.model)
            
            if round_id != 0:
                user_param_dict = copy.deepcopy(self.model.state_dict())
                if user in self.client_model_params.keys():
                    for key in self.client_model_params[user].keys():
                        user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                user_param_dict['embedding_item.weight'] = copy.deepcopy(self.server_model_param['embedding_item.weight']['global'].data).cuda()
                model_client.load_state_dict(user_param_dict)
            
            optimizer = torch.optim.SGD(
                [{"params": model_client.fc_layers.parameters()}, {"params": model_client.affine_output.parameters()}],
                lr=self.config['lr'])
            optimizer_u = torch.optim.SGD(model_client.embedding_user.parameters(),
                                          lr=self.config['lr'] / self.config['clients_sample_ratio'] * self.config['lr_eta'] - self.config['lr'])
            optimizer_i = torch.optim.SGD(model_client.embedding_item.parameters(),
                                          lr=self.config['lr'] * self.config['num_items'] * self.config['lr_eta'] - self.config['lr'])
            optimizers = [optimizer, optimizer_u, optimizer_i]
            
            user_train_data = [all_train_data[0][user], all_train_data[1][user], all_train_data[2][user]]
            user_dataloader = self.instance_user_train_loader(user_train_data)
            model_client.train()
            
            user_loss = 0.0
            for epoch in range(self.config['local_epoch']):
                for batch_id, batch in enumerate(user_dataloader):
                    assert isinstance(batch[0], torch.LongTensor)
                    model_client, loss = self.fed_train_single_batch(model_client, batch, optimizers, user)
                    user_loss += loss
            
            total_loss += user_loss
            
            client_param = model_client.state_dict()
            self.client_model_params[user] = copy.deepcopy(client_param)
            for key in self.client_model_params[user].keys():
                self.client_model_params[user][key] = self.client_model_params[user][key].data.cpu()

                    
            privacy_sparse_params = self.get_privacy_preserving_sparse_params(
                self.client_model_params[user], user_train_data, user, round_id
            )
            
            round_participant_params[user] = privacy_sparse_params

                   
        self.aggregate_privacy_preserving_sparse_params(round_participant_params, all_train_data, round_id)
        
                
        avg_loss = total_loss / len(participants) if len(participants) > 0 else 0.0
        return avg_loss

    def fed_evaluate_batch_optimized(self, evaluate_data, batch_size=32):
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
        
                                       
        temp = [0] * 100
        temp[0] = 1
        ratings = torch.FloatTensor(temp)
        
        if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            ratings = ratings.cuda()
        
        all_test_scores = []
        all_negative_scores = []
        all_loss = {}
        
                                   
        num_users = len(test_users)
        
                
        for batch_start in range(0, num_users, batch_size):
            batch_end = min(batch_start + batch_size, num_users)
            batch_users = list(range(batch_start, batch_end))
            
                             
            batch_user_models = {}
            for user in batch_users:
                user_model = copy.deepcopy(self.model)
                user_param_dict = copy.deepcopy(self.model.state_dict())
                if user in self.client_model_params.keys():
                    for key in self.client_model_params[user].keys():
                        user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
                user_model.load_state_dict(user_param_dict)
                user_model.eval()
                batch_user_models[user] = user_model
            
                  
            with torch.no_grad():
                batch_test_scores = []
                batch_negative_scores = []
                
                for user in batch_users:
                    user_model = batch_user_models[user]
                    
                                
                    test_user = test_users[user: user + 1]
                    test_item = test_items[user: user + 1]
                    negative_user = negative_users[user * 99: (user + 1) * 99]
                    negative_item = negative_items[user * 99: (user + 1) * 99]
                    
                                    
                    test_score = user_model(test_item)
                    negative_score = user_model(negative_item)
                    
                    batch_test_scores.append(test_score)
                    batch_negative_scores.append(negative_score)
                    
                                  
                    ratings_pred = torch.cat((test_score, negative_score))
                    loss = self.crit(ratings_pred.view(-1), ratings)
                    all_loss[user] = loss.item()
                
                        
                if batch_test_scores:
                    batch_test_tensor = torch.cat(batch_test_scores)
                    batch_negative_tensor = torch.cat(batch_negative_scores)
                    all_test_scores.append(batch_test_tensor)
                    all_negative_scores.append(batch_negative_tensor)
            
                               
            for user_model in batch_user_models.values():
                del user_model
            batch_user_models.clear()
            
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
                   
        if all_test_scores:
            test_scores = torch.cat(all_test_scores)
            negative_scores = torch.cat(all_negative_scores)
        else:
                   
            test_scores = torch.tensor([])
            negative_scores = torch.tensor([])
        
                          
        if self.config['use_cuda'] is True:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()
        
                        
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio, ndcg = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        
        return hit_ratio, ndcg, all_loss

    def fed_evaluate(self, evaluate_data):
                                
        actual_num_users = len(evaluate_data[0])                 
                                 
        if self.config['use_cuda'] and actual_num_users > 100:
            batch_size = min(32, max(8, actual_num_users // 100))           
            return self.fed_evaluate_batch_optimized(evaluate_data, batch_size)
        else:
                                
            return self.fed_evaluate_original(evaluate_data)
    
    def fed_evaluate_original(self, evaluate_data):
        test_users, test_items = evaluate_data[0], evaluate_data[1]
        negative_users, negative_items = evaluate_data[2], evaluate_data[3]
        temp = [0] * 100
        temp[0] = 1
        ratings = torch.FloatTensor(temp)
        if self.config['use_cuda'] is True:
            test_users = test_users.cuda()
            test_items = test_items.cuda()
            negative_users = negative_users.cuda()
            negative_items = negative_items.cuda()
            ratings = ratings.cuda()
        
        test_scores = None
        negative_scores = None
        all_loss = {}
                        
        num_users = len(test_users)
        for user in range(num_users):
            user_model = copy.deepcopy(self.model)
            user_param_dict = copy.deepcopy(self.model.state_dict())
            if user in self.client_model_params.keys():
                for key in self.client_model_params[user].keys():
                    user_param_dict[key] = copy.deepcopy(self.client_model_params[user][key].data).cuda()
            user_model.load_state_dict(user_param_dict)
            user_model.eval()
            with torch.no_grad():
                test_user = test_users[user: user + 1]
                test_item = test_items[user: user + 1]
                negative_user = negative_users[user * 99: (user + 1) * 99]
                negative_item = negative_items[user * 99: (user + 1) * 99]
                test_score = user_model(test_item)
                negative_score = user_model(negative_item)
                if user == 0:
                    test_scores = test_score
                    negative_scores = negative_score
                else:
                    test_scores = torch.cat((test_scores, test_score))
                    negative_scores = torch.cat((negative_scores, negative_score))
                ratings_pred = torch.cat((test_score, negative_score))
                loss = self.crit(ratings_pred.view(-1), ratings)
            all_loss[user] = loss.item()
        if self.config['use_cuda'] is True:
            test_users = test_users.cpu()
            test_items = test_items.cpu()
            test_scores = test_scores.cpu()
            negative_users = negative_users.cpu()
            negative_items = negative_items.cpu()
            negative_scores = negative_scores.cpu()
        self._metron.subjects = [test_users.data.view(-1).tolist(),
                                 test_items.data.view(-1).tolist(),
                                 test_scores.data.view(-1).tolist(),
                                 negative_users.data.view(-1).tolist(),
                                 negative_items.data.view(-1).tolist(),
                                 negative_scores.data.view(-1).tolist()]
        hit_ratio, ndcg = self._metron.cal_hit_ratio(), self._metron.cal_ndcg()
        
        return hit_ratio, ndcg, all_loss

    def save(self, alias, epoch_id, hit_ratio, ndcg):
        assert hasattr(self, 'model'), 'Please specify the exact model !'
        
                           
        alias = alias if alias is not None else "model"
        epoch_id = epoch_id if epoch_id is not None else 0
        hit_ratio = hit_ratio if hit_ratio is not None else 0.0
        ndcg = ndcg if ndcg is not None else 0.0
        
        model_dir = self.config['model_dir'].format(alias, epoch_id, hit_ratio, ndcg)
        save_checkpoint(self.model, model_dir) 