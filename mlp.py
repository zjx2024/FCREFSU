import torch
import torch.nn as nn
import numpy as np
from utils import use_cuda, resume_checkpoint


class MLP(torch.nn.Module):
    def __init__(self, config):
        super(MLP, self).__init__()
        self.config = config
        self.num_users = config['num_users']
        self.num_items = config['num_items']
        self.latent_dim = config['latent_dim']

        self.embedding_user = torch.nn.Embedding(num_embeddings=1, embedding_dim=self.latent_dim)
        self.embedding_item = torch.nn.Embedding(num_embeddings=self.num_items, embedding_dim=self.latent_dim)

        self.fc_layers = torch.nn.ModuleList()
        for idx, (in_size, out_size) in enumerate(zip(config['layers'][:-1], config['layers'][1:])):
            self.fc_layers.append(torch.nn.Linear(in_size, out_size))

        self.affine_output = torch.nn.Linear(in_features=config['layers'][-1], out_features=1)
        self.logistic = torch.nn.Sigmoid()
        
               
        self.init_weight()

    def forward(self, item_indices):
        user_embedding = self.embedding_user(torch.LongTensor([0 for i in range(len(item_indices))]).cuda())
        item_embedding = self.embedding_item(item_indices)
        vector = torch.cat([user_embedding, item_embedding], dim=-1)                            
        for idx, _ in enumerate(range(len(self.fc_layers))):
            vector = self.fc_layers[idx](vector)
            vector = torch.nn.ReLU()(vector)
                                                     
                                                      
        logits = self.affine_output(vector)
        rating = self.logistic(logits)
        return rating

    def init_weight(self):
                               
        std_user = 1. / np.sqrt(self.num_users)
        std_item = 1. / np.sqrt(self.num_items)
        
        nn.init.normal_(self.embedding_user.weight, std=std_user)
        nn.init.normal_(self.embedding_item.weight, std=std_item)
        
                                       
        for layer in self.fc_layers:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        
                
        nn.init.xavier_uniform_(self.affine_output.weight)
        if self.affine_output.bias is not None:
            nn.init.zeros_(self.affine_output.bias)
