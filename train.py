import pandas as pd
import numpy as np
import datetime
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
from data import SampleGenerator
from utils import *
import logging

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

                                    
parser = argparse.ArgumentParser()
parser.add_argument('--alias', type=str, default='gpfedrec_topk_ef21')
parser.add_argument('--clients_sample_ratio', type=float, default=1)
parser.add_argument('--clients_sample_num', type=int, default=0)
parser.add_argument('--num_round', type=int, default=100)
parser.add_argument('--local_epoch', type=int, default=1)
parser.add_argument('--neighborhood_size', type=int, default=0)
parser.add_argument('--neighborhood_threshold', type=float, default=1.)
parser.add_argument('--mp_layers', type=int, default=2)
parser.add_argument('--similarity_metric', type=str, default='cosine')

                                     
parser.add_argument('--n_clusters', type=int, default=10, help='number of clusters')

        
parser.add_argument('--privacy_method', type=str, default='differential_privacy',
                    choices=['differential_privacy', 'none'],
                    help='privacy method: differential privacy or none')
parser.add_argument('--dp', type=float, default=1e-6)

                
parser.add_argument('--reg', type=float, default=1.0)
parser.add_argument('--adaptive_reg', type=str, default='user', choices=['none', 'user'], 
                    help='use user-adaptive regularization in GPFedRec-TopkEF21')
parser.add_argument('--reg_min', type=float, default=0.1, help='minimum regularization coefficient')
parser.add_argument('--reg_max', type=float, default=2.0, help='maximum regularization coefficient')

parser.add_argument('--lr_eta', type=int, default=80)
parser.add_argument('--batch_size', type=int, default=256)
parser.add_argument('--optimizer', type=str, default='sgd')
parser.add_argument('--lr', type=float, default=0.1)
parser.add_argument('--dataset', type=str, default='100k')
parser.add_argument('--num_users', type=int)
parser.add_argument('--num_items', type=int)
parser.add_argument('--latent_dim', type=int, default=32)
                                                           
parser.add_argument('--num_negative', type=int, default=4)
parser.add_argument('--layers', type=str, default='64, 32, 16, 8')
                                                                      
parser.add_argument('--l2_regularization', type=float, default=0.)
parser.add_argument('--use_cuda', type=bool, default=True)
parser.add_argument('--device_id', type=int, default=0)
parser.add_argument('--model_dir', type=str, default='checkpoints/{}_Epoch{}_HR{:.4f}_NDCG{:.4f}.model')

parser.add_argument('--topk_ratio', type=float, default=0.2)
parser.add_argument('--disable_ef21', type=str2bool, nargs='?', const=True, default=False)
parser.add_argument('--fast_clustering_frequency', type=int, default=10, 
                    help='fast clustering update frequency (every N rounds)')
parser.add_argument('--standard_clustering_frequency', type=int, default=20,
                    help='standard clustering update frequency (every N rounds)')
parser.add_argument('--warmup_rounds', type=int, default=999)

        
parser.add_argument('--enable_sampling_optimization', type=str2bool, nargs='?', const=True, default=True,
                    help='enable clustering sampling optimization')
parser.add_argument('--max_clustering_users', type:int, default=1000,
                    help='max users in clustering')
parser.add_argument('--cluster_sample_ratio', type=float, default=0.1,
                    help='sampling ratio inside clusters')
parser.add_argument('--min_cluster_sample', type=int, default=5,
                    help='minimum samples per cluster')

        
parser.add_argument('--enable_early_stopping', type=str2bool, nargs='?', const=True, default=False,
                    help='enable early stopping to avoid overfitting')
parser.add_argument('--early_stopping_patience', type=int, default=20,
                    help='early stopping patience: consecutive rounds without improvement')
parser.add_argument('--early_stopping_metric', type=str, default='both', choices=['hr', 'ndcg', 'both'],
                    help='metric monitored by early stopping')
parser.add_argument('--early_stopping_min_delta', type=float, default=0.0001,
                    help='minimum improvement threshold')
parser.add_argument('--early_stopping_mode', type=str, default='max', choices=['max', 'min'],
                    help='early stopping mode')
parser.add_argument('--early_stopping_min_rounds', type=int, default=50,
                    help='minimum rounds before early stopping can trigger')

args = parser.parse_args()

config = vars(args)
config['aggregation_method'] = 'clustering_then_graph'

if len(config['layers']) > 1:
    config['layers'] = [int(item) for item in config['layers'].split(',')]
else:
    config['layers'] = int(config['layers'])
    
if config['dataset'] == 'ml-1m':
    config['num_users'] = 6040
    config['num_items'] = 3706
elif config['dataset'] == '100k':
    config['num_users'] = 943
    config['num_items'] = 1682
elif config['dataset'] == 'lastfm-2k':
    config['num_users'] = 1892
    config['num_items'] = 17632
elif config['dataset'] == 'hetrec2011-ml-2k':
    config['num_users'] = 2113
    config['num_items'] = 10109
elif config['dataset'] == 'douban':
    config['num_users'] = 600384
    config['num_items'] = 68471
else:
    pass

if __name__ == "__main__":
    def generate_log_filename(config):
        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')
        
        privacy_part = config['privacy_method']
        if config['privacy_method'] == 'none':
            privacy_part = 'no_privacy'
        elif config['privacy_method'] == 'differential_privacy':
            privacy_part = f"differential_privacy{config['dp']}"
            
        topk_ratio = config.get('topk_ratio', 0.1)
        topk_part = f"topk{topk_ratio}"
        topk_part = f"full_{topk_part}"
        
        fast_freq = config.get('fast_clustering_frequency', 5)
        standard_freq = config.get('standard_clustering_frequency', 20)
        topk_part = f"{topk_part}_fast{fast_freq}_std{standard_freq}"
        
        if config.get('disable_ef21', False):
            topk_ef21_part = f"_{topk_part}_noef21"
        else:
            topk_ef21_part = f"_{topk_part}_ef21"
        
        aggregation_part = f"clustering_{config['n_clusters']}"
        ratio_part = f"client{config['clients_sample_ratio']}"
        dim_part = f"dim{config['latent_dim']}"
        
        filename = (f"{config['dataset']}_{config['adaptive_reg']}_{aggregation_part}_"
                   f"{privacy_part}{topk_ef21_part}_{ratio_part}_{dim_part}_lr{config['lr']}_r{config['num_round']}_"
                   f"mp{config['mp_layers']}_{timestamp}.txt")
        
        return filename
    
    log_filename = generate_log_filename(config)
    path = 'logs/'
    logname = os.path.join(path, log_filename)
    initLogging(logname)
    
    logging.info(f"Start training: dataset {config['dataset']}")

    from engine import FedEngine
    engine = FedEngine(config)

                     
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(script_dir, "data", config['dataset'], "ratings.dat")
    
                
    if not os.path.exists(dataset_dir):
        print(f">> Data file not found: {dataset_dir}")
        print(f"CWD: {os.getcwd()}")
        print(f"Script dir: {script_dir}")
        print(f"Trying to locate data file...")
        
                   
        possible_paths = [
            os.path.join(script_dir, "data", config['dataset'], "ratings.dat"),
            os.path.join(os.getcwd(), "data", config['dataset'], "ratings.dat"),
            os.path.join(script_dir, "..", "data", config['dataset'], "ratings.dat"),
            f"data/{config['dataset']}/ratings.dat",
            f"./data/{config['dataset']}/ratings.dat"
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                dataset_dir = path
                print(f">> Found data file: {dataset_dir}")
                break
        else:
            raise FileNotFoundError(f"Cannot find data file {config['dataset']}/ratings.dat; please check existence")
    
    print(f">> Using data file: {dataset_dir}")
    
    if config['dataset'] == "ml-1m":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif config['dataset'] == "100k":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif config['dataset'] == "lastfm-2k":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'],  engine='python')
    elif config['dataset'] == "hetrec2011-ml-2k":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    elif config['dataset'] == "douban":
        rating = pd.read_csv(dataset_dir, sep=",", header=None, names=['uid', 'mid', 'rating', 'timestamp'], engine='python')
    else:
        pass

    user_id = rating[['uid']].drop_duplicates().reindex()
    user_id['userId'] = np.arange(len(user_id))
    rating = pd.merge(rating, user_id, on=['uid'], how='left')
    item_id = rating[['mid']].drop_duplicates()
    item_id['itemId'] = np.arange(len(item_id))
    rating = pd.merge(rating, item_id, on=['mid'], how='left')
    rating = rating[['userId', 'itemId', 'rating', 'timestamp']]

    sample_generator = SampleGenerator(ratings=rating)
    validate_data = sample_generator.validate_data
    test_data = sample_generator.test_data

    hit_ratio_list = []
    ndcg_list = []
    val_hr_list = []
    val_ndcg_list = []
    
               
    best_hr = 0.0
    best_ndcg = 0.0
    best_hr_round = 0
    best_ndcg_round = 0
    
              
    early_stopping_counter = 0
    best_val_metric = 0.0 if config.get('early_stopping_mode', 'max') == 'max' else float('inf')
    best_val_hr = 0.0
    best_val_ndcg = 0.0
    early_stopped = False
    early_stop_round = -1
    
    if config.get('enable_early_stopping', True):
        logging.info(f"Early stopping enabled (patience: {config.get('early_stopping_patience', 20)} rounds)")

    for round in range(config['num_round']):
        logging.info('Round {} starts'.format(round))

        all_train_data = sample_generator.store_all_train_data(config['num_negative'])
        tr_loss = engine.fed_train_a_round(all_train_data, round_id=round)

        hit_ratio, ndcg, te_loss = engine.fed_evaluate(test_data)
                           
        hit_ratio = hit_ratio if hit_ratio is not None else 0.0
        ndcg = ndcg if ndcg is not None else 0.0
        
        logging.info('[Testing Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, hit_ratio, ndcg))
        hit_ratio_list.append(hit_ratio)
        ndcg_list.append(ndcg)
        
                     
        if hit_ratio > best_hr:
            best_hr = hit_ratio
            best_hr_round = round
        if ndcg > best_ndcg:
            best_ndcg = ndcg
            best_ndcg_round = round

        val_hit_ratio, val_ndcg, v_loss = engine.fed_evaluate(validate_data)
                           
        val_hit_ratio = val_hit_ratio if val_hit_ratio is not None else 0.0
        val_ndcg = val_ndcg if val_ndcg is not None else 0.0
        
        logging.info('[Validating Epoch {}] HR = {:.4f}, NDCG = {:.4f}'.format(round, val_hit_ratio, val_ndcg))
        val_hr_list.append(val_hit_ratio)
        val_ndcg_list.append(val_ndcg)
        
                
        if config.get('enable_early_stopping', True):
                         
            current_val_metric = None
            metric_name = config.get('early_stopping_metric', 'both')
            min_delta = config.get('early_stopping_min_delta', 0.0001)
            improved = False
            
            if metric_name == 'hr':
                current_val_metric = val_hit_ratio
                if current_val_metric > best_val_metric + min_delta:
                    improved = True
                    best_val_metric = current_val_metric
                    best_val_hr = val_hit_ratio
                    best_val_ndcg = val_ndcg
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
            elif metric_name == 'ndcg':
                current_val_metric = val_ndcg
                if current_val_metric > best_val_metric + min_delta:
                    improved = True
                    best_val_metric = current_val_metric
                    best_val_hr = val_hit_ratio
                    best_val_ndcg = val_ndcg
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
            elif metric_name == 'both':
                                        
                hr_improved = val_hit_ratio > best_val_hr + min_delta
                ndcg_improved = val_ndcg > best_val_ndcg + min_delta
                
                if hr_improved or ndcg_improved:
                    improved = True
                           
                    if hr_improved:
                        best_val_hr = val_hit_ratio
                    if ndcg_improved:
                        best_val_ndcg = val_ndcg
                                    
                    best_val_metric = (best_val_hr + best_val_ndcg) / 2.0
                    early_stopping_counter = 0
                else:
                    early_stopping_counter += 1
            
                        
            patience = config.get('early_stopping_patience', 20)
            min_rounds = config.get('early_stopping_min_rounds', 50)
            
                    
            if early_stopping_counter >= patience and round >= min_rounds:
                early_stopped = True
                early_stop_round = round
                logging.info(f'Early stopping triggered at round {round} after {patience} rounds without improvement')
                
                break

                             
    best_test_hr = max(hit_ratio_list) if hit_ratio_list else 0.0
    best_test_ndcg = max(ndcg_list) if ndcg_list else 0.0
    final_hr = hit_ratio_list[-1] if hit_ratio_list else 0.0
    final_ndcg = ndcg_list[-1] if ndcg_list else 0.0
    
                      
    logging.info(f"Best test: HR@10={best_test_hr:.4f} (round {best_hr_round}), NDCG@10={best_test_ndcg:.4f} (round {best_ndcg_round})")
    logging.info(f"Final test: HR@10={final_hr:.4f}, NDCG@10={final_ndcg:.4f} (round {len(hit_ratio_list)-1})")
    
               
    if hit_ratio_list:
        best_hr_idx = hit_ratio_list.index(best_test_hr)
        best_ndcg_idx = ndcg_list.index(best_test_ndcg)
        convergence_analysis = f"Convergence: best HR@10 at round {best_hr_idx}, best NDCG@10 at round {best_ndcg_idx}"
        logging.info(convergence_analysis)
    
            
    if config.get('enable_early_stopping', True):
        if early_stopped:
            saved_rounds = config['num_round'] - len(hit_ratio_list)
            logging.info(f"Early stopping saved: {saved_rounds} rounds ({saved_rounds/config['num_round']*100:.1f}%)")
        else:
            logging.info(f"Training finished: early stopping not triggered")

    current_time = datetime.datetime.now().strftime('%Y-%m-%d %H-%M-%S')
    result_str = current_time + '-topk_ef21-hr:' + str(final_hr) + '-ndcg:' + str(final_ndcg)

    file_name = "sh_result/"+'-'+config['dataset']+".txt"
    
                  
    import os
    result_dir = os.path.dirname(file_name)
    if result_dir and not os.path.exists(result_dir):
        try:
            os.makedirs(result_dir, exist_ok=True)
            print(f">> Created result directory: {result_dir}")
        except Exception as e:
            print(f">> Failed to create result directory: {result_dir}, error: {e}")
                                    
            file_name = os.path.basename(file_name)
            print(f">> Will create result file in current directory: {file_name}")
    
    try:
        with open(file_name, 'a') as file:
            file.write(result_str + '\n')
        print(f">> Result saved: {file_name}")
    except Exception as e:
        print(f">> Failed to save result: {e}")
                   
        try:
            backup_file = f"result_backup_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
            with open(backup_file, 'w') as file:
                file.write(result_str + '\n')
            print(f">> Result saved to backup file: {backup_file}")
        except Exception as backup_e:
            print(f">> Backup save failed as well: {backup_e}")