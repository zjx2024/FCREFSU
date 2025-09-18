import math
import pandas as pd


class MetronAtK(object):
    def __init__(self, top_k):
        self._top_k = top_k
        self._subjects = None                                       

    @property
    def top_k(self):
        return self._top_k

    @top_k.setter
    def top_k(self, top_k):
        self._top_k = top_k

    @property
    def subjects(self):
        return self._subjects

    @subjects.setter
    def subjects(self, subjects):
        assert isinstance(subjects, list)
        test_users, test_items, test_scores = subjects[0], subjects[1], subjects[2]
        neg_users, neg_items, neg_scores = subjects[3], subjects[4], subjects[5]
                        
        test = pd.DataFrame({'user': test_users,
                             'test_item': test_items,
                             'test_score': test_scores})
                      
        full = pd.DataFrame({'user': neg_users + test_users,
                            'item': neg_items + test_items,
                            'score': neg_scores + test_scores})
        full = pd.merge(full, test, on=['user'], how='left')
                                                              
        full['rank'] = full.groupby('user')['score'].rank(method='first', ascending=False)
        full.sort_values(['user', 'rank'], inplace=True)
        self._subjects = full

    def cal_hit_ratio(self):
        try:
            if self._subjects is None or self._subjects.empty:
                return 0.0
                
            full, top_k = self._subjects, self._top_k
            top_k = full[full['rank']<=top_k]
            test_in_top_k =top_k[top_k['test_item'] == top_k['item']]                                       
            
            unique_users = full['user'].nunique()
            if unique_users == 0:
                return 0.0
                
            return len(test_in_top_k) * 1.0 / unique_users
        except Exception as e:
            print(f"Warning: cal_hit_ratio failed: {e}")
            return 0.0

    def cal_ndcg(self):
        try:
            if self._subjects is None or self._subjects.empty:
                return 0.0
                
            full, top_k = self._subjects, self._top_k
            top_k = full[full['rank']<=top_k]
            test_in_top_k = top_k[top_k['test_item'] == top_k['item']].copy()            
            
            if test_in_top_k.empty:
                return 0.0
                
            test_in_top_k.loc[:, 'ndcg'] = test_in_top_k['rank'].apply(lambda x: math.log(2) / math.log(1 + x))                         
            
            unique_users = full['user'].nunique()
            if unique_users == 0:
                return 0.0
                
            return test_in_top_k['ndcg'].sum() * 1.0 / unique_users
        except Exception as e:
            print(f"Warning: cal_ndcg failed: {e}")
            return 0.0
