from .dataset import dataset
from dgl.data.fraud import FraudDataset, FraudAmazonDataset
from dgl.data.citation_graph import CoraGraphDataset, CiteseerGraphDataset, PubmedGraphDataset
import numpy as np
from scipy import sparse as sp
import torch
import dgl
import os.path as osp
from torch.utils.data import Dataset, Subset, DataLoader
from dgl.dataloading import DataLoader as DGLDataLoader
from dgl.dataloading import (
	MultiLayerFullNeighborSampler,
	NeighborSampler,
)
import torch as th
from dgl.data.utils import load_graphs, save_graphs
from sklearn.model_selection import train_test_split
from dgl import backend as F
from dgl import AddSelfLoop, RowFeatNormalizer
from dgl import transforms as T
#from utils.utils import normalize_sparse_adj
import multiprocessing as mp
import networkx as nx
from utils.constants import VERY_SMALL_NUMBER, INF
device = "cuda" if torch.cuda.is_available() else "cpu"



def single_source_shortest_path_length_range(graph, node_range, cutoff):
    
    dists_dict = {}
    for node in node_range:
        dists_dict[node] = nx.single_source_shortest_path_length(graph, node, cutoff)   # unweighted

    return dists_dict


def merge_dicts(dicts):
    result = {}
    for dictionary in dicts:
        result.update(dictionary)
    return result


class DatasetHelper(dataset):
    data = None
    dataset_source_folder_path = None
    dataset_source_file_name = None
    mask = None
    feat_transform = None
    recache = False

    def __init__(self, config, dName=None, dDescription=None):
        super().__init__(dName, dDescription)
        self.config = config
        self.num_anchors = 0
        self.anchor_node_list = []
        self.anchor_sets = []
        self.adj_matrices = {}
        self.the_shortest_path_dist_anchor = None
        self.group_pagerank = None


    def process_relation(self, data, relations_to_keep):
        # 打印要保留的关系列表
        print("Relations to keep:", relations_to_keep)
        
        # 创建新的数据字典，只包含要保留的关系
        new_data_dict = {}
        for rel in data.canonical_etypes:
            if rel[1] in relations_to_keep:  # 只保留在 relations_to_keep 中的关系
                src, dst = data.edges(etype=rel)
                new_data_dict[rel] = (src, dst)
        
        # 创建新的异构图
        new_hetero_g = dgl.heterograph(new_data_dict)
        new_hetero_g.ndata['feature']    = data.ndata['feature']
        new_hetero_g.ndata['label']    = data.ndata['label']
        new_hetero_g.ndata['train_mask'] = data.ndata["train_mask"] 
        new_hetero_g.ndata['val_mask']   = data.ndata["valid_mask"]   
        new_hetero_g.ndata['test_mask']   =   data.ndata["test_mask"]            

        return new_hetero_g
  

    def get_gpr(self, nodes):
        if not isinstance(nodes, np.ndarray):
            nodes = np.array(nodes)        
        gpr = {}
        for relation, gpr_matrix in self.group_pagerank.items():
            gpr_matrix_cpu = gpr_matrix.cpu()
            gpr[relation] = gpr_matrix_cpu[nodes].to(gpr_matrix.device)
        return gpr    

    def save_group_pagerank(self, file_path):
        torch.save(self.group_pagerank, file_path)  

    def load_gpr(self, file_path):
        self.group_pagerank = torch.load(file_path)


    def get_group_pagerank(self, nodes):
        if self.group_pagerank is None:
            raise ValueError("Group pagerank have not been loaded.")
        
        if not isinstance(nodes, np.ndarray):
            nodes = np.array(nodes)        
        gpr = {}
        for relation, grouppr_matrix in self.group_pagerank.items():
            grouppr_matrix_cpu = grouppr_matrix.cpu()
            gpr[relation] = grouppr_matrix_cpu[nodes].to(grouppr_matrix.device)
        return gpr
    
    def update_pagerank(self):
        """
        Method to update the group PageRank values during training.
        """
        # Recalculate PageRank after some training or graph changes
        self.group_pagerank = self.cal_group_pagerank(self.adj_matrices, self.data, 0.85)
        # Save the updated pagerank
        self.save_group_pagerank(self.config['group_pagerank_file'])
        torch.cuda.empty_cache()


    def load(self):
        homo = self.config.get('homo', False)
        self.train_set, self.val_set, self.test_set = (None, None, None)
        
        if self.dataset_name in ['amazon', 'yelp']:
            dataset = FraudDataset(name=self.dataset_name,
                                   raw_dir = self.dataset_source_folder_path,
                                   train_size=self.config['train_size'],
                                   val_size=self.config['val_size'],
                                   random_seed=self.config['dataset_seed'], 
                                   force_reload=self.config['force_reload'])

        elif self.dataset_name in ['comp']:
            dataset = dgl.load_graphs('/mnt/disk3/syd-22/syd/PMP/datasets/comp.dgl')[0]
            


        data = dataset[0]
        
        if self.dataset_name in ['comp']:
            data = self.process_relation(data, relations_to_keep = ['invest_bc2bc', 'provide_bc2bc', 'sale_bc2bc'])

        norm = self.config['norm_feat']
        # Feature tensor dtpye is float64, change it to float32
        data.ndata['feature'] = torch.from_numpy(self.row_normalize(data.ndata['feature'], dtype=np.float32)) if norm else data.ndata['feature'].float()            

        relations =list(data.etypes)  # relation name


        if self.config['add_self_loop']:
            for etype in relations:
                data = dgl.remove_self_loop(data, etype=etype)
                data = dgl.add_self_loop(data, etype=etype)
            print('add self loops')
        
        #data赋值
        self.config_data(data, dataset)


        self.adj_matrices = self.get_adj(data) #data==self.data
        self.adj_matrices = self.normalize_adj_torch(self.adj_matrices)

        #Calculate group pagerank
        torch.cuda.empty_cache()
        self.group_pagerank = self.cal_group_pagerank(self.adj_matrices, data, 0.85)
        self.save_group_pagerank(self.config['group_pagerank_file'])
        torch.cuda.empty_cache()



        if self.config['model'] in ['MimbFD']:
            full_relations = data.canonical_etypes  # [('review', 'net_rsr', 'review'), ('review', 'net_rtr', 'review'), ('review', 'net_rur', 'review')]
            sampled_neighbors = self.config['sampled_neighbors']
            train_fanouts = [] 
            for i in range(self.config['n_layer']):
                train_fanouts.append({etype: sampled_neighbors[i] for etype in full_relations})
            label_unk = (torch.ones(self.num_nodes)*2).long() #初始化每个标签为2
            label_unk[self.train_nid] = self.labels[self.train_nid]  # train benign nodes label = 0 train fraud nodes label = 1 others=2
            self.data.ndata['label_unk'] = label_unk

            if self.config.get('full_neighbors', False):
                sampler = MultiLayerFullNeighborSampler(num_layers=self.config['n_layer'])
            else:
                sampler = NeighborSampler(train_fanouts if not self.config['homo'] else sampled_neighbors,
                                          prefetch_node_feats=["feature"],
                                          prefetch_labels=["label"]) 
            
            self.train_loader, self.val_loader, self.test_loader = self.get_DGLloader(self.data, sampler)
     
    def get_adj(self, data):
        adj_matrices = {}
        for etype in data.canonical_etypes:

            nx_graph = dgl.to_networkx(data[etype])
            adj = nx.adjacency_matrix(nx_graph)
            adj = adj + sp.eye(adj.shape[0])
            adj_norm = normalize_sparse_adj(adj)
            adj_norm = torch.Tensor(adj_norm.todense())
            adj_matrices[etype] = adj_norm
        return adj_matrices


    def get_DGLloader(self, data, sampler):
        train_loader = DGLDataLoader(data,
                                     self.train_nid,
                                     sampler,
                                     batch_size = self.config['batch_size'],
                                     shuffle = True,
                                     drop_last = False,
                                    #  device=torch.cuda.current_device(),
                                     num_workers=8)
        val_loader   = DGLDataLoader(data,
                                     self.val_nid,
                                     sampler,
                                     batch_size = self.config.get('val_batch_size', self.config['batch_size']),
                                     shuffle=False,
                                     drop_last=False,
                                    #  device=torch.cuda.current_device(),
                                     num_workers=8)
        test_loader  = DGLDataLoader(data,
                                     self.test_nid,
                                     sampler,
                                     batch_size = self.config.get('test_batch_size', self.config['test_batch_size']),
                                     shuffle=False,
                                     drop_last=False,
                                    #  device=torch.cuda.current_device(),
                                     worker_init_fn = lambda id: np.random.seed(1234),
                                     num_workers=0)
        return train_loader, val_loader, test_loader

    def get_data_loader(self, data_sets):
        train_set, val_set, test_set = data_sets
        train_loader = DataLoader(train_set, batch_size = self.config['batch_size'], 
                                                shuffle = True,
                                              drop_last = False,            
                                            num_workers = 0)
        val_loader   = DataLoader(val_set,   batch_size = self.config['batch_size'], 
                                                shuffle = False,
                                              drop_last = False, 
                                            num_workers = 0)
        test_loader  = DataLoader(test_set,  batch_size = self.config['batch_size'], 
                                                shuffle = False,
                                              drop_last = False, 
                                            num_workers = 0)
        return train_loader, val_loader, test_loader
        
        
    def row_normalize(self, mx, dtype=np.float32):
        r"""Row-normalize sparse matrix.
        Reference: <https://github.com/williamleif/graphsage-simple>
        
        Parameters
        ----------
        mx : np.ndarray
            Feature matrix of all nodes.
        dtype : np.dtype
            Data type for normalized features. Default=np.float32

        Return : np.ndarray
            Normalized features.
        """
        rowsum    = np.array(mx.sum(1)) + 0.01
        r_inv     = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.0
        r_mat_inv = sp.diags(r_inv)
        mx        = r_mat_inv.dot(mx)
        
        return mx.astype(dtype)


    def split_dataset(self, nodes_dataset):
        nodes_dataset = FDDataset(nodes_dataset, self.labels)
        train_set     = Subset(nodes_dataset, self.train_nid)  # train_dataset
        val_set       = Subset(nodes_dataset, self.val_nid)      # val_dataset
        test_set      = Subset(nodes_dataset, self.test_nid)    # test_dataset
        return train_set, val_set, test_set

    def config_data_C(self, data, dataset):
        self.data = data
        self.dataset = dataset
        self.train_mask      = data.ndata['train_mask']
        self.val_mask        = data.ndata['val_mask']
        self.test_mask       = data.ndata['test_mask']
        self.train_nid       = torch.LongTensor(torch.nonzero(self.train_mask, as_tuple=True)[0])
        self.val_nid         = torch.LongTensor(torch.nonzero(self.val_mask, as_tuple=True)[0])
        self.test_nid        = torch.LongTensor(torch.nonzero(self.test_mask, as_tuple=True)[0])
        self.num_classes     = dataset.num_classes
        self.feat            = data.ndata['feat']
        self.labels          = data.ndata['label']
        self.feat_dim        = self.feat.shape[1]
        self.num_nodes       = data.num_nodes()


    def config_data(self, data, dataset):
        self.data            = data
        self.dataset         = dataset
        self.train_mask      = data.ndata['train_mask']
        self.val_mask        = data.ndata["val_mask"]
        self.test_mask       = data.ndata['test_mask']
        self.train_nid       = torch.LongTensor(torch.nonzero(self.train_mask, as_tuple=True)[0])
        self.val_nid         = torch.LongTensor(torch.nonzero(self.val_mask, as_tuple=True)[0])
        self.test_nid        = torch.LongTensor(torch.nonzero(self.test_mask, as_tuple=True)[0])
        self.num_classes     = data.ndata['label'].max().item() + 1
        self.relations       = list(data.etypes)
        self.num_relations   = len(data.etypes)
        self.feat            = data.ndata['feature']  
        self.feat_dim        = self.feat.shape[1]      
        self.labels          = data.ndata['label'].squeeze().long()
        self.num_nodes       = self.labels.shape[0]
        print(f"[Global] Dataset <{self.dataset_name}> Overview\n"
        #   f"\tAverage in-degree {sum(self.data.in_degrees):>6}, Average out-degree {sum(self.data.out_degrees):>6} \n"
          f"\t Num Edges {data.number_of_edges():>6}\n"
          f"\t Num Features {self.feat_dim:>6}\n"
          f"\tEntire (fraud/total) {torch.sum(self.labels):>6} / {self.labels.shape[0]:<6}\n"
          f"\tTrain  (fraud/total) {torch.sum(self.labels[self.train_nid]):>6} / {self.labels[self.train_nid].shape[0]:<6}\n"
          f"\tValid  (fraud/total) {torch.sum(self.labels[self.val_nid]):>6} / {self.labels[self.val_nid].shape[0]:<6}\n"
          f"\tTest   (fraud/total) {torch.sum(self.labels[self.test_nid]):>6} / {self.labels[self.test_nid].shape[0]:<6}\n")


    



    def cal_group_pagerank(self, adj, data_loader, pagerank_prob):
        #print("start gpr")
        gpr_matrices={}
        for etype in adj.keys():   
            num_nodes = self.num_nodes
            num_classes = self.num_classes

            labeled_list = [0 for _ in range(num_classes)]
            labeled_node = [[] for _ in range(num_classes)]
            labeled_node_list = []

            train_mask = data_loader.ndata['train_mask']
            train_nid  = torch.LongTensor(torch.nonzero(train_mask, as_tuple=True)[0])
            label = data_loader.ndata['label']


            for iter1 in train_nid:
                iter_label = label[iter1]
                labeled_node[iter_label].append(iter1)
                labeled_list[iter_label] += 1
                labeled_node_list.append(iter1)


            A = adj[etype].detach()
            A_hat = A.to(device) + torch.eye(A.size(0)).to(device)
            D = torch.sum(A_hat, 1)
            D_inv = torch.eye(num_nodes).to(device)

            for iter in range(num_nodes):
                if (D[iter] == 0):
                    D[iter] = VERY_SMALL_NUMBER
                D_inv[iter][iter] = 1.0 / D[iter]
            D = D_inv.sqrt().to(device)

            A_hat = torch.mm(torch.mm(D, A_hat), D)
            temp_matrix = torch.eye(A.size(0)).to(device) - pagerank_prob * A_hat
            temp_matrix = temp_matrix.cpu().numpy()
            temp_matrix_inv = np.linalg.inv(temp_matrix).astype(np.float32)

            inv = torch.from_numpy(temp_matrix_inv).to(device)
            P = (1 - pagerank_prob) * inv
   
            I_star = torch.zeros(num_nodes)

            for class_index in range(num_classes):
                Lc = labeled_list[class_index]
                Ic = torch.zeros(num_nodes)
                Ic[torch.tensor(labeled_node[class_index])] = 1.0 / Lc
                if class_index == 0:
                    I_star = Ic
                if class_index != 0:
                    I_star = torch.vstack((I_star,Ic))

            I_star = I_star.transpose(-1, -2).to(device)

            Z = torch.mm(P, I_star)
            gpr_matrices[etype] = Z
        return gpr_matrices 


    def normalize_adj_torch(self, adj_matrices):

        def normalize_single_adj(mx):
                rowsum = mx.sum(1)
                r_inv_sqrt = torch.pow(rowsum, -0.5).flatten()
                r_inv_sqrt[torch.isinf(r_inv_sqrt)] = 0.
                r_mat_inv_sqrt = torch.diag(r_inv_sqrt)
                mx = torch.matmul(mx, r_mat_inv_sqrt)
                mx = torch.transpose(mx, 0, 1)
                mx = torch.matmul(mx, r_mat_inv_sqrt)
                return mx

        normalized_adj_matrices = {relation: normalize_single_adj(adj) for relation, adj in adj_matrices.items()}

        return normalized_adj_matrices

    
import scipy.sparse as sp


def normalize_sparse_adj(mx):
    rowsum = np.array(mx.sum(1))
    r_inv_sqrt = np.power(rowsum, -0.5).flatten()
    r_inv_sqrt[np.isinf(r_inv_sqrt)] = 0.
    r_mat_inv_sqrt = sp.diags(r_inv_sqrt)
    return mx.dot(r_mat_inv_sqrt).transpose().dot(r_mat_inv_sqrt)

def create_sparse_adj(g, etype):
    adj = g.adj_external(scipy_fmt='coo', etype=etype)
    indices = th.tensor([adj.row, adj.col], dtype=th.long)
    values = th.tensor(adj.data, dtype=th.float32)
    shape = adj.shape
    return th.sparse.FloatTensor(indices, values, th.Size(shape))

class FDDataset(Dataset):
    def __init__(self, data, labels):
        super(FDDataset, self).__init__()
        # (N,S,E)
        self.data = data
        self.labels = labels
        self.n_samples = labels.shape[0]

    def __getitem__(self, idx: torch.LongTensor):
        batch_seq = self.data[idx]
        batch_labels = self.labels[idx]
        return batch_seq, batch_labels

    def __len__(self):
        return self.n_samples