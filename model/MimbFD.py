# label imbalance enhanced
import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from dgl import function as fn
import tqdm
import math
from dgl.utils import check_eq_shape, expand_as_pair
from dgl.utils import check_eq_shape, expand_as_pair
from dgl.base import DGLError
from torch_geometric.nn.norm import GraphNorm, GraphSizeNorm
from torch import Tensor
from .base import MLP
device = "cuda" if torch.cuda.is_available() else "cpu"
class LISeq(nn.Module):
    ''' 
    An extension of nn.Sequential. 
    Args: 
        modlist an iterable of modules to add.
    '''
    def __init__(self, modlist):
        super().__init__()
        self.modlist = nn.ModuleList(modlist)

    def forward(self, *args, **kwargs):
        out, src = self.modlist[0](*args, **kwargs)
        for i in range(1, len(self.modlist)):
            if isinstance(self.modlist[i], LILinear):
                out, src = self.modlist[i](out, src)
            elif isinstance(self.modlist[i], nn.Dropout):
                out = self.modlist[i](out)
            elif isinstance(self.modlist[i], GraphNorm):
                out = self.modlist[i](out)
        return out

class LIMLP(nn.Module):
    '''
    Multi-Layer Perception.
    Args:
        tail_activation: whether to use activation function at the last layer.
        activation: activation function.
        gn: whether to use GraphNorm layer.
    '''
    def __init__(self,
                 input_channels: int,
                 hidden_channels: int,
                 output_channels: int,
                 num_layers: int,
                 batch_size: int, 
                 origin_infeat: int,
                 dropout=0,
                 tail_activation=False,
                 activation=nn.ReLU(inplace=True),
                 gn=False):
        super().__init__()
        modlist = []
        self.seq = None
        if num_layers == 1:
            modlist.append(LILinear(input_channels, output_channels, batch_size, origin_infeat))
            if tail_activation:
                if gn:
                    modlist.append(GraphNorm(output_channels))
                if dropout > 0:
                    modlist.append(nn.Dropout(p=dropout, inplace=True))
                modlist.append(activation)
            self.seq = LISeq(modlist)
        else:
            modlist.append(LILinear(input_channels, hidden_channels, batch_size, origin_infeat))
            for _ in range(num_layers - 2):
                if gn:
                    modlist.append(GraphNorm(hidden_channels))
                if dropout > 0:
                    modlist.append(nn.Dropout(p=dropout, inplace=True))
                modlist.append(activation)
                modlist.append(LILinear(hidden_channels, hidden_channels, batch_size, origin_infeat))
            if gn:
                modlist.append(GraphNorm(hidden_channels))
            if dropout > 0:
                modlist.append(nn.Dropout(p=dropout, inplace=True))
            modlist.append(activation)
            modlist.append(LILinear(hidden_channels, output_channels, batch_size, origin_infeat))
            if tail_activation:
                if gn:
                    modlist.append(GraphNorm(output_channels))
                if dropout > 0:
                    modlist.append(nn.Dropout(p=dropout, inplace=True))
                modlist.append(activation)
            self.seq = LISeq(modlist)

    def forward(self, x, h_self):
        return self.seq(x, h_self)

class LILinear(nn.Module):
    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(self, in_features: int, out_features: int, batch_size: int, origin_infeat: int, bias: bool = True,
                 device=None, dtype=None) -> None:
        factory_kwargs = {'device': device, 'dtype': dtype}
        super(LILinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight           = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        self.w_src            = nn.Parameter(torch.empty((self.in_features, 1), **factory_kwargs))
        self.trans_src        = nn.Linear(origin_infeat, in_features)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, **factory_kwargs))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.w_src, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor, src: Tensor) -> Tensor:
                   

        t_src = self.trans_src(src)   # (BS, in_dim) 

        trans_input = input * t_src   # (BS, in_dim)

        out = F.linear(trans_input, self.weight, self.bias)  # (BS, 1, in_dim) (BS, in_dim, out_dim)
        
        return out, src  # input is (batch_size,in_D)

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )


def agg_func(nodes):

    return {'neigh_fr': (nodes.mailbox['m'] * (nodes.mailbox['src_fake_label']==1).unsqueeze(-1)).sum(1),
            'neigh_be': (nodes.mailbox['m'] * (nodes.mailbox['src_fake_label']==0).unsqueeze(-1)).sum(1),
            'neigh_unk': (nodes.mailbox['m'] * (nodes.mailbox['src_fake_label']==2).unsqueeze(-1)).sum(1)}

def mp_func(edges):
    src_fake_label = edges.src['label_unk']
    # src =  edges.edges()[0]
    src = edges.src['_ID']  
    dst = edges.dst['_ID']
    return {'m': edges.src['h'], 'src': src, 'src_fake_label': src_fake_label}

class TMR(nn.Module):
    def __init__(
        self,
        in_feats,
        out_feats,
        num_anchors,
        aggregator_type,
        batch_size, 
        origin_infeat, 
        num_trans, 
        activation = nn.ReLU(),
        mlp_activation = nn.ReLU(inplace=True), 
        hid_feats = None,
        feat_drop=0.0,
        bias=True,
        norm=None,
    ):
        super(TMR, self).__init__()
        valid_aggre_types = {"mean", "gcn", "pool", "lstm"}
        if aggregator_type not in valid_aggre_types:
            raise DGLError(
                "Invalid aggregator_type. Must be one of {}. "
                "But got {!r} instead.".format(
                    valid_aggre_types, aggregator_type
                )
            )

        self._in_src_feats, self._in_dst_feats = expand_as_pair(in_feats)
        self._out_feats = out_feats
        self._aggre_type = aggregator_type
        self.norm = norm
        self.feat_drop = nn.Dropout(feat_drop)
        self.activation = activation
        self.num_anchors = num_anchors

        # aggregator type: mean/pool/lstm/gcn
        if aggregator_type == "pool":
            self.fc_pool = nn.Linear(self._in_src_feats, self._in_src_feats)
        if aggregator_type == "lstm":
            self.lstm = nn.LSTM(
                self._in_src_feats, self._in_src_feats, batch_fih_i=True
            )

        
        self.fc_neigh_benign  = LIMLP(self._in_src_feats, hidden_channels=hid_feats, output_channels=out_feats,
                                     num_layers=num_trans, batch_size = batch_size, origin_infeat = origin_infeat, activation=mlp_activation)

        self.fc_neigh_fraud  = LIMLP(self._in_src_feats, hidden_channels=hid_feats, output_channels=out_feats,
                                     num_layers=num_trans, batch_size = batch_size, origin_infeat = origin_infeat, activation=mlp_activation)

        self.fc_neigh_unk    = LIMLP(self._in_src_feats, hidden_channels=hid_feats, output_channels=out_feats,
                                     num_layers=num_trans, batch_size = batch_size, origin_infeat = origin_infeat, activation=mlp_activation)
                
        
        self.fc_neigh        = nn.Linear(self._in_src_feats, out_feats, bias=False)

        self.fc_balance      = MLP(self._in_src_feats, hidden_channels=hid_feats, output_channels=1,
                                     num_layers=2)
        

        self.balance_w       = nn.Sigmoid()


        self.gamma_net = nn.Sequential(
            nn.Linear(self._in_dst_feats, 16),  
            nn.ReLU(),
            nn.Linear(16, 1),  
            nn.Sigmoid()  
        )


        self.linear = nn.Linear(2*out_feats, out_feats)


        if aggregator_type != "gcn":
            self.fc_self = nn.Linear(self._in_dst_feats, out_feats, bias=bias)
        elif bias:
            self.bias = nn.parameter.Parameter(torch.zeros(self._out_feats))
        else:
            self.register_buffer("bias", None)

        self.reset_parameters()

    def reset_parameters(self):
        gain = nn.init.calculate_gain("relu")
        if self._aggre_type == "pool":
            nn.init.xavier_uniform_(self.fc_pool.weight, gain=gain)
        if self._aggre_type == "lstm":
            self.lstm.reset_parameters()
        if self._aggre_type != "gcn":
            nn.init.xavier_uniform_(self.fc_self.weight, gain=gain)
        nn.init.xavier_uniform_(self.fc_neigh.weight, gain=gain)

        

    def _lstm_reducer(self, nodes):
        m = nodes.mailbox["m"]  # (B, L, D)
        batch_size = m.shape[0]
        h = (
            m.new_zeros((1, batch_size, self._in_src_feats)),
            m.new_zeros((1, batch_size, self._in_src_feats)),
        )
        _, (h_i, _) = self.lstm(m, h)
        return {"neigh": h_i.squeeze(0)}
    
    def get_self_score(self, feats):
        return self.balance_w(self.fc_balance(feats))


    def forward(self, graph, feat, batch_pr, edge_weight=None):   
        with graph.local_scope():

            graph.srcdata['h'] = feat
            if isinstance(feat, tuple):
                feat_src = self.feat_drop(feat[0])
                feat_dst = self.feat_drop(feat[1])
            else:
                feat_src = feat_dst = self.feat_drop(feat)  
                if graph.is_block:
                    feat_dst = feat_src[: graph.number_of_dst_nodes()]  
                    ndst     = graph.srcdata['_ID'][: graph.number_of_dst_nodes()]
                    
            msg_fn = fn.copy_u("h", "m")  
            
            
            if edge_weight is not None:
                assert edge_weight.shape[0] == graph.num_edges()
                graph.edata["_edge_weight"] = edge_weight
                msg_fn = fn.u_mul_e("h", "_edge_weight", "m")

            h_self = feat_dst  
            
            lin_before_mp = self._in_src_feats > self._out_feats  # False

            # Message Passing
            if self._aggre_type == "mean":
                graph.srcdata["h"] = (
                    self.fc_neigh(feat_src) if lin_before_mp else feat_src 
                ) 

                graph.update_all(mp_func, agg_func)

                neigh_fr = graph.dstdata["neigh_fr"] #  [32,57]
                neigh_be = graph.dstdata["neigh_be"] #  [32,57]
                neigh_unk = graph.dstdata["neigh_unk"] #  [32,57]
                pagerank_fr = batch_pr[:, 1]#[32]
                pagerank_be = batch_pr[:, 0] #[32]
                neigh_fr_weighted = neigh_fr * pagerank_fr.unsqueeze(-1) # [32,57]
                neigh_be_weighted = neigh_be * pagerank_be.unsqueeze(-1)  # [32,57]
                neigh_fr_n = self.fc_neigh_fraud(neigh_fr_weighted, h_self) 
                neigh_be_n = self.fc_neigh_benign(neigh_be_weighted, h_self)                 
                neigh_unk_fr_weighted = neigh_unk * pagerank_fr.unsqueeze(-1)
                neigh_unk_be_weighted = neigh_unk * pagerank_be.unsqueeze(-1)

                # 分别处理
                neigh_unk_fr_n = self.fc_neigh_fraud(neigh_unk_fr_weighted, h_self)
                neigh_unk_be_n = self.fc_neigh_benign(neigh_unk_be_weighted, h_self)

                # 融合 
                balance   = self.balance_w(self.fc_balance(h_self))  # shape: [32, 1]
                neigh_unk_n = balance * neigh_unk_fr_n + (1 - balance) * neigh_unk_be_n 
                h_neigh = neigh_fr_n + neigh_be_n + neigh_unk_n



            elif self._aggre_type == "gcn":
                check_eq_shape(feat)
                graph.srcdata["h"] = (
                    self.fc_neigh(feat_src) if lin_before_mp else feat_src
                )
                if isinstance(feat, tuple):  # heterogeneous
                    graph.dstdata["h"] = (
                        self.fc_neigh(feat_dst) if lin_before_mp else feat_dst
                    )
                else:
                    if graph.is_block:
                        graph.dstdata["h"] = graph.srcdata["h"][
                            : graph.num_dst_nodes()
                        ]
                    else:
                        graph.dstdata["h"] = graph.srcdata["h"]
                graph.update_all(msg_fn, fn.sum("m", "neigh"))
                # divide in_degrees
                degs = graph.in_degrees().to(feat_dst)
                h_neigh = (graph.dstdata["neigh"] + graph.dstdata["h"]) / (
                    degs.unsqueeze(-1) + 1
                )
                if not lin_before_mp:
                    h_neigh = self.fc_neigh(h_neigh)
            elif self._aggre_type == "pool":
                graph.srcdata["h"] = F.relu(self.fc_pool(feat_src))
                graph.update_all(msg_fn, fn.max("m", "neigh"))
                h_neigh = self.fc_neigh(graph.dstdata["neigh"])
            elif self._aggre_type == "lstm":
                graph.srcdata["h"] = feat_src
                graph.update_all(msg_fn, self._lstm_reducer)
                h_neigh = self.fc_neigh(graph.dstdata["neigh"])
            else:
                raise KeyError(
                    "Aggregator type {} not recognized.".format(
                        self._aggre_type
                    )
                )
          
            if self._aggre_type == "gcn":
                h_i = h_neigh
                
                if self.bias is not None:
                    h_i = h_i + self.bias
            else:

                h_em = self.fc_self(h_self)
                h_i = h_em + h_neigh

            # activation
            if self.activation is not None:
                h_i = self.activation(h_i)
            # normalization
            if self.norm is not None:
                h_i = self.norm(h_i)
            return h_i


class MimbFD(nn.Module):
    def __init__(self, in_size, 
	      			   hid_size, 
					   out_size, 
					   num_layers,
                       num_anchors, 
					   dropout, 
					   proj, 
					   num_relations,
                       batch_size,
                       num_trans,
                       mlp_activation = nn.ReLU(inplace=True),
					   out_proj_size = None, 
					   agg = "mean", 
					   relation_agg = None):
        super(MimbFD, self).__init__()
        self.origin_infeat = in_size
        self.layers = nn.ModuleList()
        self.in_size = in_size
        self.hid_size = hid_size
        self.out_size = out_size
        self.proj = proj
        self.relation_agg = relation_agg
        self.num_relations = num_relations
        self.num_layers = num_layers
        self.num_anchors = num_anchors
        self.batch_size = batch_size
        self.agg = agg
        self.num_trans = num_trans
        self.dropout = dropout
        self.mlp_activation = mlp_activation

        self.gamma = glorot([self.hid_size, 1], name='gamma')
        self.lambda1 = 0.1
        self.lambda2 = 0.1 
        self.weight = nn.Parameter(torch.ones(1))


        # Initialize layers with num_anchors
        self.layers = nn.ModuleList()
        in_size = self.in_size
        hid_size = self.hid_size        

        for i in range(self.num_layers):
            if i == self.num_layers-1:
                hid_size = self.out_size
            self.layers.append(TMR(in_size, 
                                    hid_size, 
                                    num_anchors = self.num_anchors,
                                    aggregator_type = self.agg, 
                                    hid_feats=hid_size, 
                                    batch_size=self.batch_size, 
                                    origin_infeat = self.origin_infeat, 
                                    num_trans=self.num_trans,
                                    mlp_activation=self.mlp_activation))
            in_size = hid_size

        self.relation_mlp = nn.ModuleList()
        for j in range(num_layers):
            if i == num_layers-1:
                hid_size = out_size
            self.relation_mlp.append(nn.Linear(hid_size*num_relations if self.relation_agg == 'cat' else hid_size, hid_size))

        if proj:
            self.Conv = nn.Conv1d(out_size, out_proj_size, kernel_size=1)


    def forward(self, blocks, relations, feats, batch_pr): 

        h = feats 
        for l, (layer, block) in enumerate(zip(self.layers, blocks)):  # blocks of one relation in one layer
            layer_emb = []  
            for etype in block.canonical_etypes:
                b_graph = block[etype]
                dst_indices= b_graph.dstnodes().cpu().numpy()
                batch_pr[etype] = F.softmax(batch_pr[etype], dim=0) 
                b_pr = batch_pr[etype][dst_indices]
                out1 = layer(b_graph, h, b_pr)
                layer_emb.append(out1)
            if self.relation_agg == 'cat':
                relation_agg_emb = torch.cat(layer_emb, dim=1)
            elif self.relation_agg == 'mean':
                relation_agg_emb = torch.mean(layer_emb, dim=0)
            elif self.relation_agg == 'add':
                relation_agg_emb = torch.sum(layer_emb, dim=0)
            h = self.relation_mlp[l](relation_agg_emb)
                      
            if l != len(self.layers) - 1:
                h = F.relu(h)
        if self.proj:
            if self.dropout > 0:
                h = F.dropout(h, self.dropout, training=self.training)
            h = h.unsqueeze(0)
            h = h.permute((0,2,1))
            h = self.Conv(h)
            h = h.permute((0,2,1)).squeeze()

        weight = self.weight.expand(self.relation_mlp[-1](relation_agg_emb).size(0)) 
        weight =torch.multiply(weight, weight)
        lossb = self.Lcd(self.relation_mlp[-1](relation_agg_emb), weight, trainsize=self.relation_mlp[-1](relation_agg_emb).size(0), num=self.relation_mlp[-1](relation_agg_emb).size(1))
        return h, lossb

    def Lcd(self, embedding, weight, trainsize, num):

            embedding = embedding.squeeze(0)  # [32,128]
            gamma = self.gamma.view(1, -1)
            num = embedding.shape[-1]
            loss = 0
            for p in range(num):
                cfeaturer = embedding #[32,128]

                if p == 0:
                    cfeaturer = torch.cat((torch.zeros((trainsize, 1), device=embedding.device), cfeaturer[:, 1:num]), dim=1)
                elif p == num - 1:
                    cfeaturer = torch.cat((cfeaturer[:, 0:num-1], torch.zeros((trainsize, 1), device=embedding.device)), dim=1)
                else:
                    cfeaturer = torch.cat((cfeaturer[:, 0:p], torch.zeros((trainsize, 1), device=embedding.device), cfeaturer[:, p+1:num]), dim=1)

               # Compute the correlation term using DGL and PyTorch operations
                corr_tmp = torch.matmul(torch.matmul(embedding[:, p:p+1], torch.diag(weight.view(1, -1))), cfeaturer) / trainsize - \
                                (torch.matmul(embedding[:, p:p+1].t(), weight.view(-1, 1)) / trainsize) * \
                                (torch.matmul(cfeaturer.t(), weight.view(-1, 1)) / trainsize)
               
            
                loss += torch.sum(torch.pow(torch.matmul(torch.pow(gamma, 1), torch.abs(corr_tmp)), 2))


            # Regularization
            loss += self.lambda1 * torch.mean(torch.pow(weight, 2))
            loss += self.lambda2 * torch.pow(torch.mean(weight) - 1, 2)

            return loss

def glorot(shape, name=None):
    
    init_range = torch.sqrt(torch.tensor(6.0) / (shape[0] + shape[1]))
    initial = torch.FloatTensor(*shape).uniform_(-init_range, init_range)
    
    return torch.nn.Parameter(initial)