
import torch.nn as nn
from DataHelper.datasetHelper2 import DatasetHelper
import torch
import dgl
import torch.nn.functional as F

def train(self, epoch, model, loss_func, optimizer, train_loader = None, datasetHelper: DatasetHelper = None):
    model.train()
    config = self.config 
    total_loss = 0.0
   
    datasetHelper.load_gpr(config['group_pagerank_file'])

    if config['model_name'] == 'MimbFD':
        #model.num_anchors = num_anchors
        relations = datasetHelper.relations
        for step, (input_nodes, output_nodes, blocks) in enumerate(train_loader):
            # train on blocks
            #torch.cuda.empty_cache()
            blocks = [b.to(torch.cuda.current_device()) for b in blocks]
            train_feats = blocks[0].srcdata['feature']
            train_label = blocks[-1].dstdata['label']
            batch_nodes = blocks[-1].dstdata[dgl.NID].cpu().numpy()
            batch_pgr = datasetHelper.get_gpr(batch_nodes)
            optimizer.zero_grad()
            batch_logits, loss_b = model(blocks, relations, train_feats,  batch_pgr)
            loss = loss_func(batch_logits, train_label)  + config['eta']*loss_b
            total_loss += loss 
            loss.backward()
            optimizer.step()
    
    return model, total_loss