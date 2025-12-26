import collections
import json
import logging

import numpy as np
import torch
from time import time
from torch import optim
from tqdm import tqdm

from torch.utils.data import DataLoader

from models.rqvae_tiger import RQVAE
import argparse
import os
import torch.utils.data as data

def check_collision(all_indices_str):
    tot_item = len(all_indices_str)
    tot_indice = len(set(all_indices_str.tolist()))
    return tot_item==tot_indice

def get_indices_count(all_indices_str):
    indices_count = collections.defaultdict(int)
    for index in all_indices_str:
        indices_count[index] += 1
    return indices_count

def get_collision_item(all_indices_str):
    index2id = {}
    for i, index in enumerate(all_indices_str):
        if index not in index2id:
            index2id[index] = []
        index2id[index].append(i)

    collision_item_groups = []

    for index in index2id:
        if len(index2id[index]) > 1:
            collision_item_groups.append(index2id[index])

    return collision_item_groups

def parse_args():
    parser = argparse.ArgumentParser(description="RQ-VAE")
    parser.add_argument("--dataset", type=str,default="Instruments", help='dataset')
    parser.add_argument("--root_path", type=str,default="../checkpoint/", help='root path')
    parser.add_argument("--data_path", type=str,default="Instruments", help='dataset')
    parser.add_argument('--alpha', type=str, default='1e-1', help='cf loss weight')
    parser.add_argument('--epoch', type=int, default='10000', help='epoch')
    parser.add_argument('--checkpoint', type=str, default='epoch_9999_collision_0.0012_model.pth', help='checkpoint name')
    parser.add_argument('--beta', type=str, default='1e-4', help='div loss weight')


    return parser.parse_args()

args_setting = parse_args()

dataset = args_setting.dataset
# ckpt_path = args_setting.root_path + f'alpha{args_setting.alpha}-beta{args_setting.beta}/'+args_setting.checkpoint
ckpt_path = args_setting.checkpoint

output_dir = f"./data/{dataset}/"
# output_file = f"{dataset}.index.epoch{args_setting.epoch}.alpha{args_setting.alpha}-beta{args_setting.beta}.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ckpt = torch.load(ckpt_path, map_location=torch.device('cpu'),weights_only=False)
args = ckpt["args"]
state_dict = ckpt["state_dict"]


class LeCamGate:
    """
    Deterministic, no-training gate inspired by Le Cam's two-point method.

    核心思想：
    - 我们构造一个“test statistic” z(item, review)。
    - 在 z 的某个区域内，informative / noisy review 在统计上不可区分，
      对这部分 review，Le Cam 告诉我们：任何 estimator 都不能可靠获益。
      => 在这一区域内，直接忽略 review（alpha = 0）。
    - 在“可区分”的区域（z 明显偏向一侧），我们才使用 review（alpha > 0）。

    这里用的是 “influence-based statistic”：
      z = || r - v ||_2  （review 对 item 表示的扰动大小）

    使用方式：
      1. gate = LeCamGate(alpha_max=0.3, q_cut=0.3)
      2. gate.fit(item_embs, rev_embs)   # 只需跑一次，用于估计阈值
      3. alpha_vec = gate(item_embs, rev_embs)  # 返回 (N,1) 的 alpha
    """

    def __init__(self, alpha_max=0.3, q_cut=0.3):
        """
        alpha_max : review 最大权重
        q_cut     : 分位点，用来定义“可区分区域”的阈值
                    我们视 z 较小的一侧为“安全、低影响”的区域，
                    只在 z <= z_threshold 时使用 review。
        """
        self.alpha_max = alpha_max
        self.q_cut = q_cut
        self.z_threshold = None

    def __call__(self, item_embs: np.ndarray, rev_embs: np.ndarray, tau: float=0.1) -> np.ndarray:
        """
        返回每条样本的 alpha 向量：(N, 1)，∈[0, alpha_max]

        规则：
          - 如果还没 fit，会抛异常；
          - z = ||r - v||;
          - z <= threshold: 在 Le Cam 意义下，我们认为这里“更偏向 informative world”，
                            使用 alpha_max 的权重；
          - z > threshold : informative / noisy 无法可靠区分，直接忽略 review (alpha=0)。
        """

        diff = rev_embs - item_embs                     # (N, D)
        z = np.linalg.norm(diff, axis=1) # (N, )
        print("z statistics:")
        print(f"min   : {z.min():.4f}")
        print(f"max   : {z.max():.4f}")
        print(f"mean  : {z.mean():.4f}")
        print(f"median: {np.median(z):.4f}")
        print(f"std   : {z.std():.4f}")

        for q in [0.1, 0.25, 0.5, 0.75, 0.9]:
            print(f"quantile {q:.2f}: {np.quantile(z, q):.4f}")

        direction_score = np.sum(diff * item_embs, axis=1)
        use_review = (z <= tau)

        alpha_vec = np.zeros_like(z, dtype=np.float32)  # (N, 1)
        alpha_vec[use_review] = self.alpha_max

        return alpha_vec[:, None]
    

class EmbDataset(data.Dataset):

    def __init__(self,data_path, alpha_max=0.1, q_cut=0.2):

        self.data_path = data_path
        self.item_data_path = data_path.replace("_rev.npy",".npy")
        self.inter_data_path = data_path.replace("emb-t5-td_rev.npy","inter.json")
        
        self.embeddings = np.load(data_path)
        self.item_embeddings = np.load(self.item_data_path)
        self.inter_data = json.load(open(self.inter_data_path, "r"))

        rev_ls,item_ls = self.generate_rev_item_map(self.inter_data)
        
        tmp_item_res = []
        for item in item_ls:
            tmp_item_embd = self.item_embeddings[int(item)]
            tmp_item_res.append(tmp_item_embd)

        self.item_embeddings_map_to_rev = np.array(tmp_item_res)
        self.rev_embeddings = self.embeddings 
        self.dim = self.embeddings.shape[-1]
        # self.embeddings  = self.embeddings + self.item_embeddings_map_to_rev
        
        rev = self.rev_embeddings                # or self.embeddings
        item = self.item_embeddings_map_to_rev

        ## v1版本，手动
        # alpha = 0.1
        # merged = alpha * rev + (1 - alpha) * item   # (N, D)
        # norm = np.linalg.norm(merged, axis=1, keepdims=True) + 1e-8
        # merged = merged / norm
        
        # self.embeddings = merged

        # v2版本，自动
        # sim = np.sum(rev * item, axis=1, keepdims=True)
        # alpha_vec = np.clip((sim + 1) / 2, 0.0, 1.0)
        # alpha_max = 0.3                                    # 控制 review 最大权重，比如最多 0.3
        # alpha_vec = alpha_max * alpha_vec                  # (N, 1), ∈[0, alpha_max]

        # merged = alpha_vec * rev + (1 - alpha_vec) * item

        # norm = np.linalg.norm(merged, axis=1, keepdims=True)
        # merged = merged / norm

        # self.embeddings = merged

        # ## v3版本，le cum 考虑理论
        # gate = LeCamGate(alpha_max=alpha_max, q_cut=q_cut)
        # alpha_vec = gate(
        #     item_embs=self.item_embeddings_map_to_rev,
        #     rev_embs=self.rev_embeddings,
        #     tau=0.45
        # )  # (N,1)
        # merged = alpha_vec * rev + (1.0 - alpha_vec) * item  # (N, D)
        # norm = np.linalg.norm(merged, axis=1, keepdims=True)
        # merged = merged / norm

        # self.embeddings = merged

    def generate_rev_item_map(self,inter_data):
        rev_ls = []
        item_ls = []
        for item in inter_data:
            data = inter_data[item]
            rev_data = data[1]
            item_data = data[0]
            rev_ls+=rev_data
            item_ls+=item_data
        return rev_ls,item_ls
    
    def __getitem__(self, index):
        emb = self.embeddings[index]

        tensor_emb=torch.FloatTensor(emb)

        return tensor_emb, index

    def __len__(self):
        return len(self.embeddings)
    

data = EmbDataset(args_setting.data_path)

model = RQVAE(in_dim=data.dim,
                  num_emb_list=args.num_emb_list,
                  e_dim=args.e_dim,
                  layers=args.layers,
                  dropout_prob=args.dropout_prob,
                  bn=args.bn,
                  loss_type=args.loss_type,
                  quant_loss_weight=args.quant_loss_weight,
                  kmeans_init=args.kmeans_init,
                  kmeans_iters=args.kmeans_iters,
                  sk_epsilons=args.sk_epsilons,
                  sk_iters=args.sk_iters,
                  )

model.load_state_dict(state_dict,strict=False)
model = model.to(device)
model.eval()
print(model)

data_loader = DataLoader(data,num_workers=args.num_workers,
                             batch_size=64, shuffle=False,
                             pin_memory=True)

all_indices = []
all_indices_str = []
prefix = ["<a_{}>","<b_{}>","<c_{}>","<d_{}>","<e_{}>","<f_{}>"]

def constrained_km(data, n_clusters=10):
    from k_means_constrained import KMeansConstrained 
    # x = data.cpu().detach().numpy()
    # data = self.embedding.weight.cpu().detach().numpy()
    x = data
    size_min = min(len(data) // (n_clusters * 2), 10)
    clf = KMeansConstrained(n_clusters=n_clusters, size_min=size_min, size_max=n_clusters * 6, max_iter=10, n_init=10,
                            n_jobs=10, verbose=False)
    clf.fit(x)
    t_centers = torch.from_numpy(clf.cluster_centers_)
    t_labels = torch.from_numpy(clf.labels_).tolist()
    return t_centers, t_labels

labels = {"0":[],"1":[],"2":[], "3":[]}
embs  = [layer.embedding.weight.cpu().detach().numpy() for layer in model.rq.vq_layers]


for idx, emb in enumerate(embs):
    centers, label = constrained_km(emb)
    labels[str(idx)] = label
for d in tqdm(data_loader):
    d, emb_idx = d[0], d[1]
    d = d.to(device)
    
    # indices = model.get_indices(d, use_sk=False)
    indices = model.get_indices(d, labels,use_sk=False)

    indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
    for index in indices:
        code = []
        for i, ind in enumerate(index):
            code.append(prefix[i].format(int(ind)))

        all_indices.append(code)
        all_indices_str.append(str(code))
    # break

all_indices = np.array(all_indices)
all_indices_str = np.array(all_indices_str)

for vq in model.rq.vq_layers[:-1]:
    vq.sk_epsilon=0.0
# model.rq.vq_layers[-1].sk_epsilon = 0.005
if model.rq.vq_layers[-1].sk_epsilon == 0.0:
    model.rq.vq_layers[-1].sk_epsilon = 0.003

# model.rq.vq_layers[-1].sk_epsilon = 0.1
tt = 0
#There are often duplicate items in the dataset, and we no longer differentiate them
while True:
    if tt >= 20 or check_collision(all_indices_str):
        break

    collision_item_groups = get_collision_item(all_indices_str)
    print(collision_item_groups)
    print(len(collision_item_groups))
    for collision_items in collision_item_groups:
        d = data[collision_items]
        d = d[0].to(device)
        indices = model.get_indices(d, labels, use_sk=True)

        # indices = model.get_indices(d, use_sk=True)
        indices = indices.view(-1, indices.shape[-1]).cpu().numpy()
        for item, index in zip(collision_items, indices):
            code = []
            for i, ind in enumerate(index):
                code.append(prefix[i].format(int(ind)))

            all_indices[item] = code
            all_indices_str[item] = str(code)
    tt += 1


print("All indices number: ",len(all_indices))
print("Max number of conflicts: ", max(get_indices_count(all_indices_str).values()))

tot_item = len(all_indices_str)
tot_indice = len(set(all_indices_str.tolist()))
print("Collision Rate",(tot_item-tot_indice)/tot_item)

def load_json(file):
    with open(file, 'r') as f:
        data = json.load(f)
    return data

inter_path = os.path.join(output_dir, f'{dataset}.inter.json')
rev_inter = load_json(inter_path)
rev_ls = []
for item in rev_inter:
    data = rev_inter[item]
    rev_data = data[1]
    rev_ls+=rev_data

all_indices_dict = {}
for item, indices in zip(rev_ls, all_indices.tolist()):
    if item not in all_indices_dict:
        all_indices_dict[item] = list(indices)


# all_indices_dict = {}
# for item, indices in enumerate(all_indices.tolist()):
#     all_indices_dict[item] = list(indices)

output_file = f"{dataset}.review_map_item.json"
output_file = os.path.join(output_dir,output_file)
with open(output_file, 'w') as fp:
    json.dump(all_indices_dict,fp)
