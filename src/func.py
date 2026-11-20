# Requirements
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.optimize import nnls
from pathlib import Path
from itertools import combinations
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import math
from contextlib import contextmanager
import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split
from torch.utils.data import RandomSampler
import torch.nn as nn
from scipy.sparse.linalg import LinearOperator, minres
import torchvision
import torch.backends.cudnn as cudnn
import torch.optim
import os
import sys
import argparse
from tqdm import tqdm, trange
from torchvision import transforms
import time
import cv2
import torch.nn.functional as F
import math
import gc
from torchvision.models.vgg import vgg16
import torch.utils.data as data
import glob
import random
random.seed(42)


# Set device
if torch.cuda.is_available():
    device = torch.device('cuda')  # use default cuda device
    import torch.backends.cudnn as cudnn  # make cuda deterministic
    cudnn.benchmark = False
    cudnn.deterministic = True
else:
    device = torch.device('cpu') # otherwise use cpu


def array(all_paths):
    all_array = []
    for path in all_paths:
        file_list = os.listdir(path)
        image_files = [f for f in file_list if f.endswith('.jpg')]
        for image_file in image_files:
            image_path = os.path.join(path, image_file)
            image = Image.open(image_path)
            all_array.append(image)
    return all_array


def get_random_batch(trainloader):
    dataset = trainloader.dataset
    batch_size = trainloader.batch_size
    sampler = RandomSampler(dataset)
    # Detection-aware samples have a variable number of boxes. Preserve the
    # parent loader's collator instead of falling back to torch.default_collate,
    # which attempts to stack incompatible [N, 1] and [N, 4] target tensors.
    new_trainloader = DataLoader(
        dataset, batch_size=batch_size, sampler=sampler,
        collate_fn=trainloader.collate_fn,
        num_workers=trainloader.num_workers,
        pin_memory=trainloader.pin_memory,
    )
    return next(iter(new_trainloader))

def extract_images_from_batch(batch):
    if isinstance(batch, dict):
        return batch["images"]
    if torch.is_tensor(batch):
        return batch

    if isinstance(batch, (tuple, list)):
        # Return the first 4D tensor, usually [B, C, H, W]
        for item in batch:
            if torch.is_tensor(item) and item.ndim == 4:
                return item

        # Fallback: assume first item is image tensor
        return batch[0]

    raise TypeError(f"Unsupported batch type: {type(batch)}")


def extract_targets_from_batch(batch):
    if not isinstance(batch, dict):
        return None
    return {key: value for key, value in batch.items() if key != "images"}


def move_batch(batch, target_device=device):
    images = extract_images_from_batch(batch).to(target_device)
    targets = extract_targets_from_batch(batch)
    if targets is not None:
        targets = {key: value.to(target_device) for key, value in targets.items()}
    return images, targets

def _min_norm_element_from2(v1v1, v1v2, v2v2):
    """
    Analytical solution for min_{c} |cx_1 + (1-c)x_2|_2^2
    d is the distance (objective) optimzed
    v1v1 = <x1,x1>
    v1v2 = <x1,x2>
    v2v2 = <x2,x2>
    """
    if v1v2 >= v1v1:
        # Case: Fig 1, third column
        gamma = 0.999
        cost = v1v1
        return gamma, cost
    if v1v2 >= v2v2:
        # Case: Fig 1, first column
        gamma = 0.001
        cost = v2v2
        return gamma, cost
    # Case: Fig 1, second column
    gamma = (v2v2 - v1v2) / (v1v1 + v2v2 - 2 * v1v2)
    # v2v2 - gamm * gamma * (v1 - v2)^2
    # cost = v2v2 - gamma * gamma * (v1v1 + v2v2 - 2 * v1v2)
    #      = v2v2 - gamma * (v2v2 - v1v2)
    cost = v2v2 + gamma * (v1v2 - v2v2)
    return gamma, cost


def row_normalize_G(G, eps=1e-12):
    """Normalize each row of G; return normalized G and row norms."""
    norms = np.linalg.norm(G, axis=1, keepdims=True)
    Gn = G / (norms + eps)
    zero_rows = (norms.squeeze(-1) < eps)
    Gn[zero_rows] = 0.0
    return Gn#, norms.squeeze(-1)

def _min_norm_2d(vecs):
    """
    Find the minimum norm solution as combination of two points
    This is correct only in 2D
    ie. min_c |\sum c_i x_i|_2^2 st. \sum c_i = 1 , 1 >= c_1 >= 0 for all i, c_i + c_j = 1.0 for some i, j
    """
    dmin = None
    dps = vecs.matmul(vecs.t()).cpu().numpy()
    for i, j in combinations(range(len(vecs)), 2):
        c, d = _min_norm_element_from2(dps[i, i], dps[i, j], dps[j, j])
        if dmin is None:
            dmin = d
        if d <= dmin:
            dmin = d
            sol = [(i, j), c, d]
    return sol, dps


def _projection2simplex(y):
    """
    Given y, it solves argmin_z |y-z|_2 st \sum z = 1 , 1 >= z_i >= 0 for all i
    """
    m = len(y)
    sorted_y = np.flip(np.sort(y), axis=0)
    tmpsum = 0.0
    tmax_f = (np.sum(y) - 1.0) / m
    for i in range(m - 1):
        tmpsum += sorted_y[i]
        tmax = (tmpsum - 1) / (i + 1.0)
        if tmax > sorted_y[i + 1]:
            tmax_f = tmax
            break
    return np.maximum(y - tmax_f, np.zeros(y.shape))


def _next_point(cur_val, grad, n):
    proj_grad = grad - (np.sum(grad) / n)
    tm1 = -cur_val[proj_grad < 0] / proj_grad[proj_grad < 0]
    tm2 = (1.0 - cur_val[proj_grad > 0]) / (proj_grad[proj_grad > 0])

    t = 1
    if len(tm1[tm1 > 1e-7]) > 0:
        t = np.min(tm1[tm1 > 1e-7])
    if len(tm2[tm2 > 1e-7]) > 0:
        t = min(t, np.min(tm2[tm2 > 1e-7]))

    next_point = proj_grad * t + cur_val
    next_point = _projection2simplex(next_point)
    return next_point


def find_min_norm_element(vecs, max_iter=250, stop_crit=1e-5):
    """
    Given a list of vectors (vecs), this method finds the minimum norm element in the convex hull
    as min |u|_2 st. u = \sum c_i vecs[i] and \sum c_i = 1.
    It is quite geometric, and the main idea is the fact that if d_{ij} = min |u|_2 st u = c x_i + (1-c) x_j;
    the solution lies in (0, d_{i,j})
    Hence, we find the best 2-task solution, and then run the projected gradient descent until convergence
    """
    # Solution lying at the combination of two points
    init_sol, dps = _min_norm_2d(vecs.detach())

    n = len(vecs)
    sol_vec = np.zeros(n)
    sol_vec[init_sol[0][0]] = init_sol[1]
    sol_vec[init_sol[0][1]] = 1 - init_sol[1]

    if n < 3:
        # This is optimal for n=2, so return the solution
        return sol_vec, init_sol[2]

    iter_count = 0

    while iter_count < max_iter:
        grad_dir = -1.0 * np.dot(dps, sol_vec)
        new_point = _next_point(sol_vec, grad_dir, n)
        # Re-compute the inner products for line search
        v1v1 = 0.0
        v1v2 = 0.0
        v2v2 = 0.0
        for i in range(n):
            for j in range(n):
                v1v1 += sol_vec[i] * sol_vec[j] * dps[i, j]
                v1v2 += sol_vec[i] * new_point[j] * dps[i, j]
                v2v2 += new_point[i] * new_point[j] * dps[i, j]
        nc, nd = _min_norm_element_from2(v1v1, v1v2, v2v2)
        new_sol_vec = nc * sol_vec + (1 - nc) * new_point
        change = new_sol_vec - sol_vec
        if np.sum(np.abs(change)) < stop_crit:
            break
        sol_vec = new_sol_vec
    return sol_vec, nd


def compute_alpha(jacobians):
    sol, min_norm = find_min_norm_element(jacobians)
    return sol



def flatten_grads(grad_list):
    return torch.cat([g.reshape(-1) for g in grad_list])

def task_grads_shared(loss_t, shared_params_list):
    grads = torch.autograd.grad(loss_t, shared_params_list, retain_graph=True, allow_unused=True)
    grads = [g if g is not None else torch.zeros_like(p) for g, p in zip(grads, shared_params_list)]
    return flatten_grads(grads)  # [n_shared]




class L_color(nn.Module):

    def __init__(self):
        super(L_color, self).__init__()

    def forward(self, x):

        b,c,h,w = x.shape # batch size, channels, height, width

        mean_rgb = torch.mean(x,[2,3],keepdim=True)
        mr,mg, mb = torch.split(mean_rgb, 1, dim=1)
        Drg = torch.pow(mr-mg,2)
        Drb = torch.pow(mr-mb,2)
        Dgb = torch.pow(mb-mg,2)
        k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2),0.5)
        return k

class L_spa(nn.Module):

    def __init__(self):
        super(L_spa, self).__init__()
        
        kernel_left = torch.FloatTensor( [[0,0,0],[-1,1,0],[0,0,0]]).unsqueeze(0).unsqueeze(0) # a kernel (also called a filter or feature detector) is a small matrix of weights used to extract features from input data.
        kernel_right = torch.FloatTensor( [[0,0,0],[0,1,-1],[0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor( [[0,-1,0],[0,1, 0 ],[0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor( [[0,0,0],[0,1, 0],[0,-1,0]]).unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool = nn.AvgPool2d(4)
    def forward(self, org , enhance ):
        b,c,h,w = org.shape 

        org_mean = torch.mean(org,1,keepdim=True)
        enhance_mean = torch.mean(enhance,1,keepdim=True)

        org_pool =  self.pool(org_mean)
        enhance_pool = self.pool(enhance_mean)

        D_org_letf = F.conv2d(org_pool , self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool , self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool , self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool , self.weight_down, padding=1)

        D_enhance_letf = F.conv2d(enhance_pool , self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool , self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool , self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool , self.weight_down, padding=1)

        D_left = torch.pow(D_org_letf - D_enhance_letf,2)
        D_right = torch.pow(D_org_right - D_enhance_right,2)
        D_up = torch.pow(D_org_up - D_enhance_up,2)
        D_down = torch.pow(D_org_down - D_enhance_down,2)
        E = (D_left + D_right + D_up +D_down)

        return E
    
class L_exp(nn.Module):

    def __init__(self,patch_size):
        super(L_exp, self).__init__()
        # print(1)
        self.pool = nn.AvgPool2d(patch_size)
        # self.mean_val = mean_val
    def forward(self, x, mean_val ): # mean_val is the target mean value for the enhanced image, which is usually set to 0.6 in the original paper.ie exposure level

        b,c,h,w = x.shape
        x = torch.mean(x,1,keepdim=True)
        mean = self.pool(x)

        d = torch.mean(torch.pow(mean- x.new_tensor(mean_val),2))
        return d
        
class L_TV(nn.Module):  # total variation loss, which is used to encourage spatial smoothness in the enhanced image.
    def __init__(self,TVLoss_weight=1):
        super(L_TV,self).__init__()
        self.TVLoss_weight = TVLoss_weight

    def forward(self,x):
        batch_size = x.size()[0]
        h_x = x.size()[2]
        w_x = x.size()[3]
        count_h =  (x.size()[2]-1) * x.size()[3]
        count_w = x.size()[2] * (x.size()[3] - 1)
        h_tv = torch.pow((x[:,:,1:,:]-x[:,:,:h_x-1,:]),2).sum()
        w_tv = torch.pow((x[:,:,:,1:]-x[:,:,:,:w_x-1]),2).sum()
        return self.TVLoss_weight*2*(h_tv/count_h+w_tv/count_w)/batch_size

class Sa_Loss(nn.Module):
    def __init__(self):
        super(Sa_Loss, self).__init__()
        # print(1)
    def forward(self, x ):
        # self.grad = np.ones(x.shape,dtype=np.float32)
        b,c,h,w = x.shape
        # x_de = x.cpu().detach().numpy()
        r,g,b = torch.split(x , 1, dim=1)
        mean_rgb = torch.mean(x,[2,3],keepdim=True)
        mr,mg, mb = torch.split(mean_rgb, 1, dim=1)
        Dr = r-mr
        Dg = g-mg
        Db = b-mb
        k =torch.pow( torch.pow(Dr,2) + torch.pow(Db,2) + torch.pow(Dg,2),0.5)
        k = torch.mean(k)
        return k

class perception_loss(nn.Module):
    def __init__(self):
        super(perception_loss, self).__init__()
        features = vgg16(pretrained=True).features
        self.to_relu_1_2 = nn.Sequential() 
        self.to_relu_2_2 = nn.Sequential() 
        self.to_relu_3_3 = nn.Sequential()
        self.to_relu_4_3 = nn.Sequential()

        for x in range(4):
            self.to_relu_1_2.add_module(str(x), features[x])
        for x in range(4, 9):
            self.to_relu_2_2.add_module(str(x), features[x])
        for x in range(9, 16):
            self.to_relu_3_3.add_module(str(x), features[x])
        for x in range(16, 23):
            self.to_relu_4_3.add_module(str(x), features[x])
        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        h = self.to_relu_1_2(x)
        h_relu_1_2 = h
        h = self.to_relu_2_2(h)
        h_relu_2_2 = h
        h = self.to_relu_3_3(h)
        h_relu_3_3 = h
        h = self.to_relu_4_3(h)
        h_relu_4_3 = h
        return h_relu_4_3
    


class L_contrast_edge(nn.Module):
    """
    Zero-reference contrast-edge-aware loss.

    L_CEA = L_contrast + lambda_edge * L_edge
    """

    def __init__(
        self,
        contrast_gain=1.02,
        lambda_edge=0.8,
        noise_threshold=0.35,
        headroom_threshold=0.10,
        edge_threshold=0.05,
        contrast_kernel=7,
        eps=1e-6,
    ):
        super().__init__()

        self.contrast_gain = contrast_gain
        self.lambda_edge = lambda_edge
        self.noise_threshold = noise_threshold
        self.headroom_threshold = headroom_threshold
        self.edge_threshold = edge_threshold
        self.contrast_kernel = contrast_kernel
        self.eps = eps

        kx = torch.tensor([
            [-1.0,  0.0,  1.0],
            [-2.0,  0.0,  2.0],
            [-1.0,  0.0,  1.0],
        ]).view(1, 1, 3, 3)

        ky = torch.tensor([
            [-1.0, -2.0, -1.0],
            [ 0.0,  0.0,  0.0],
            [ 1.0,  2.0,  1.0],
        ]).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", kx)
        self.register_buffer("sobel_y", ky)

    @staticmethod
    def luminance(x):
        return (
            0.299 * x[:, 0:1]
            + 0.587 * x[:, 1:2]
            + 0.114 * x[:, 2:3]
        )

    def local_contrast(self, x):
        gray = self.luminance(x)

        # Suppress isolated sensor noise.
        gray = F.avg_pool2d(
            gray, kernel_size=3, stride=1, padding=1
        )

        padding = self.contrast_kernel // 2

        local_mean = F.avg_pool2d(
            gray,
            kernel_size=self.contrast_kernel,
            stride=1,
            padding=padding,
        )

        local_var = F.avg_pool2d(
            (gray - local_mean).pow(2),
            kernel_size=self.contrast_kernel,
            stride=1,
            padding=padding,
        )

        return torch.sqrt(local_var + self.eps)

    def gradients(self, x):
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        magnitude = torch.sqrt(gx.pow(2) + gy.pow(2) + self.eps)

        return gx, gy, magnitude

    def contrast_loss(self, enhanced, input_img, N, C, H): #le_img
        contrast_ref = self.local_contrast(input_img.detach()) #le_img
        contrast_out = self.local_contrast(enhanced)

        # Maps only weight the loss; gradients do not update them here.
        N = N.detach()
        C = C.detach()
        H = H.detach()

        reliability = (C * (1.0 - N) * H).clamp(0.0, 1.0)
        reliability = reliability * (N < self.noise_threshold)
        reliability = reliability * (H > self.headroom_threshold)
        reliability = reliability.to(enhanced.dtype)

        penalty = F.relu(self.contrast_gain * contrast_ref - contrast_out)

        return (
            (reliability * penalty).sum()
            / reliability.sum().clamp_min(1.0)
        )

    def edge_loss(self, input_img, enhanced, N=None):
        y_in = self.luminance(input_img)
        y_out = self.luminance(enhanced)

        gx_in, gy_in, mag_in = self.gradients(y_in)
        gx_out, gy_out, _ = self.gradients(y_out)

        edge_mask = (mag_in > self.edge_threshold).to(y_in.dtype)

        if N is not None:
            edge_mask = edge_mask * (1.0 - N.detach())

        edge_error = (torch.abs(gx_out - gx_in)+ torch.abs(gy_out - gy_in))

        # Normalize over reliable edge weights.
        return (
            (edge_error * edge_mask).sum()
            / edge_mask.sum().clamp_min(1.0)
        )

    def forward(self, enhanced, input_img, le_img, N, C, H=None):
        if H is None:
            H = (1.0 - self.luminance(le_img.detach())).clamp(0.0, 1.0)
        loss_contrast = self.contrast_loss(enhanced=enhanced,input_img=input_img,N=N,C=C,H=H)
        loss_edge = self.edge_loss(input_img=input_img,enhanced=enhanced,N=N)

        loss_total = (loss_contrast+ self.lambda_edge * loss_edge)

        return loss_total
    

"""def local_contrast(x, kernel_size=7):
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    # Measure contrast after a small low-pass filter so single-pixel sensor
    # noise is not rewarded as useful image structure.
    gray = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
    padding = kernel_size // 2
    mean = F.avg_pool2d(gray, kernel_size, stride=1, padding=padding)
    var = F.avg_pool2d((gray - mean) ** 2, kernel_size, stride=1, padding=padding)
    return torch.sqrt(var + 1e-6)


def local_contrast_loss(ce_img, input_img, contrast_gain=1.10, noise_floor=0.01):
    #Original-input contrast objective used by the restored parallel CE path.
    c_in = local_contrast(input_img)
    c_ce = local_contrast(ce_img)
    reliable = (c_in > noise_floor).to(c_in.dtype)
    penalty = torch.relu(contrast_gain * c_in - c_ce) * reliable
    return penalty.sum() / reliable.sum().clamp_min(1.0)"""


"""def robust_contrast_loss1(enhanced, le_img, W_ce, N, C, H,
                         contrast_gain=1.08,
                         lambda_chroma=0.2,
                         eps=1e-6):
    # Luminance contrast
    c_le = local_contrast(le_img)
    c_out = local_contrast(enhanced)

    # Reliable regions: structure high, noise low, highlight headroom available
    reliable = (C.detach() * (1.0 - N.detach()) * H.detach()).clamp(0.0, 1.0)

    # Contrast objective: final image should improve over LE only in reliable areas
    loss_contrast = torch.relu(contrast_gain * c_le - c_out) * reliable
    loss_contrast = loss_contrast.sum() / reliable.sum().clamp_min(1.0)

    # Chroma protection inside contrast los
    y_out = 0.299 * enhanced[:, 0:1] + 0.587 * enhanced[:, 1:2] + 0.114 * enhanced[:, 2:3]
    y_le  = 0.299 * le_img[:, 0:1] + 0.587 * le_img[:, 1:2] + 0.114 * le_img[:, 2:3]

    chroma_out = enhanced / (y_out + eps)
    chroma_le  = le_img / (y_le + eps)

    # Penalize color shift mainly where CE gate is active
    chroma_weight = W_ce.detach()
    loss_chroma = torch.abs(chroma_out - chroma_le).mean(dim=1, keepdim=True)
    loss_chroma = (loss_chroma * chroma_weight).sum() / chroma_weight.sum().clamp_min(1.0)

    return loss_contrast + lambda_chroma * loss_chroma"""

""""def robust_contrast_loss(enhanced, le_img, W_ce, N, C, H,
                         contrast_gain=1.02,
                         eps=1e-6):

    c_ref = local_contrast(le_img.detach())
    c_out = local_contrast(enhanced)

    # Reliable regions: structure high, noise low, highlight headroom available
    reliable = (C.detach() * (1.0 - N.detach()) * H.detach()).clamp(0.0, 1.0)

    # Optional hard suppression of unreliable regions: 
    reliable = reliable * (N.detach() < 0.35).float()
    reliable = reliable * (H.detach() > 0.10).float()

    loss = torch.relu(contrast_gain * c_ref - c_out) * reliable
    return loss.sum() / reliable.sum().clamp_min(1.0)

def sobel_grad(x):
    # x: [B, 1, H, W]
    kx = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=x.dtype,
        device=x.device
    ).view(1, 1, 3, 3)

    ky = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=x.dtype,
        device=x.device
    ).view(1, 1, 3, 3)

    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)

    mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)

    return gx, gy, mag

def edge_preservation_loss(input_img, enhanced_img, N=None):
    # luminance
    y_in = 0.299 * input_img[:, 0:1] + 0.587 * input_img[:, 1:2] + 0.114 * input_img[:, 2:3]
    y_out = 0.299 * enhanced_img[:, 0:1] + 0.587 * enhanced_img[:, 1:2] + 0.114 * enhanced_img[:, 2:3]

    gx_in, gy_in, mag_in = sobel_grad(y_in)
    gx_out, gy_out, mag_out = sobel_grad(y_out)

    # edge mask from original image
    edge_mask = (mag_in > 0.05).float()

    # suppress noisy edges if noise prior is available
    if N is not None:
        edge_mask = edge_mask * (1.0 - N.detach())

    # preserve edge direction and structure
    loss_gx = torch.abs(gx_out - gx_in) * edge_mask
    loss_gy = torch.abs(gy_out - gy_in) * edge_mask

    return (loss_gx.mean() + loss_gy.mean())"""



"""def local_contrast_loss_le_reference(
    ce_img,
    reference_img,
    reliability_img,
    contrast_gain=1.10,
    noise_floor=0.01,
):
   #Require CE to improve on LE only where the raw input is reliable.

    #``reference_img`` is the LE result, because CE is applied after LE in the
    #current model. ``reliability_img`` is the original input, so enhancement
    #does not make noisy/flat regions appear trustworthy.
   
    c_ce = local_contrast(ce_img)

    # Targets and masks define the supervision signal. Detaching them removes
    # the direct gradient that would lower the LE target to make this loss
    # easier. A gradient can still reach LE through c_ce because CE follows LE.
    with torch.no_grad():
        c_reference = local_contrast(reference_img)
        c_reliability = local_contrast(reliability_img)
        reliable = (c_reliability > noise_floor).to(c_ce.dtype)

    penalty = torch.relu(contrast_gain * c_reference - c_ce) * reliable
    return penalty.sum() / reliable.sum().clamp_min(1.0)
"""



loss_spa_fn = L_spa().to(device)
loss_color_fn = L_color().to(device)
loss_exp_fn = L_exp(patch_size=16).to(device)
loss_tv_fn = L_TV().to(device)
loss_cea_fn = L_contrast_edge(contrast_gain=1.02,lambda_edge=0.8).to(device) #0.1
detector_objective = None
detector_loss_weight = 1.0


def configure_detector_objective(objective, weight=1.0):
    global detector_objective, detector_loss_weight
    detector_objective = objective
    detector_loss_weight = float(weight)

"""def compute_losses(model, images):
    enhanced_image_1, enhanced_image, A = model(images)

    L_tv_raw  = loss_tv_fn(A)
    L_spa_raw = torch.mean(loss_spa_fn(images, enhanced_image))
    L_col_raw = torch.mean(loss_color_fn(enhanced_image))
    L_exp_raw = torch.mean(loss_exp_fn(enhanced_image, 0.6))

    losses = [
        200.0 * L_tv_raw,
        1.0   * L_spa_raw,
        5.0   * L_col_raw,
        10.0  * L_exp_raw,
    ]

    return losses, enhanced_image"""


def compute_losses(model, images, targets=None, exposure=0.6):
    # The restored original model returns CE before LE.
    enhanced_image, ce_img, le_img, A_le, A_ce, W_ce, N, C = model(images)

    L_tv_raw  = loss_tv_fn(A_le) + loss_tv_fn(A_ce)
    L_spa_raw = torch.mean(loss_spa_fn(images, enhanced_image))
    L_col_raw = torch.mean(loss_color_fn(enhanced_image))
    L_exp_raw = torch.mean(loss_exp_fn(enhanced_image, exposure))
    L_cont_raw = loss_cea_fn(enhanced=enhanced_image,input_img=images,le_img=le_img,N=N,C=C)

    #losses = [20.0 * L_tv_raw,1.0   * L_spa_raw,0.5   * L_col_raw,1.0  * L_exp_raw,1.0   * L_cont_raw]
    losses = [200.0 * L_tv_raw,10.0 * L_spa_raw,5.0 * L_col_raw,
              10.0 * L_exp_raw,5.0 * L_cont_raw]
    if detector_objective is not None:
        losses.append(detector_loss_weight * detector_objective(enhanced_image, targets))


    return losses, enhanced_image

def compute_losses_so(model, images, targets=None, exposure=0.6,
                      noise_aware_loss=True):
    # The restored original model returns CE before LE.
    enhanced_image, ce_img, le_img, A_le, A_ce, W_ce, N, C = model(images)
    
    L_tv_raw  = loss_tv_fn(A_le) + loss_tv_fn(A_ce)
    L_spa_raw = torch.mean(loss_spa_fn(images, enhanced_image))
    L_col_raw = torch.mean(loss_color_fn(enhanced_image))
    L_exp_raw = torch.mean(loss_exp_fn(enhanced_image, exposure))
    loss_N = N if noise_aware_loss else torch.zeros_like(N)
    L_cont_raw = loss_cea_fn(enhanced=enhanced_image,input_img=images,le_img=le_img,N=loss_N,C=C)
    
    
    # best_loss
    losses = 200*L_tv_raw + 10*L_spa_raw + 5*L_col_raw + 10*L_exp_raw + 5*L_cont_raw
    if detector_objective is not None:
        losses = losses + detector_loss_weight * detector_objective(enhanced_image, targets)
    return losses, enhanced_image


"""
def compute_losses(model, images):
    # The restored original model returns CE before LE.
    enhanced_image, ce_img, le_img, A_le, A_ce = model(images)

    L_tv_raw  = loss_tv_fn(A_le) + loss_tv_fn(A_ce)
    L_spa_raw = torch.mean(loss_spa_fn(images, enhanced_image))
    L_col_raw = torch.mean(loss_color_fn(enhanced_image))
    L_exp_raw = torch.mean(loss_exp_fn(enhanced_image, 0.6))
    # CE is again a parallel branch applied directly to the input.
    L_cont_raw = local_contrast_loss(ce_img, images)

    losses = [
        200.0 * L_tv_raw,
        1.0   * L_spa_raw,
        5.0   * L_col_raw,
        10.0  * L_exp_raw,
        1.0   * L_cont_raw,
    ]
    

    return losses, enhanced_image

"""


def compute_grads( model,trainloader, jacobian_trainiter,ratio=1.0):
    #global jacobian_trainiter
    num_batches = int(len(trainloader) * ratio)
    jacobians = None
    for _ in range(num_batches):
        try:
            batch = next( jacobian_trainiter)
        except StopIteration:
            jacobian_trainiter = iter(trainloader)
            batch = next(jacobian_trainiter)

        images, targets = move_batch(batch)
        losses, enhanced_image = compute_losses(model, images, targets)

        param_grads = [list(torch.autograd.grad(
            l, model.parameters(), allow_unused=True,
            retain_graph=True, create_graph=False)) for l in losses]
        for param_grad in param_grads:
            for i, (param_grad_module, param) in enumerate(zip(param_grad, model.parameters())):
                if param_grad_module is None:
                    param_grad[i] = torch.zeros_like(param)
        sub_jacobians = torch.stack([parameters_to_vector(param_grad) for param_grad in param_grads], dim=0)
        sub_jacobians.detach_()
        if jacobians is None:
            jacobians = sub_jacobians
        else:
            jacobians.add_(sub_jacobians)
    jacobians.div_(num_batches)
    return jacobians.clone().detach()


def mem(tag):
    torch.cuda.synchronize()
    print(
        tag,
        "allocated GB:",
        torch.cuda.memory_allocated() / 1e9,
        "reserved GB:",
        torch.cuda.memory_reserved() / 1e9,
    )


def backtracking_step(model, trainloader, v, grad, eta_init=1.0, beta=0.5, c1=1e-4, pref=None):
    """
    Backtracking line search with preference conditions for PyTorch neural networks.

    Parameters
    ----------
    model : torch.nn.Module
        Neural network to update.
    trainloader : Dataset
        Data used to evaluate loss.
    v : torch.Tensor
        Search direction (usually -grad).
    grad : list of torch.Tensor
        Gradients for each objective.
    eta_init : float
        Initial step size (default 1.0).
    beta : float
        Reduction factor for eta (default 0.5).
    c1 : float
        Armijo constant (default 1e-4).
    pref : list or np.ndarray
        Preference vector indicating which objectives to consider.

    Returns
    -------
    eta : float
        Step size satisfying Armijo condition (0 if none found).
    """
    # Get a fixed batch for backtracking
    batch = get_random_batch(trainloader)
    images, targets = move_batch(batch)
    losses, _ = compute_losses(model, images, targets)
    f = [loss.item() for loss in losses]

    #loss =  Loss_TV + loss_spa + loss_col + loss_exp

    #f= [Loss_TV.item(), loss_spa.item(), loss_col.item(), loss_exp.item()  ]
    #f = [200.0 *Loss_TV.item(), 1.0   *loss_spa.item(), 5.0   *loss_col.item(), 10.0  *loss_exp.item(), 1.0   *loss_cont.item()]
    #f =  #[criterion(outs[i], labels[:, i].long()).item() for i in range(len(outs))]

    eta = eta_init
    v_norm = torch.norm(v)
    v_dir = v / v_norm if v_norm > 0 else v
    x_orig = parameters_to_vector(model.parameters()).detach().clone()

    while eta > 1e-12:
        # Restore original parameters
        vector_to_parameters(x_orig, model.parameters())

        # Apply candidate step (non-in-place update)
        params = []
        offset = 0
        for p in model.parameters():
            numel = p.numel()
            new_p = p + eta * v_dir[offset:offset + numel].view_as(p)
            params.append(new_p)
            offset += numel

        # Update model parameters
        with torch.no_grad():
            for p, new_p in zip(model.parameters(), params):
                p.copy_(new_p)

        # Compute new loss (f_new) on the same fixed batch
        with torch.no_grad():
            new_losses, _ = compute_losses(model, images, targets)
            f_new = [loss.item() for loss in new_losses]



            #f_new = [200.0 *Loss_TV.item(), 1.0   *loss_spa.item(), 5.0   *loss_col.item(), 10.0  *loss_exp.item(), 1.0   *loss_cont.item()]
            #f_new = [criterion(outs[i], labels[:, i].long()).item() for i in range(len(outs))]

        # Armijo condition with preference
        lhs = np.array(f_new)
        rhs = np.array(f) + c1 * eta * np.array([g.dot(v_dir.cpu()) for g in grad])

        selected_lhs = []
        selected_rhs = []
        for i in range(len(pref)):
            if pref[i] < 0:
                selected_lhs.append(lhs[i])
                selected_rhs.append(rhs[i])

        if np.all(np.array(selected_lhs) <= np.array(selected_rhs)):
            # Restore original parameters before returning eta
            vector_to_parameters(x_orig, model.parameters())
            print(f"Backtracking found eta: {eta}")
            return eta  # Keep updated parameters

        eta *= beta  # Try smaller step

    # Restore original parameters if no suitable eta found
    print(f"Backtracking found eta: {eta}")
    vector_to_parameters(x_orig, model.parameters())
    return 0.0



"""def assign_grad(vector, model,g0,alpha,pref,trainloader, step_size = 0.01, c1=1e-4,normalize=True, prev_v= None,i =0,threshold_1 = 1e-4, threshold_2 = 1e-1,backtrack = False,  #threshold_2 = 1e-4 # step_size = 0.01
                   printed_corner= False,printed_extreme = False, printed_direction_impossible = False, printed_step = False):


    d = pref
    d_normalized = d / np.linalg.norm(d)
    d_y_proj = vector.cpu().numpy() #g0 @ vector     # or use: f(x0 + ε v_ud) - f(x0)
    d_y_proj = d_y_proj / np.linalg.norm(d_y_proj)

    alpha_normalized = alpha / np.linalg.norm(alpha)

    # (a) Dot product threshold
    condition_a = False
    if i > 0 :
        #print(d_y_proj, prev_v)
        dot_product = np.dot(d_y_proj,prev_v) #np.dot(d_y_proj,prev_v ) #np.dot(d_y_proj,d_normalized )
        condition_a = dot_product <= threshold_1

    max_alpha = np.linalg.norm(alpha_normalized, ord=np.inf)
    max_index = np.where(np.abs(alpha_normalized) == max_alpha)[0]#.item()
    max_index = max_index if isinstance(max_index, np.ndarray) else max_index # [0] 
    max_2_index = np.where(np.abs(alpha_normalized) == np.sort(alpha_normalized)[-2])[0]#.item()
    max_2_index = max_2_index if isinstance(max_2_index, np.ndarray) else max_2_index  #[0] 
    max_3_index = np.where(np.abs(alpha_normalized) == np.sort(alpha_normalized)[-3])[0]#.item()
    max_3_index = max_3_index if isinstance(max_3_index, np.ndarray) else max_3_index  #[0] 


    # (b) Sign oscillation
    condition_b = False
    if  i > 0 and prev_v is not None:
        #sign_change = np.sign(d_y_proj) == -np.sign(g0@prev_v)
        #condition_b = np.all(sign_change)  # all coordinates flipped sign

        sign_current = np.sign(d_y_proj)
        sign_prev = np.sign(prev_v)
        sign_flip = np.all((sign_current == -sign_prev) | (sign_prev == 0), axis=0)
        condition_b = np.all(sign_flip)


    # (c) Alpha ∞-norm threshold
    eps_2 = 1-threshold_2
    condition_c = max_alpha >= eps_2 

    
    with torch.no_grad():
        offset = 0
        #if normalize:
            vector = vector / vector.norm()
        if backtrack:
            eta = backtracking_step(model, trainloader,vector, g0, eta_init=step_size, beta=0.5, c1=c1, pref=pref)
        else: 
            #vector = vector / vector.norm()
            eta = step_size
        
        vector = vector / vector.norm()
        for p in model.parameters():
            numel = p.numel()
            p.add_(eta * vector[offset:offset + numel].view_as(p))
            offset += numel
    return True, d_y_proj"""
 
def assign_grad(vector, model,g0,alpha,pref,trainloader, step_size = 0.01, c1=1e-4,normalize=True, prev_v= None,i =0,threshold_1 = 1e-4, threshold_2 = 1e-1,backtrack = False,  #threshold_2 = 1e-4 # step_size = 0.01
                   printed_corner= False,printed_extreme = False, printed_direction_impossible = False, printed_step = False):


    d = pref
    d_normalized = d / np.linalg.norm(d)
    d_y_proj = vector.cpu().numpy() #g0 @ vector     # or use: f(x0 + ε v_ud) - f(x0)
    d_y_proj = d_y_proj / np.linalg.norm(d_y_proj)

    alpha_normalized = alpha / np.linalg.norm(alpha)

    # (a) Dot product threshold
    condition_a = False
    if i > 0 and prev_v is not None:
        #print(d_y_proj, prev_v)
        dot_product = np.dot(d_y_proj,prev_v) #np.dot(d_y_proj,prev_v ) #np.dot(d_y_proj,d_normalized )
        condition_a = dot_product <= threshold_1

    max_alpha = np.linalg.norm(alpha_normalized, ord=np.inf)
    max_index = np.where(np.abs(alpha_normalized) == max_alpha)[0]#.item()
    max_index = max_index if isinstance(max_index, np.ndarray) else max_index # [0] 
    max_2_index = np.where(np.abs(alpha_normalized) == np.sort(alpha_normalized)[-2])[0]#.item()
    max_2_index = max_2_index if isinstance(max_2_index, np.ndarray) else max_2_index  #[0] 
    max_3_index = np.where(np.abs(alpha_normalized) == np.sort(alpha_normalized)[-3])[0]#.item()
    max_3_index = max_3_index if isinstance(max_3_index, np.ndarray) else max_3_index  #[0] 


    # (b) Sign oscillation
    condition_b = False
    if  i > 0 and prev_v is not None:
        #sign_change = np.sign(d_y_proj) == -np.sign(g0@prev_v)
        #condition_b = np.all(sign_change)  # all coordinates flipped sign

        sign_current = np.sign(d_y_proj)
        sign_prev = np.sign(prev_v)
        sign_flip = np.all((sign_current == -sign_prev) | (sign_prev == 0), axis=0)
        condition_b = np.all(sign_flip)


    # (c) Alpha ∞-norm threshold
    eps_2 = 1-threshold_2
    condition_c = max_alpha >= eps_2 

    while True:
        if condition_c and not printed_corner:
            print(f"⚠️ At corner,Direction {d} exceeds alpha ∞-norm: {max_alpha}; alpha: {alpha_normalized}")
            if max_alpha == 1 and not printed_extreme:
                print(f"At extreme point/minimum, take combination with {max_index + 1} to move away from corner")
                if check_combinations(pref, max_index) is None:
                    #True
                    return False, None
                
                
            elif 1-threshold_1 <= max_alpha < 1 and not printed_extreme:
                print(f"⚠️ Closer to an extreme point/minimum of objective {max_index + 1}, take combination with only objective {max_index + 1} to move closer or  to move away")
                if  (check_combinations(pref, max_2_index) is not None  and check_combinations(pref, max_3_index) is not None):
                    return False, None
                if (check_combinations(pref, max_index) is not None  and check_combinations(pref, max_2_index) is not None) or (check_combinations(pref, max_index) is not None  and check_combinations(pref, max_3_index) is not None) :
                    with torch.no_grad():
                        offset = 0
                        """if normalize:
                            """
                        if backtrack:
                            eta = backtracking_step(model, trainloader,vector, g0, eta_init=step_size, beta=0.5, c1=c1, pref=pref)
                        else: 
                            #vector = vector / vector.norm()
                            eta = step_size

                        vector = vector / vector.norm()
                        for p in model.parameters():
                            numel = p.numel()
                            p.add_(eta * vector[offset:offset + numel].view_as(p))
                            offset += numel
                    return True, d_y_proj
                #if (check_combinations(pref, max_index) is not None and check_combinations(pref, max_2_index) is not None):
                #    return False, None
                return True, d_y_proj
               

            elif 1-threshold_1 > max_alpha >= eps_2 and not printed_corner:
                #print(f"⚠️ At a corner of the pareto set, avoid a combination of objective {max_index + 1} and {max_3_index+1}, but take a combination with objective {max_index + 1} to strickly move away from the corner")
                print(f"⚠️ At a corner of the pareto set, avoid a combination of objective {max_index + 1} and {max_2_index+1}, but take a combination with objective {max_index + 1}  or {max_2_index+1} to strickly move away from the corner")
                if  (check_combinations(pref, max_index) is not None  and check_combinations(pref, max_2_index) is not None):
                    return False, None
                if (check_combinations(pref, max_index) is not None  and check_combinations(pref, max_3_index) is not None) or (check_combinations(pref, max_2_index) is not None  and check_combinations(pref, max_3_index) is not None) :
                    with torch.no_grad():
                        offset = 0
                        """if normalize:
                            vector = vector / vector.norm()"""
                        if backtrack:
                            eta = backtracking_step(model, trainloader,vector, g0, eta_init=step_size, beta=0.5, c1=c1, pref=pref)
                        else: 
                            #vector = vector / vector.norm()
                            eta = step_size

                        vector = vector / vector.norm()
                        for p in model.parameters():
                            numel = p.numel()
                            p.add_(eta * vector[offset:offset + numel].view_as(p))
                            offset += numel
                    return True, d_y_proj
                    
           
                return True, d_y_proj
            
            else: 
                print(f"❌ At extreme point/minimum direction impossible")
                return False, None
            
            if condition_a and not printed_direction_impossible:
                print(f"❌ Direction {d} impossible -- (dot too small): {dot_product}")
                return False, None
            
            else:
                if not printed_step:
                    print("Taking step")
                with torch.no_grad():
                    offset = 0
                    """if normalize:
                        vector = vector / vector.norm()"""
                    if backtrack:
                            eta = backtracking_step(model, trainloader,vector, g0, eta_init=step_size, beta=0.5, c1=c1, pref=pref)
                    else: 
                        #vector = vector / vector.norm()
                        eta = step_size
                    vector = vector / vector.norm()
                    for p in model.parameters():
                        numel = p.numel()
                        p.add_(eta * vector[offset:offset + numel].view_as(p))
                        offset += numel
                return True, d_y_proj
                    
            """elif condition_a and not printed_direction_impossible:
                print(f"❌ Direction {d} impossible -- (dot too small): {dot_product}")
                return False, None
            elif condition_b and not printed_corner:
                print(f"❌  Direction {d} oscillation -- sign flip: {d_y_proj}")
                return False, None"""

        else:
            with torch.no_grad():
                offset = 0
                """if normalize:
                    vector = vector / vector.norm()"""
                if backtrack:
                    eta = backtracking_step(model, trainloader,vector, g0, eta_init=step_size, beta=0.5, c1=c1, pref=pref)
                else: 
                    #vector = vector / vector.norm()
                    eta = step_size
                
                vector = vector / vector.norm()
                for p in model.parameters():
                    numel = p.numel()
                    p.add_(eta * vector[offset:offset + numel].view_as(p))
                    offset += numel
            return True, d_y_proj



def beta_basis(m=3):
    """Construct n x k matrix with row-sum 0 and full row rank (works if n <= k-1)."""
    k = m-1
    if k > m:
        raise ValueError("Impossible: need n <= k-1 for full row rank with row-sum 0.")
    B = np.zeros((k, m), dtype=float)
    for i in range(k):
        B[i, i] = 1.0
        B[i, i+1] = -1.0
    return B



def solve_theta_nnls(G, g_i):
    """
    Solve: min_{theta >= 0} 0.5||G theta + g_i||^2  (NNLS with A=G, b=-g_i)
    G: (n, m_sel), g_i: (n,)
    """
    A = np.asfortranarray(np.asarray(G, dtype=np.float64))  # NNLS likes float64 (Fortran contiguous ok)
    b = -np.asarray(g_i, dtype=np.float64) #-
    theta, _ = nnls(A, b)  # returns nonnegative solution
    return theta


def proj_general(V, d, device=None):
    V = V if torch.is_tensor(V) else torch.tensor(V)
    d = d if torch.is_tensor(d) else torch.tensor(d) 
    if device is None:
        device = V.device
    # ensure correct shapes
    V = V.float().T               # (k,n)
    d = d.float().ravel()         # (n,)

    M = V.T @ V                   # (k,k)

    I = torch.eye(M.shape[0], device=device)

    if torch.allclose(M, I):
        return V @ (V.T @ d)      # (n,)
    return V @ torch.linalg.solve(M, V.T @ d)

def check_combinations(arr,max_index, checkTwo = False, index2 = None):
    if len(max_index) >1:
        print(len(max_index), "max indices:", max_index)
        for i in range(len(max_index)):
            if arr[max_index[i]] < 0 and arr[i] == 0:
                return arr
            else:
                print(f"❌ change preference must exclude objective {max_index[i]+1}")
    if arr[max_index] < 0:
        print(f"✅ Valid preference {arr}")
        return arr
    else:
        print(f"❌ change preference must include objective {max_index+1}")
    
    """if checkTwo == True:
        if len(index2) > 1 :
            for i in index2:
                if arr[max_index] < 0 and arr[i] == 0:
                    return arr
                else:
                    print(f"❌ change preference must exclude objective {index2+1}")"""
    return None



def predictor_step(model,pref,count,linear_op_template,trainloader,jacobians_buffer,alpha_buffer, jacobian_trainiter, 
                   prev_v = None, step_size = 0.01, n_obj=4,maxiter=100, momentum = 0.9 , printed_corner= False,
                   printed_extreme = False, printed_direction_impossible = False, printed_step = False, backtrack = False ):

    
    vs =[]
    # compute Jacobian once for this predictor step
    jacobians_tensor = compute_grads(model,trainloader,jacobian_trainiter,ratio=1.0 / 4.0) # Use 1/4 of batches to compute jacobians

    jacobians = jacobians_tensor.detach().cpu().numpy()

     #grads= jacobians_buffer#
    grads= row_normalize_G(jacobians)  # normalize rows

    jacobians_buffer *= momentum
    jacobians_buffer += (1.0 - momentum) * jacobians
    jacobians = jacobians_buffer.copy()

    
    selected_grads = []
    selected_prefs = []
    for i in range(len(pref)):
        if pref[i] < 0:
            selected_grads.append(grads[i])
            selected_prefs.append(pref[i])

    if len(selected_grads) >= 1:
        G = np.vstack(selected_grads).T   # (n_shared, m_sel)
        m = G.shape[1]
        n = G.shape[0]

        # Quadratic subproblems
        P = G.T @ G
        Theta = np.zeros((m, m))
        D = np.zeros((n, m))

        for i in range(m):
            q = G.T @ G[:, i] 
            #print("q",q)
            theta_i = solve_theta_nnls(P, q)#.cpu().numpy()   # >= 0
            #print("theta_i",theta_i)
            Theta[:, i] = theta_i
            D[:, i] = G[:, i] + G @ theta_i    #+

        d = D @ np.array(selected_prefs)
    else:
        # fallback: weighted sum of all grads
        d= grads.T @ pref   # (n,)

    #alpha_buffer = compute_alpha(jacobians_buffer_tensor) 
    alpha = compute_alpha(jacobians_tensor)
    alpha_buffer *= momentum
    alpha_buffer += (1.0 - momentum) * alpha
    alpha = alpha_buffer.copy()
    B = beta_basis(n_obj)  
    #mem("before span")

    x0 = jacobians.mean(axis=0)
    with linear_op_template.init(alpha) as linear_op:
        for b in  tqdm(B, desc='Span', leave=False):   
            #mem(f"before b={b}")     
            model.train(True)
            # define rhs and x0
            rhs = np.squeeze(jacobians.T @ b)
            #print("x0",x0)
            # fill jacobians alpha rhs x0 to MINRES
            v, _ = minres(linear_op, rhs,x0=x0,  maxiter=maxiter) #
            #mem(f"after b={b}")    
            vs.append(v.copy())
      

    # IMPORTANT: the HVP graph should be gone here
    del linear_op
    gc.collect()
    torch.cuda.empty_cache()

    #mem("after closing HVP context")
    V = np.stack(vs, axis=0)                          # shape (k, n)
    # 3) Orthonormalize rows via QR on V^T
    Q, R = np.linalg.qr(V.T, mode='reduced')          # Q: (n, k), R: (k, k)
    # Make R have positive diagonal (canonical QR)
    diag_sign = np.sign(np.diag(R))
    diag_sign[diag_sign == 0] = 1.0
    Q = Q * diag_sign                                 # broadcast over columns
    v_orth = Q.T      

    proj_d = proj_general(v_orth, d)
    # optimize
    #optimizer.zero_grad()
    d = torch.as_tensor(proj_d, device=device)
    #print("d",d)
    res, d_y_proj = assign_grad(d,model,jacobians_buffer,alpha_buffer, pref,trainloader,step_size= step_size, normalize=True, prev_v= prev_v, i = count,printed_corner= printed_corner,backtrack = backtrack,
                                printed_extreme = printed_extreme, printed_direction_impossible= printed_direction_impossible, printed_step= printed_step)
       
    #optimizer.step()
    return res, d_y_proj,alpha_buffer



def model_vector(model):
    return torch.nn.utils.parameters_to_vector(
        [p.detach().cpu() for p in model.parameters()]
    )



def get_grad_matrix(losses, model):
    """
    Compute the normalized MGDA gradient matrix.

    Returns
    -------
    G : Tensor [T, P]
        One normalized gradient vector per task.

    task_grads : list
        task_grads[t][i] is the gradient of task t
        w.r.t. parameter i.
    """
    params = [p for p in model.parameters() if p.requires_grad]

    task_grads = []
    grad_vectors = []

    for loss in losses:

        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True,
            create_graph=False,
        )

        grads = [
            torch.zeros_like(p) if g is None else g
            for g, p in zip(grads, params)
        ]

        task_grads.append(grads)

        grad_vec = torch.nn.utils.parameters_to_vector(
            [g.detach() for g in grads]
        )

        grad_vectors.append(grad_vec)

    G = torch.stack(grad_vectors, dim=0)

    # Normalize each task gradient
    G = G / (G.norm(dim=1, keepdim=True) + 1e-8)

    return G, task_grads


def mgda_step(model, images, optimizer, targets=None):

    losses, enhanced_image = compute_losses(model, images, targets)

    # Compute task gradients once
    G, task_grads = get_grad_matrix(losses, model)

    # Solve MGDA QP
    alpha = compute_alpha(G)

    params = [p for p in model.parameters() if p.requires_grad]

    optimizer.zero_grad(set_to_none=True)

    # Combine gradients
    for p_idx, p in enumerate(params):

        g = torch.zeros_like(p)

        for t in range(len(losses)):
            g += alpha[t] * task_grads[t][p_idx]

        p.grad = g

    optimizer.step()

    total_loss = sum(losses[i] for i in range(len(losses))) #sum(alpha[i] * losses[i] for i in range(len(losses)))

    return {
        "loss": float(total_loss.detach()),
        "alpha": alpha,#.detach().cpu(),
        "losses": [float(l.detach()) for l in losses],
    }


## testing code for lowlight enhancement
def get_ckpt_and_tag(snapshot_dir, count, epoch, model_type=None):
    if model_type is None:
        ckpt = f"{snapshot_dir}/init_{epoch}.pth"
        tag = "init"
    elif model_type == "p":
        ckpt = f"{snapshot_dir}/pred_{count}_{epoch}.pth"
        tag = "pred"
    else:
        ckpt = f"{snapshot_dir}/corr_{count}_{epoch}.pth"
        tag = "corr"

    return ckpt, tag

@torch.no_grad()
def lowlight(image_path,model,count=None,img_dir=None,tag="init"):#,size=256):
    device = next(model.parameters()).device

    image_path = Path(image_path)

    data_lowlight = Image.open(image_path).convert("RGB")
    #data_lowlight = data_lowlight.resize((size, size),Image.Resampling.LANCZOS)

    data_lowlight = np.asarray(data_lowlight).astype(np.float32) / 255.0
    data_lowlight = torch.from_numpy(data_lowlight).float()
    data_lowlight = data_lowlight.permute(2, 0, 1).unsqueeze(0).to(device)

    start = time.time()

    enhanced_image, _, _, _, _, _, _, _ = model(data_lowlight)

    # compute testing losses
    losses, _ = compute_losses(model, data_lowlight)

    end_time = time.time() - start

    # convert losses to CPU floats immediately
    losses_float = []
    for loss in losses:
        if torch.is_tensor(loss):
            losses_float.append(float(loss.detach().cpu()))
        else:
            losses_float.append(float(loss))

    image_name = image_path.stem
    class_name = image_path.parent.name

    if count is None:
        count = 0

    save_dir = Path(img_dir) / str(count) / tag / class_name
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{image_name}_{tag}.jpg"

    torchvision.utils.save_image(
        enhanced_image.clamp(0, 1),
        str(save_path)
    )

    del data_lowlight, enhanced_image, losses

    return losses_float, end_time

def is_dominated_old(v, other_v,pref=None):
    """Return True if v is dominated by other_v (strict in at least one)."""
    if pref is not None:
        v_sel = [v[k] for k in range(len(pref)) if pref[k] < 0]
        other_v_sel = [other_v[k] for k in range(len(pref)) if pref[k] < 0]
        v = np.array(v_sel)
        other_v = np.array(other_v_sel)
        return np.all(other_v <= v) or np.any(other_v < v)

    v = np.array(v)
    other_v = np.array(other_v)
    return np.all(other_v <= v) and np.any(other_v < v)


def is_minimized1(losses, reference_losses):
    """True only if losses are minimized compared to reference_losses."""
    losses, reference_losses = map(np.asarray, (losses, reference_losses))

    return bool(
        np.all(losses <= reference_losses)
        and np.any(losses < reference_losses)
    )

def minimizes_selected(losses, initial_losses, pref):
    """
    True if the candidate preserves improvement over P0
    on all preference-selected objectives.
    """
    losses = np.asarray(losses)
    initial_losses = np.asarray(initial_losses)
    pref = np.asarray(pref)

    selected = pref < 0

    return bool(
        np.all(losses[selected] <= initial_losses[selected])
        and np.any(losses[selected] < initial_losses[selected])
    )



"""def lowlight(image_path,snapshot_dir, model,count= None,img_dir=None, i=49, model_type=None,):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_lowlight = Image.open(image_path).convert("RGB")
    data_lowlight = np.asarray(data_lowlight) / 255.0
    data_lowlight = torch.from_numpy(data_lowlight).float()
    data_lowlight = data_lowlight.permute(2, 0, 1).unsqueeze(0).to(device)

    DCE_net = model.to(device)

    if model_type is None:
        ckpt = f"{snapshot_dir}/init_{i}.pth"
        tag = "init"
    elif model_type == "p":
        ckpt = f"{snapshot_dir}/pred_{count}_{i}.pth"
        tag = "pred"
    else:
        ckpt = f"{snapshot_dir}/corr_{count}_{i}.pth"
        tag = "corr"

    DCE_net.load_state_dict(torch.load(ckpt, map_location=device))
    DCE_net.eval()

    start = time.time()

    with torch.no_grad():
        enhanced_image,_,_,_,_,_,_,_ = DCE_net(data_lowlight)
        losses, _ = compute_losses(DCE_net, data_lowlight)

    end_time = time.time() - start
    image_path = Path(image_path)

    image_name = image_path.stem
    class_name = image_path.parent.name


    save_dir = Path(img_dir) / str(count) / tag / class_name
    save_dir.mkdir(parents=True, exist_ok=True)

    save_path = save_dir / f"{image_name}_{tag}.jpg"#.png"

    torchvision.utils.save_image(
        enhanced_image.clamp(0, 1),
        str(save_path)
    )

    #print("Saved:", save_path)
    #print("Time:", end_time)

    return losses, end_time"""


def testing(input_root, output_root, snapshot_dir, model,epoch,count=0,model_type=None):#,size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt, tag = get_ckpt_and_tag(snapshot_dir=snapshot_dir,count=count,epoch=epoch,model_type=model_type)

    model = model.to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    input_root = Path(input_root)

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(input_root.rglob(ext))

    sum_time = 0.0
    cpt = 0
    all_losses = []
    running_losses = None

    for img_path in image_paths:
        test_losses, end_time = lowlight(
            image_path=str(img_path),
            model=model,
            count=count,
            img_dir=output_root,
            tag=tag,
            #size=size
        )

        all_losses.append(test_losses)

        if running_losses is None:
            running_losses = np.zeros(len(test_losses), dtype=np.float64)

        running_losses += np.array(test_losses, dtype=np.float64)

        sum_time += end_time
        cpt += 1

        if cpt % 50 == 0:
            torch.cuda.empty_cache()
            print(f"Tested {cpt}/{len(image_paths)} images")

    avg_time = sum_time / max(cpt, 1)
    avg_losses = running_losses / max(cpt, 1)

    #print("Total test images:", cpt)
    #print("Average test losses:", avg_losses)
    #print("Average enhancement time:", avg_time)

    return avg_losses, sum_time, avg_time


"""def testing(input_root, output_root, snapshot_dir, model, epoch, count=0, model_type=None):
    input_root = Path(input_root)

    image_paths = []
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]:
        image_paths.extend(input_root.rglob(ext))

    sum_time = 0.0
    cpt = 0
    all_losses = []

    for img_path in image_paths:
        test_losses, end_time = lowlight(
            image_path=str(img_path),
            snapshot_dir=snapshot_dir,
            model=model,
            count=count,
            img_dir=output_root,
            i=epoch,
            model_type=model_type
        )

        all_losses.append(test_losses)
        sum_time += end_time
        cpt += 1

    avg_time = sum_time / max(cpt, 1)

    #print("Total enhanced images:", cpt)
    #print("Average enhancement time:", avg_time)
    

    return all_losses,sum_time, avg_time"""




"""def populate_train_list(lowlight_images_path):




	image_list_lowlight = glob.glob(lowlight_images_path + "*.jpg")

	train_list = image_list_lowlight

	random.shuffle(train_list)

	return train_list"""

def populate_train_list(lowlight_images_path):
    exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]

    image_list = []
    for ext in exts:
        image_list.extend(glob.glob(str(Path(lowlight_images_path) / "**" / ext), recursive=True))

    random.shuffle(image_list)
    return image_list

	

class lowloader(data.Dataset):
    # RAM-efficient dataloader for low-light images
    def __init__(self, lowlight_images_path, size=256):
        self.train_list = populate_train_list(lowlight_images_path)

        if len(self.train_list) == 0:
            raise ValueError(f"No images found in {lowlight_images_path}")

        self.size = size
        self.data_list = self.train_list
        print("Total training examples:", len(self.data_list))

    def __getitem__(self, index):
        data_lowlight_path = self.data_list[index]

        img = Image.open(data_lowlight_path).convert("RGB")
        img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)
        img = np.asarray(img).astype(np.float32) / 255.0

        if img.ndim != 3 or img.shape[2] != 3:
            print("Bad image:", data_lowlight_path, img.shape)
            raise ValueError("Image is not RGB after conversion")

        img = torch.from_numpy(img).float()
        return img.permute(2, 0, 1)

    def __len__(self):
        return len(self.data_list)

    
"""class lowloader(data.Dataset):
    # Ram inefficient dataloader for lowlight images
    def __init__(self, lowlight_images_path, size=256):
        self.paths = populate_train_list(lowlight_images_path)

        if len(self.paths) == 0:
            raise ValueError(f"No images found in {lowlight_images_path}")

        self.size = size
        self.images = []

        for path in self.paths:
            img = Image.open(path).convert("RGB")
            img = img.resize((self.size, self.size), Image.Resampling.LANCZOS)
            img = torch.from_numpy(np.asarray(img) / 255.0).float()
            img = img.permute(2, 0, 1)
            self.images.append(img)

        self.images = torch.stack(self.images)

        print("Total examples:", len(self.images))

    def __getitem__(self, index):
        return self.images[index]

    def __len__(self):
        return len(self.images)"""






def build_pref_vector(m, obj_indices, p):
    """Build a full preference vector of length m, where only the specified obj_indices have the given preference values p (negated)."""
    pref = np.zeros(m)
    for idx, val in zip(obj_indices, p):
        pref[idx] = -val
    return pref

def dm_desire():
    print("✅ Best corrector validation point is a new front)")
    while True:
        try:            
            lt = input(f"Do you want to continue with the new front? y/n: ").strip().lower() 
            if lt == "y" or lt == "yes":
                return True
            elif lt == "n" or lt == "no":
                return False
            else:                
                print("❌ Invalid input. Please enter y or n.")
        except ValueError:
            print("❌ Invalid input. Please enter y or n.")

def get_preference(max_obj=3):

    while True:
        try:
            objs =input("Select objectives (e.g. 1, 24, 135): ")
            obj_indices = [int(c) - 1 for c in objs]
            p = list(map(float, input(f"Enter {len(obj_indices)} preference values: ").split()))
            # Validate input length first
            if len(p) != len(obj_indices):
                raise ValueError(f"Expected {len(obj_indices)} values, got {len(p)}")
            pref = build_pref_vector(max_obj, obj_indices, p)
            return pref   # ✅ EXIT HERE

        except ValueError as e:
            print(f"❌ Invalid input: {e}")


class HVPLinearOperator1(LinearOperator):
    def __init__(self, dataloader,model):
        model_size = sum(p.numel() for p in model.parameters())
        shape = (model_size, model_size)
        dtype = list(model.parameters())[0].detach().cpu().numpy().dtype

        super(HVPLinearOperator1, self).__init__(dtype, shape)

        self.dataloader = dataloader
        self.dataiter = iter(dataloader)
        self.model = model
        self.damping = 0.1
        

        self.alpha_jacobians = None

    def _get_jacobians(self):
        try:
            batch = next(self.dataiter)
        except StopIteration:
            self.dataiter = iter(self.dataloader)
            batch = next(self.dataiter)

        images, targets = move_batch(batch)
        losses, enhanced_image = compute_losses(self.model, images, targets)
        
        param_grads = [list(torch.autograd.grad(
            l, self.model.parameters(), allow_unused=True,
            retain_graph=True, create_graph=True)) for l in losses]
        for param_grad in param_grads:
            for i, (param_grad_module, param) in enumerate(zip(param_grad, self.model.parameters())):
                if param_grad_module is None:
                    param_grad[i] = torch.zeros_like(param)
                    
        return torch.stack([parameters_to_vector(param_grad) for param_grad in param_grads], dim=0)

    @contextmanager
    def init(self, alpha):
        try:
            alpha = torch.as_tensor(alpha.astype(self.dtype), device=device).view(1, -1)
            #print(alpha)
            jacobians = self._get_jacobians()
            #print(self._get_jacobians())
            self.alpha_jacobians = alpha.matmul(jacobians).squeeze()
            yield self
        finally:
            self.alpha_jacobians = None
    def _matvec_tensor(self, tensor):
        dot = self.alpha_jacobians.dot(tensor)
        param_alphas_hvps = torch.autograd.grad(dot, self.model.parameters(), retain_graph=True)
        alphas_hvps = parameters_to_vector([p.contiguous() for p in param_alphas_hvps])

        if self.damping > 0.0:
            alphas_hvps.add_(tensor, alpha=self.damping)
        return alphas_hvps
    def _matvec(self, x):
        tensor = torch.as_tensor(x.astype(self.dtype), device=device)
        ret = self._matvec_tensor(tensor)        
        #print("tensor", tensor)
        return ret.detach().cpu().numpy()


class HVPLinearOperator(LinearOperator):
    def __init__(self, dataloader, model):
        self.params = [p for p in model.parameters() if p.requires_grad]

        model_size = sum(p.numel() for p in self.params)
        shape = (model_size, model_size)
        dtype = self.params[0].detach().cpu().numpy().dtype

        super(HVPLinearOperator, self).__init__(dtype, shape)

        self.dataloader = dataloader
        self.dataiter = iter(dataloader)
        self.model = model
        self.damping = 0.1
        self.alpha_jacobians = None

    def _get_jacobians(self):
        try:
            batch = next(self.dataiter)
        except StopIteration:
            self.dataiter = iter(self.dataloader)
            batch = next(self.dataiter)

        images, targets = move_batch(batch)
        losses, enhanced_image = compute_losses(self.model, images, targets)

        rows = []

        for j, loss_j in enumerate(losses):
            retain = True  # needed because alpha_jacobians graph is reused in MINRES

            grads = torch.autograd.grad(
                loss_j,
                self.params,
                allow_unused=True,
                retain_graph=retain,
                create_graph=True,   # needed for HVP
            )

            grads = [
                torch.zeros_like(p) if g is None else g
                for g, p in zip(grads, self.params)
            ]

            rows.append(parameters_to_vector(grads))

        return torch.stack(rows, dim=0)

    @contextmanager
    def init(self, alpha):
        try:
            alpha = torch.as_tensor(
                alpha,
                dtype=torch.float32,
                device=device
            ).view(1, -1)

            jacobians = self._get_jacobians()

            # This must keep graph because _matvec computes HVPs from it.
            self.alpha_jacobians = alpha.matmul(jacobians).squeeze()

            yield self

        finally:
            self.alpha_jacobians = None
            torch.cuda.empty_cache()

    def _matvec_tensor(self, tensor):
        dot = torch.dot(self.alpha_jacobians, tensor)

        hvps = torch.autograd.grad(
            dot,
            self.params,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )

        hvps = [
            torch.zeros_like(p) if h is None else h
            for h, p in zip(hvps, self.params)
        ]

        hvp_vec = parameters_to_vector([h.contiguous() for h in hvps])

        if self.damping > 0.0:
            hvp_vec = hvp_vec + self.damping * tensor

        return hvp_vec

    def _matvec(self, x):
        tensor = torch.as_tensor(x, dtype=torch.float32, device=device)

        ret = self._matvec_tensor(tensor)

        out = ret.detach().cpu().numpy()

        del tensor, ret
        return out



def append_pareto_result(save_dir,file_name, result_dict):
    os.makedirs(save_dir, exist_ok=True)

    csv_path = os.path.join(save_dir, f"{file_name}.csv")

    df = pd.DataFrame([result_dict])

    df.to_csv(
        csv_path,
        mode="a",
        header=not os.path.exists(csv_path),
        index=False
    )
