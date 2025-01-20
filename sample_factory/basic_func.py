import torch
import numpy as np
import torch.nn.functional as F
import torch.nn as nn
import pdb

def cuda_direct_sampling(target, source, subsample_x: int, subsample_y: int):
    if type(target)!=list:
        r, c = target.shape[-2], target.shape[-1]
    else:
        r, c = target[0], target[1]
     
    i, j = torch.meshgrid(torch.arange(r), torch.arange(c), indexing='ij')  
     
    i_b = i // subsample_x  
    j_b = j // subsample_y
  
    new_target = source[i_b, j_b]  
    return new_target

def from_RPY_to_FLU(lidar_points_pitch, lidar_points_yaw, FL_dis, FLU_dis): 
    ## 0604 proved correct. REVERSE OF from_FLU_to_RPY

    lidar_points_yaw -= 90
    lidar_points_yaw *= np.pi/180
    lidar_points_pitch *= np.pi/180
    if FL_dis is None:
        FL_dis = FLU_dis * np.cos(lidar_points_pitch)

    up = np.sin(lidar_points_pitch) * FLU_dis
    front = np.abs(np.cos(lidar_points_yaw)) * FL_dis * np.where(lidar_points_yaw>np.pi/2,-1,1)
    left = np.abs(np.sin(lidar_points_yaw)) * FL_dis * np.where((lidar_points_yaw>=0)&(lidar_points_yaw<=np.pi),1,-1)


    return front, left, up


def from_FLU_to_RPY(lidar_points):
    front, left, up = lidar_points[:, 0], lidar_points[:,1], lidar_points[:,2]
    FL_dis = np.linalg.norm(lidar_points[:,:2], axis=1)
    FLU_dis = np.linalg.norm(lidar_points, axis=1)
    lidar_points_pitch = np.arccos(FL_dis/FLU_dis)*np.sign(up)/np.pi*180
    lidar_points_yaw = np.arctan(left/front)/np.pi*180
 
    # lidar_points_yaw += np.where((front<0)&(left>0),180,0)
    # lidar_points_yaw += np.where((front<0)&(left<0),-180,0)
    lidar_points_yaw += np.where((front<0),180,0)
    lidar_points_yaw += 90
    # lidar_points_yaw = 360-lidar_points_yaw

    return lidar_points_pitch, lidar_points_yaw, FL_dis, FLU_dis

@torch.no_grad()
def cuda_frustrum_depthwise_conv(frustrum:torch.Tensor, kernel:torch.Tensor=None, pad_pitch:int=None, pad_yaw:int=None, x_mode='reflect', y_mode='reflect', value=0, method=""):  # type: ignore

    ## BY DEFAULT, TENSOR WOULD BE CONVERTED TO float32'S TENSOR
    ## KERNEL REQUIRES TO BE OF SIZE (CH, H, W)
    if len(frustrum.shape)<3:
        frustrum = frustrum.unsqueeze(0)
    nch_in = frustrum.shape[0]

    # assert (nch_in==1), "n_ch>1 not supported"

    k_out, k_pitch, k_yaw = kernel.shape[0], kernel.shape[1], kernel.shape[2]
    nch_out = k_out

    if pad_pitch is None or pad_yaw is None:
        pad_pitch, pad_yaw = k_pitch//2, k_yaw//2
    
    if pad_pitch>0:
        frustrum = F.pad(frustrum, pad=(0, 0, pad_pitch,pad_pitch), mode=x_mode, value=value)
    if pad_yaw>0:
        frustrum = F.pad(frustrum, pad=(pad_yaw,pad_yaw), mode=y_mode, value=value)

    conv = nn.Conv2d(1,nch_out,kernel_size=[k_pitch, k_yaw],stride=1,padding=0,bias=False) ##padding is done in advance
    conv.weight = nn.Parameter(torch.from_numpy(kernel).unsqueeze(1))
    conv = conv.cuda()

    density = [conv(frustrum[itmp:itmp+1]) for itmp in range(nch_in)]

    return torch.cat(density, dim=0) 

@torch.no_grad()
def cuda_frustrum_pooling(frustrum: torch.Tensor, kernel: list=None, stride:list=[1,1], pad_pitch:int=None, pad_yaw:int=None, x_mode='reflect', y_mode='reflect', value=0, method='max'): # type:ignore
    ## BY DEFAULT, TENSOR WOULD BE CONVERTED TO float32'S TENSOR
    ## KERNEL REQUIRES TO BE OF SIZE (CH, H, W)
    k_pitch, k_yaw = kernel[0], kernel[1]
    if pad_pitch is None:
        pad_pitch, pad_yaw = k_pitch//2, k_yaw//2
    # frustrum = torch.from_numpy(tensor).cuda().unsqueeze(0)
    if len(frustrum.shape)<3:
        frustrum = frustrum.unsqueeze(0)

    if pad_pitch>0:
        frustrum = F.pad(frustrum, pad=(0, 0, pad_pitch,pad_pitch), mode=x_mode, value=value)
    if pad_yaw>0:
        frustrum = F.pad(frustrum, pad=(pad_yaw,pad_yaw), mode=y_mode, value=value)

    # kernel = np.array([[1 for i in range(5)] for j in range(5)])
    if 'avg' in method:
        pool = nn.AvgPool2d
    elif ('max' in method) or ('min' in method):
        pool = nn.MaxPool2d

    conv = pool(kernel_size=[k_pitch,k_yaw],stride=stride,padding=0) ##padding is done in advance
    conv = conv.cuda()

    ## padding
    # frustrum = np.pad(frustrum,pad_width=((0,0),(3,3)),mode='wrap')
    if 'min' in method:
        if 'nonzero' in method:
            frustrum = torch.where(frustrum==0, 999., frustrum)
        frustrum = -frustrum
        density = conv(frustrum)
        density = -density
    else:
        density = conv(frustrum) #.squeeze(0)
    ## 接下来的操作必须要用cpu了,因为并行数量不够了
    return density #.cpu().numpy()

@torch.no_grad()
def prepare_adjacent(frustrum: torch.Tensor=None, mask=None, pitch_dis:int=None, yaw_dis:int=None, other_side_k=1, # type: ignore
                    specified=None, up_down=True, operation="closest,"):

    assert (frustrum is not None) or (mask is not None), "[prepare_adjacent] frustrum and mask cannot be both None!"
    supported_operations = {item for item in ["closest,", "sum,", "pool,max", "pool,min", "pool,min+nonzero", "pool,avg"]}
    assert (operation in supported_operations), f"[prepare_adjacent] only support {supported_operations}, not {operation}"

    # pitch_bins, yaw_bins = frustrum.shape[-2], frustrum.shape[-1]
    if pitch_dis is None:
        raise NotImplementedError('No longer support pitch_dis or yaw_dis is None!') #pitch_dis, yaw_dis = PITCH_MIN_DISTANCE, YAW_MIN_DISTANCE

    dtype = np.float32 if specified is not None else np.float64

    if frustrum is not None and len(frustrum.shape)==2:
        frustrum = frustrum.unsqueeze(0)

    if mask is None:
        mask = torch.where(frustrum[0,:,:]!=0,1.0,0.0).to(torch.float32)

    if len(mask.shape)==2:
        mask = mask.unsqueeze(0)

    if frustrum is not None:
        input_tensor = torch.cat([frustrum, mask], dim=0)
    else:
        input_tensor = mask

    sub_operations = operation.split(",")

    ### define operator
    if "closest" in sub_operations[0]:
        ## larger means closer
        kernel_left = np.array([[specified if specified is not None else 10**(3*(itmp)) for itmp in range(yaw_dis)]*other_side_k],dtype=dtype)
        kernel_right = np.array([[specified if specified is not None else 10**(3*(yaw_dis-1-itmp)) for itmp in range(yaw_dis)]*other_side_k],dtype=dtype)
        kernel_left, kernel_right = np.stack([kernel_left],axis=0), np.stack([kernel_right],axis=0)
        operator = cuda_frustrum_depthwise_conv
    elif "sum" in sub_operations[0]:
        ## larger means closer
        kernel_left = np.array([[1 for itmp in range(yaw_dis)]*other_side_k],dtype=dtype)
        kernel_right = np.array([[1 for itmp in range(yaw_dis)]*other_side_k],dtype=dtype)
        kernel_left, kernel_right = np.stack([kernel_left],axis=0), np.stack([kernel_right],axis=0)
        operator = cuda_frustrum_depthwise_conv
    else:
        kernel_left, kernel_right = (other_side_k, yaw_dis), (other_side_k, yaw_dis)
        operator = cuda_frustrum_pooling

    RIGHT_k = operator(frustrum=input_tensor, kernel=kernel_right, method=sub_operations[1])
    RIGHT = RIGHT_k.clone()
    RIGHT[:, :, :-(yaw_dis//2+1)] = RIGHT_k[:, :, (yaw_dis//2+1):]
    right_value, right_weight = RIGHT[:-1], RIGHT[-1:]
    if frustrum is not None:
        right_weight = torch.maximum(torch.ones_like(right_weight), right_weight)

    LEFT_k = operator(frustrum=input_tensor, kernel=kernel_left, method=sub_operations[1])
    LEFT = LEFT_k.clone()
    LEFT[:, :, (yaw_dis//2+1):] = LEFT_k[:, :, :-(yaw_dis//2+1)]
    left_value, left_weight = LEFT[:-1], LEFT[-1:]
    if frustrum is not None:
        left_weight = torch.maximum(torch.ones_like(left_weight), left_weight)

    if up_down:
        if "closest" in sub_operations[0]:
            kernel_up = np.array([[specified if specified is not None else 10**(3*(itmp))]*other_side_k for itmp in range(pitch_dis)],dtype=dtype)
            kernel_down = np.array([[specified if specified is not None else 10**(3*(pitch_dis-1-itmp))*other_side_k] for itmp in range(pitch_dis)],dtype=dtype)
            kernel_up, kernel_down = np.stack([kernel_up],axis=0), np.stack([kernel_down],axis=0)
        elif "sum" in sub_operations[0]:
            kernel_up = np.array([[1]*other_side_k for itmp in range(pitch_dis)],dtype=dtype)
            kernel_down = np.array([[1] for itmp in range(pitch_dis)],dtype=dtype)
            kernel_up, kernel_down = np.stack([kernel_up],axis=0), np.stack([kernel_down],axis=0)
        
        else:
            kernel_up, kernel_down = (pitch_dis, other_side_k), (pitch_dis, other_side_k)

        DOWN_k = operator(frustrum=input_tensor, kernel=kernel_down, method=sub_operations[1])
        DOWN = DOWN_k.clone()
        DOWN[:, :-(pitch_dis//2+1), :] = DOWN_k[:, (pitch_dis//2+1):, :]
        down_value, down_weight = DOWN[:-1], DOWN[-1:]
        if frustrum is not None:
            down_weight = torch.maximum(torch.ones_like(down_weight), down_weight)

        UP_k = operator(frustrum=input_tensor, kernel=kernel_up, method=sub_operations[1])
        UP = UP_k.clone()
        UP[:, (pitch_dis//2+1):, :] = UP_k[:, :-(pitch_dis//2+1), :]
        up_value, up_weight = UP[:-1], UP[-1:]
        if frustrum is not None:
            up_weight = torch.maximum(torch.ones_like(up_weight), up_weight)

        return (up_value, left_value, right_value, down_value), (up_weight, left_weight, right_weight, down_weight)
    
    return (left_value, right_value), (left_weight, right_weight)


@torch.no_grad()
def get_peak_values_in_neighbor(target, pitch_dis, yaw_dis,  with_up_down=True, operation="max", other_side_k=None):
    # if other_side_k is None:
    other_side_k = 1 #other_side_k = ((max(pitch_dis, yaw_dis))//8)*2+1

    values, _ = prepare_adjacent(target,  pitch_dis=pitch_dis, yaw_dis=yaw_dis, operation='pool', up_down=with_up_down, 
                                other_side_k=other_side_k)
    if "min" in operation:
        operator = torch.min
    else:
        operator = torch.max

    if with_up_down:
        UP_value, LEFT_value, RIGHT_value, DOWN_value = values
        value, _ = operator(torch.cat([UP_value,LEFT_value,DOWN_value,RIGHT_value],dim=0),dim=0)
    else:
        LEFT_value, RIGHT_value = values
        value, _ = operator(torch.cat([LEFT_value,RIGHT_value],dim=0),dim=0)

    return value


# @torch.no_grad()
# def get_peak_nums_in_neighbor(target, mask, pitch_dis, yaw_dis, other_side_k=None, return_percentage=False):
#     # if other_side_k is None:
#     other_side_k = 1 #((max(pitch_dis, yaw_dis))//8)*2+1

#     values, weights = prepare_adjacent(target, mask=mask, specified=1, pitch_dis=pitch_dis, yaw_dis=yaw_dis, other_side_k=other_side_k) ## we only check whether a point has both-sided neighbor
#     UP_value, LEFT_value, RIGHT_value, DOWN_value = values
#     UP_w, LEFT_w, RIGHT_w, DOWN_w = weights
#     # if "min" in operation:
#     #     operator = torch.min
#     # else:
#     #     operator = torch.max
#     res = []
#     for operation in [torch.min, torch.max]:
#         if not return_percentage:
#             value, _ = operation(torch.cat([UP_value/UP_w,LEFT_value/LEFT_w,DOWN_value/DOWN_w,RIGHT_value/RIGHT_w],dim=0),dim=0)
#         else:
#             value, _ = operation(torch.cat([UP_value/UP_w/(pitch_dis*other_side_k),LEFT_value/LEFT_w/(yaw_dis*other_side_k),
#                                         DOWN_value/DOWN_w/(pitch_dis*other_side_k),RIGHT_value/RIGHT_w/(yaw_dis*other_side_k)],dim=0),dim=0)
#         res.append(value)
#     return res


@torch.no_grad()
def get_nums_in_neighbor(value, pitch_dis, yaw_dis, other_side_k=1, return_percentage=False, operation="sum,", reduce=[torch.min, torch.max]):
    # if other_side_k is None:

    supported_operations = {item for item in ["closest,", "sum,", "pool,max", "pool,min", "pool,min+nonzero", "pool,avg"]}
    assert (operation in supported_operations), f"[prepare_adjacent] only support {supported_operations}, not {operation}"

    _, weights = prepare_adjacent(frustrum=None, mask=value, specified=1, pitch_dis=pitch_dis, yaw_dis=yaw_dis, other_side_k=other_side_k,
                                  operation=operation) ## we only check whether a point has both-sided neighbor
    # UP_value, LEFT_value, RIGHT_value, DOWN_value = values
    UP_w, LEFT_w, RIGHT_w, DOWN_w = weights
    # if "min" in operation:
    #     operator = torch.min
    # else:
    #     operator = torch.max

    values, indices = [], []
    if reduce is not None:
        for operation in reduce:
            if not return_percentage:
                value, index = operation(torch.cat([UP_w,LEFT_w,DOWN_w,RIGHT_w],dim=0),dim=0)
            else:
                value, index = operation(torch.cat([UP_w/(pitch_dis*other_side_k),LEFT_w/(yaw_dis*other_side_k),
                                            DOWN_w/(pitch_dis*other_side_k),RIGHT_w/(yaw_dis*other_side_k)],dim=0),dim=0)
            values.append(value)
            indices.append(index)
    else:
        values, indices = [UP_w[0],LEFT_w[0],DOWN_w[0],RIGHT_w[0]], None

    return values, indices

# # Example
# [[0.00291502 0.01306423 0.02153928 0.01306423 0.00291502]
# [0.01306423 0.05854983 0.09653235 0.05854983 0.01306423]
# [0.02153928 0.09653235 0.15915494 0.09653235 0.02153928]
# [0.01306423 0.05854983 0.09653235 0.05854983 0.01306423]
# [0.00291502 0.01306423 0.02153928 0.01306423 0.00291502]]
def get_gaussian_kernel(k_pitch, k_yaw, sigma=0.2, muu=0, corner='center'):

    # Initializing value of x,y as grid of kernel size
    # in the range of kernel size
    if corner=='center':
        leftx, rightx = -1, 1
        upy, downy = -1, 1
    else:
        if 'left' in corner:
            leftx, rightx = 0, 1
        elif 'right' in corner:
            leftx, rightx = 1, 0
        else:
            raise NotImplementedError("only support left right!")
        if 'up' in corner:
            upy, downy = 0, 1
        elif 'down' in corner:
            upy, downy = 1, 0
        else:
            raise NotImplementedError("only support up down!")

    x, y = np.meshgrid(np.linspace(leftx, rightx, k_yaw),
                        np.linspace(upy, downy, k_pitch))
    dst = np.sqrt(x**2+y**2)

    # Calculating Gaussian filter
    gauss = np.exp(-((dst-muu)**2 / (2.0 * sigma**2)))

    ## only reserve one edge
    gauss_edge = np.zeros_like(gauss)
    if corner=='center':
        gauss_edge = gauss
    elif corner=='left_up':
        ## actually right_down, as down
        gauss_edge[1:,0] = gauss[1:,0]
    elif corner=='left_down':
        ## actually as right up, as right
        gauss_edge[-1,1:] = gauss[-1,1:]
    elif corner=='right_up':
        ## actually left_down, as left
        gauss_edge[0,:-1] = gauss[0,:-1]
    elif corner=='right_down':
        ## actually as left up, as up
        gauss_edge[:-1,-1] = gauss[:-1,-1]
    return gauss_edge.astype(np.float32)


if __name__=="__main__":
    pass