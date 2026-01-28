"""DirectML设备兼容层"""
import torch

def get_device(device_str):
    """
    将设备字符串转换为PyTorch设备对象
    支持：'dml'（DirectML）、'cuda'（NVIDIA）、'cpu'
    """
    if device_str == 'dml':
        try:
            import torch_directml
            return torch_directml.device()
        except ImportError:
            print("DirectML未安装，回退到CPU")
            return torch.device('cpu')
    elif device_str == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda')
        else:
            print("CUDA不可用，回退到CPU")
            return torch.device('cpu')
    else:
        return torch.device('cpu')

def to_device(tensor, device):
    """
    兼容DirectML的张量转移
    DirectML使用特殊的device对象，不能直接用字符串
    """
    if isinstance(device, str):
        device = get_device(device)
    return tensor.to(device)
