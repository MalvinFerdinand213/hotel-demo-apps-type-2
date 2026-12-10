import torch, numpy as np
from transformers import CLIPVisionModelWithProjection
M='laion/CLIP-ViT-B-32-laion2B-s34B-b79K'
m=CLIPVisionModelWithProjection.from_pretrained(M).eval()
class W(torch.nn.Module):
    def __init__(s,m): super().__init__(); s.m=m
    def forward(s,x):
        e=s.m(pixel_values=x).image_embeds
        return e/e.norm(dim=-1,keepdim=True)
x=torch.randn(1,3,224,224)
torch.onnx.export(W(m),(x,),'clip_vision_fp32.onnx',input_names=['pixel_values'],output_names=['embeds'],
  dynamic_axes={'pixel_values':{0:'b'},'embeds':{0:'b'}},opset_version=17,dynamo=False)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic('clip_vision_fp32.onnx','clip_vision_int8.onnx',weight_type=QuantType.QUInt8)
import os;print({f:os.path.getsize(f)//1e6 for f in os.listdir('.') if f.endswith('.onnx')})

# Versi yang dipakai app: fp16, Conv pertama tetap fp32 (sekitar 180 MB), hasilnya sama dengan fp32.
import onnx
from onnxconverter_common import float16
m16=float16.convert_float_to_float16(onnx.load('clip_vision_fp32.onnx'),keep_io_types=True,op_block_list=['Conv'])
onnx.save(m16,'clip_vision_fp16.onnx')
# lalu pecah jadi 2 file: split -n 2 -d -a 1 clip_vision_fp16.onnx clip_vision_fp16.onnx.part
