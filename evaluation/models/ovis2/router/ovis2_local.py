"""Ovis2 native visual tokenizer + explicit optional embedding pooling."""
from collections import OrderedDict
from pathlib import Path
import os,json,types
from .base import BaseVLMRouter
from .local_text_memory import LocalTextMemoryMixin
from .prompts import PromptMixin
from .inference_utils import InferenceMixin,check_gpu_headroom,assert_cuda_resident,_chunked_attention,_single_request_mask,_chunked_mlp
from upstream.configuration_ovis import QwenConversationFormatter,IMAGE_TOKEN_ID,IMAGE_ATOM_ID,IMAGE_INDICATOR_IDS
from upstream.modeling_ovis import Ovis,BaseVisualTokenizer
from upstream.configuration_ovis import OvisConfig

def configure_attention(model,config):
 from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
 from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
 name='ovis_memory_chunked_sdpa'
 ALL_ATTENTION_FUNCTIONS.register(name,_chunked_attention);ALL_MASK_ATTENTION_FUNCTIONS.register(name,_single_request_mask)
 for cfg in [model.config.llm_config,model.llm.config]:
  cfg._attn_implementation=name;cfg.memory_query_chunk_size=int(config.get('attention_query_chunk_size',256))
 for layer in model.llm.model.layers:
  mlp=layer.mlp
  if not hasattr(mlp,'_memory_original_forward'):
   mlp._memory_original_forward=mlp.forward;mlp._memory_mlp_chunk_size=int(config.get('mlp_token_chunk_size',512))
   mlp.forward=types.MethodType(_chunked_mlp,mlp)

class Ovis2Router(LocalTextMemoryMixin,InferenceMixin,PromptMixin,BaseVLMRouter):
 def __init__(self,config):
  super().__init__(config)
  if config.get('vision_profile') not in ['pooled14','native'] or config.get('device_map')!={'':0} or config.get('torch_dtype')!='float16' or config.get('quantization')!='none':
   raise ValueError('Use explicit pooled14/native, FP16, GPU-only, no quantization')
  self.model_path=Path(os.environ.get('OVIS_MODEL_PATH') or config['model_path'])
  self._model=self._tokenizer=self._formatter=None
  self._prefix_cache=self._prefix_ids=self._prefix_images=None
  self._vision_cache=OrderedDict();self._vision_bytes=0
  self.max_new_tokens=int(config.get('max_new_tokens',128))
 def _ensure_processor(self):
  if self._tokenizer is None:
   from transformers import AutoTokenizer
   self._tokenizer=AutoTokenizer.from_pretrained(self.model_path,local_files_only=True,use_fast=True)
   self._formatter=QwenConversationFormatter(self._tokenizer)
 def _ensure_loaded(self):
  if self._model is not None:return
  import torch
  check_gpu_headroom(self.config);self._ensure_processor()
  cfg=OvisConfig.from_pretrained(self.model_path,local_files_only=True)
  if cfg.llm_config.hidden_size!=3584 or cfg.visual_tokenizer_config.backbone_config.model_type!='aimv2':raise ValueError('Expected Ovis2-8B')
  # Nested AutoModel.from_config calls also read their own dtype.
  # Override checkpoint BF16 defaults before constructing any submodel.
  for component in (cfg, cfg.llm_config, cfg.visual_tokenizer_config,
                    cfg.visual_tokenizer_config.backbone_config):
   component.dtype=torch.float16
   component.torch_dtype=torch.float16
  cfg.llm_attn_implementation='sdpa'
  self._model=Ovis.from_pretrained(self.model_path,config=cfg,local_files_only=True,
     torch_dtype=torch.float16,device_map={'':0},low_cpu_mem_usage=True).eval()
  # Fail at load time if nested construction still left BF16 weights.
  bf16=[name for name,p in self._model.named_parameters() if p.dtype==torch.bfloat16]
  if bf16:
   self._model=None
   raise RuntimeError(f'Ovis FP16 load left BF16 parameters: {bf16[:8]}')
  assert_cuda_resident(self._model);configure_attention(self._model,self.config)
  print(f'Ovis FP16 GPU-only allocated={torch.cuda.memory_allocated()/2**30:.2f} GiB',flush=True)
 def _tokens(self,prompt,paths):
  import torch
  from transformers import BatchEncoding
  self._ensure_processor()
  _,raw,_=self._formatter.format([{'from':'human','value':prompt}],generation_preface='')
  if raw.count(IMAGE_TOKEN_ID)!=len(paths):raise ValueError('Image count mismatch')
  count=196 if self.config['vision_profile']=='pooled14' else 256
  replacement=[IMAGE_INDICATOR_IDS[0]]+[IMAGE_ATOM_ID]*count+[IMAGE_INDICATOR_IDS[1],IMAGE_INDICATOR_IDS[4]]
  ids=[]
  for token in raw:ids.extend(replacement if token==IMAGE_TOKEN_ID else [token])
  ids=torch.tensor([ids],dtype=torch.long)
  return BatchEncoding(dict(input_ids=ids,attention_mask=torch.ones_like(ids))),[count]*len(paths)
 def _image_features(self,path):
  import torch
  from PIL import Image
  p=Path(path).resolve();s=p.stat();key=(str(p),s.st_size,s.st_mtime_ns,self.config['vision_profile'])
  device=self._model.get_wte().weight.device
  if key in self._vision_cache:
   value=self._vision_cache.pop(key);self._vision_cache[key]=value;return value.to(device)
  with Image.open(p) as im:pixels,placeholders=self._model.visual_tokenizer.preprocess_image(im.convert('RGB'),max_partition=1)
  if pixels.shape[0]!=1 or placeholders!=BaseVisualTokenizer.construct_image_placeholders((1,1)):raise ValueError('Unexpected native image partition')
  pixels=pixels.to(device=device,dtype=self._model.visual_tokenizer.dtype)
  visual_tokens=self._model.visual_tokenizer(pixels)
  features=self._model.vte(visual_tokens)[0];del visual_tokens
  if not torch.isfinite(features).all():raise RuntimeError('Nonfinite Ovis visual embeddings under FP16')
  if self.config['vision_profile']=='pooled14':
   features=torch.nn.functional.interpolate(features.reshape(16,16,-1).permute(2,0,1)[None],size=(14,14),mode='bilinear',align_corners=False)[0].permute(1,2,0).reshape(196,-1)
  value=features.detach().to('cpu',copy=True);size=value.numel()*value.element_size()
  limit=int(self.config.get('vision_cache_mib',512))*2**20
  if size<=limit:
   while self._vision_cache and self._vision_bytes+size>limit:
    _,old=self._vision_cache.popitem(last=False);self._vision_bytes-=old.numel()*old.element_size()
   self._vision_cache[key]=value;self._vision_bytes+=size
  return features
 def _embeddings(self,ids,paths,lengths):
  import torch
  embeds=self._model.get_wte()(ids.masked_fill(ids<0,0))
  vocab=self._model.visual_tokenizer.config.vocab_size
  for i,indicator in enumerate(IMAGE_INDICATOR_IDS):embeds[ids==indicator]=self._model.vte.weight[vocab-5+i].to(embeds)
  positions=(ids[0]==IMAGE_ATOM_ID).nonzero().flatten();offset=0
  for path,n in zip(paths,lengths):
   features=self._image_features(path)
   if len(features)!=n:raise ValueError('Feature/token mismatch')
   embeds[0,positions[offset:offset+n]]=features.to(embeds);offset+=n
  if offset!=len(positions):raise ValueError('Unfilled image placeholders')
  return embeds
 def _run_prompt(self,prompt,paths,max_new_tokens):
  import torch
  tokens,lengths=self._tokens(prompt,paths);n=tokens.input_ids.shape[1]
  raw=json.loads((self.model_path/'config.json').read_text())
  limit=min(int(self.config['max_context_tokens']),int(raw['llm_config']['max_position_embeddings']),int(raw['multimodal_max_length']))
  if n+max_new_tokens>limit:raise ValueError(f'Full request {n}+{max_new_tokens} exceeds {limit}; no history/images truncated')
  self._ensure_loaded()
  identity=tuple((str(Path(p).resolve()),Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in paths)
  common=self._prepare_prefix(tokens.input_ids,identity);self._check_request_budget(n,max_new_tokens,common)
  ids=tokens.input_ids.to(self._model.get_wte().weight.device)
  with torch.inference_mode():
   embeds=self._embeddings(ids,paths,lengths)
   output=self._generate_cached(self._model.llm,ids,embeds,max_new_tokens,self._tokenizer.eos_token_id,identity)
  return self._tokenizer.batch_decode(output,skip_special_tokens=True)[0].strip()
 def fit_benchmark_context(self,ctx,qa,history):
  from .context_window import fit_context
  raw=json.loads((self.model_path/'config.json').read_text())
  limit=min(int(self.config['max_context_tokens']),int(raw['llm_config']['max_position_embeddings']),int(raw['multimodal_max_length']))
  return fit_context(self,ctx,qa,history,limit)
 def generate(self,question,memory_text='',image_paths=None,options=None,memory_blocks=None):
  prompt,paths=self._build_prompt(question,memory_text,image_paths,options,memory_blocks)
  return self._run_prompt(prompt,paths,self.max_new_tokens)
 def generate_auxiliary(self,text,image_paths=None,max_new_tokens=80):
  paths=image_paths or []
  for p in paths:
   if not Path(p).is_file():raise FileNotFoundError(p)
  return self._run_prompt(''.join(f'Image-{i+1}: <image>\n' for i in range(len(paths)))+self._literal(text),paths,max_new_tokens)
 def release_after_request(self,request_index):pass
