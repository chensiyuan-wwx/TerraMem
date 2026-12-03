"""HF LLaVA-OneVision, explicit pooled/native profiles and GPU-only FP16."""
from collections import OrderedDict
from pathlib import Path
import json
import os
import types

from .base import BaseVLMRouter
from .local_text_memory import LocalTextMemoryMixin
from .inference_utils import (InferenceMixin, assert_cuda_resident, check_gpu_headroom,
    _chunked_attention, _single_request_mask, _chunked_mlp)


def validate_profile(config):
    if config.get('vision_profile') not in ['pooled14', 'native']:
        raise ValueError('Select an explicit pooled14 or native profile')
    if config.get('torch_dtype') != 'float16' or config.get('device_map') != {'': 0} or config.get('quantization') != 'none':
        raise ValueError('LLaVA requires FP16, no quantization, device_map={"":0}; CPU offload is forbidden')


def configure_attention(model, config):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    name='llava_memory_chunked_sdpa'
    ALL_ATTENTION_FUNCTIONS.register(name, _chunked_attention)
    ALL_MASK_ATTENTION_FUNCTIONS.register(name, _single_request_mask)
    decoder=model.model.language_model
    for cfg in [model.config.text_config, decoder.config]:
        cfg._attn_implementation=name
        # Shared helper attribute retained as a computation parameter only.
        cfg.memory_query_chunk_size=int(config.get('attention_query_chunk_size',128))
        cfg.memory_fused_sdpa=bool(config.get('fused_sdpa',False))
    for layer in decoder.layers:
        mlp=layer.mlp
        if not hasattr(mlp,'_memory_original_forward'):
            mlp._memory_original_forward=mlp.forward
            mlp._memory_mlp_chunk_size=int(config.get('mlp_token_chunk_size',256))
            mlp.forward=types.MethodType(_chunked_mlp,mlp)


def pool_features(features, grid):
    import torch
    side=int(features.shape[1]**.5)
    if side*side != features.shape[1]:
        raise ValueError('Vision feature grid must be square')
    spatial=features.reshape(1,side,side,-1).permute(0,3,1,2)
    spatial=torch.nn.functional.interpolate(spatial,size=(grid,grid),mode='bilinear',align_corners=False)
    return spatial.permute(0,2,3,1).reshape(grid*grid,-1)


class LlavaOnevisionRouter(LocalTextMemoryMixin, InferenceMixin, BaseVLMRouter):
    def __init__(self, config):
        super().__init__(config)
        validate_profile(config)
        self.model_path=Path(os.environ.get('LLAVA_MODEL_PATH') or config['model_path'])
        self._model=self._processor=None
        self._prefix_cache=self._prefix_ids=self._prefix_images=None
        self._vision_cache=OrderedDict()
        self._vision_bytes=0
        self.max_new_tokens=int(config.get('max_new_tokens',128))
        self.runtime_config=dict(config)
        if os.environ.get('LLAVA_RUNTIME_PROFILE')=='rtx96':
            workers=int(os.environ.get('LLAVA_WORKER_COUNT','1'))
            if workers not in (1,2):raise ValueError('RTX96 supports only one or two workers')
            self.runtime_config.update(attention_query_chunk_size=2048,mlp_token_chunk_size=4096,
                                       prefill_chunk_size=32768,vision_cache_mib=4096,
                                       vision_cache_device='cuda',fused_sdpa=True,
                                       gpu_memory_fraction=0.90,minimum_load_free_gib=48)
            if workers==2:
                self.runtime_config.update(vision_cache_mib=2048,mlp_token_chunk_size=2048,
                                           gpu_memory_fraction=0.44,minimum_load_free_gib=32)

    def _ensure_processor(self):
        if self._processor is None:
            from transformers import AutoProcessor, AutoTokenizer
            self._processor=AutoProcessor.from_pretrained(self.model_path,local_files_only=True,use_fast=False)
            self._processor.tokenizer=AutoTokenizer.from_pretrained(self.model_path,local_files_only=True,use_fast=True)

    def _ensure_loaded(self):
        if self._model is not None:
            return
        import torch
        from transformers import LlavaOnevisionForConditionalGeneration
        check_gpu_headroom(self.config)
        if os.environ.get('LLAVA_RUNTIME_PROFILE')=='rtx96':
            free,total=torch.cuda.mem_get_info(0)
            required=self.runtime_config['minimum_load_free_gib']
            if total<80*2**30 or free<required*2**30:
                raise RuntimeError(f'RTX96 requires >=80 GiB total and >={required} GiB free before worker load')
            torch.cuda.set_per_process_memory_fraction(self.runtime_config['gpu_memory_fraction'],0)
        raw=json.loads((self.model_path/'config.json').read_text())
        if raw.get('model_type') != 'llava_onevision' or raw['text_config']['hidden_size'] != 3584:
            raise ValueError('Expected HF-format LLaVA-OneVision-Qwen2-7B-OV weights')
        self._ensure_processor()
        self._model=LlavaOnevisionForConditionalGeneration.from_pretrained(
            self.model_path,local_files_only=True,torch_dtype=torch.float16,
            device_map={'':0},attn_implementation='sdpa',low_cpu_mem_usage=True).eval()
        assert_cuda_resident(self._model)
        configure_attention(self._model,self.runtime_config)
        print(f'GPU-only FP16 LLaVA: {torch.cuda.memory_allocated()/2**30:.2f} GiB allocated; '
              f'vision_profile={self.config["vision_profile"]}',flush=True)

    @staticmethod
    def _literal(text):
        value=str(text)
        if any(t in value for t in ['<image>','<video>','<|im_start|>','<|im_end|>']):
            raise ValueError('Reserved model tokens in input text')
        return value

    def _build_prompt(self, question, memory_text='', image_paths=None, options=None, memory_blocks=None):
        parts=['Answer the question using the provided memory evidence. Be concise and do not invent facts.', '\nMEMORY:\n']
        paths=[]
        def image(path):
            if not Path(path).is_file():raise FileNotFoundError(path)
            paths.append(str(path));parts.append(f'\nImage-{len(paths)}: <image>\n')
        if memory_blocks:
            for block in memory_blocks:
                if block['type']=='image':image(block['path'])
                elif block['type']=='text':parts.append(self._literal(block.get('text',''))+'\n')
                else:raise ValueError('Unknown memory block type')
        else:
            for path in image_paths or []:image(path)
            parts.append(self._literal(memory_text))
        parts.append('\nQUESTION:\n'+self._literal(question))
        if options:
            entries=options.items() if isinstance(options,dict) else zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ',options)
            parts.append('\nOPTIONS:\n'+'\n'.join(f'{k}. {self._literal(v)}' for k,v in entries))
            parts.append('Return only the option letter.')
        return '\n'.join(parts),paths

    def _feature_lengths(self, paths):
        if self.config['vision_profile']=='pooled14':return [197]*len(paths)
        if len(paths)>1:return [self._processor.num_image_tokens+1]*len(paths)
        if not paths:return []
        from PIL import Image
        with Image.open(paths[0]) as im:w,h=im.size
        size=self._processor.image_processor.size
        return [self._processor._get_number_of_features(h,w,size['height'],size['width'])]

    def _tokens(self,prompt,paths):
        self._ensure_processor()
        if prompt.count('<image>') != len(paths):raise ValueError('Image placeholder mismatch')
        # The official template groups structured image entries first. Embed the
        # ordered memory string as text so its image/text interleaving survives.
        rendered=self._processor.apply_chat_template(
            [{'role':'user','content':[{'type':'text','text':prompt}]}],add_generation_prompt=True)
        lengths=self._feature_lengths(paths)
        import torch
        from transformers import BatchEncoding
        original=self._processor.tokenizer(rendered,truncation=False).input_ids
        image_id=self._processor.tokenizer.convert_tokens_to_ids('<image>')
        if original.count(image_id)!=len(paths):raise ValueError('Image token mismatch before expansion')
        sizes=iter(lengths)
        expanded=[]
        for token in original:
            expanded.extend([token]*next(sizes) if token==image_id else [token])
        ids=torch.tensor([expanded],dtype=torch.long)
        tokens=BatchEncoding(dict(input_ids=ids,attention_mask=torch.ones_like(ids)))
        if int((tokens.input_ids==image_id).sum())!=sum(lengths):raise ValueError('Expanded image token mismatch')
        return tokens,lengths

    def _image_features(self,path,multi):
        import torch
        from PIL import Image
        p=Path(path).resolve();stat=p.stat()
        key=(str(p),stat.st_size,stat.st_mtime_ns,self.config['vision_profile'],multi)
        device=next(self._model.parameters()).device
        if key in self._vision_cache:
            cached=self._vision_cache.pop(key);self._vision_cache[key]=cached
            return cached.to(device)
        with Image.open(p) as im:image=im.convert('RGB')
        processor=self._processor.image_processor
        # Two CPU entries select the official padded multi-image path; only
        # the first pixels are encoded. This does not duplicate input evidence.
        if multi or self.config['vision_profile']=='pooled14':
            inputs=processor(images=[[image,image]],return_tensors='pt')
            pixels=inputs.pixel_values[0].to(device=device,dtype=next(self._model.parameters()).dtype)
            features=self._model.model.vision_tower(pixels,output_hidden_states=True).hidden_states[self._model.config.vision_feature_layer]
            features=self._model.model.multi_modal_projector(features)
            if self.config['vision_profile']=='pooled14':features=pool_features(features,14)
            else:features=features.squeeze(0)
            features=torch.cat([features,self._model.model.image_newline[None].to(features)],dim=0)
        else:
            inputs=processor(images=[[image]],return_tensors='pt')
            pixels=inputs.pixel_values.to(device=device,dtype=next(self._model.parameters()).dtype)
            features=self._model.model.get_image_features(pixels,inputs.image_sizes,
                batch_num_images=inputs.batch_num_images)[0]
        cached=features.detach().to(self.runtime_config.get('vision_cache_device','cpu'),copy=True)
        size=cached.numel()*cached.element_size();limit=int(self.runtime_config.get('vision_cache_mib',512))*2**20
        if size<=limit:
            while self._vision_cache and self._vision_bytes+size>limit:
                _,old=self._vision_cache.popitem(last=False);self._vision_bytes-=old.numel()*old.element_size()
            self._vision_cache[key]=cached;self._vision_bytes+=size
        return features

    def _run_prompt(self,prompt,paths,max_new_tokens):
        import torch
        self._ensure_processor()
        tokens,lengths=self._tokens(prompt,paths)
        raw=json.loads((self.model_path/'config.json').read_text())
        # Missing max_position_embeddings resolves to Qwen2Config's 32768.
        limit=min(int(self.config['max_context_tokens']),int(raw['text_config'].get('max_position_embeddings',32768)))
        n=tokens.input_ids.shape[1]
        if n+max_new_tokens>limit:
            raise ValueError(f'Full request {n}+{max_new_tokens} exceeds {limit}; no history/images truncated. '
                             f'Profile={self.config["vision_profile"]}')
        self._ensure_loaded()
        identity=tuple((str(Path(p).resolve()),Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in paths)
        common=self._prepare_prefix(tokens.input_ids,identity)
        self._check_request_budget(n,max_new_tokens,common)
        device=next(self._model.parameters()).device
        ids=tokens.input_ids.to(device)
        image_id=self._model.config.image_token_index
        with torch.inference_mode():
            # The retained KV already represents this exact prefix. Only embed
            # the uncached suffix, including any image crossing its boundary.
            embeds=self._model.get_input_embeddings()(ids[:,common:])
            # Keep this bookkeeping on CPU: checking each cached image on CUDA
            # would introduce one device synchronization per image per question.
            positions=(tokens.input_ids[0]==image_id).nonzero().flatten()
            offset=0
            for path,length in zip(paths,lengths):
                image_positions=positions[offset:offset+length]
                needed=image_positions>=common
                offset+=length
                if not bool(needed.any()):
                    continue
                features=self._image_features(path,len(paths)>1)
                if len(features)!=length:raise ValueError('Image feature/token lengths differ')
                embeds[0,(image_positions[needed]-common).to(device)]=features[needed.to(features.device)].to(embeds)
                del features
            eos=self._processor.tokenizer.convert_tokens_to_ids('<|im_end|>')
            output=self._generate_cached(self._model,ids,embeds,max_new_tokens,eos,identity,embedding_start=common)
        return self._processor.tokenizer.batch_decode(output,skip_special_tokens=True)[0].strip()

    def generate(self,question,memory_text='',image_paths=None,options=None,memory_blocks=None):
        prompt,paths=self._build_prompt(question,memory_text,image_paths,options,memory_blocks)
        return self._run_prompt(prompt,paths,self.max_new_tokens)

    def generate_auxiliary(self,text,image_paths=None,max_new_tokens=80):
        paths=image_paths or []
        for p in paths:
            if not Path(p).is_file():raise FileNotFoundError(p)
        prompt=''.join(f'Image-{i+1}: <image>\n' for i in range(len(paths)))+self._literal(text)
        return self._run_prompt(prompt,paths,max_new_tokens)

    def release_after_request(self,request_index):
        pass
